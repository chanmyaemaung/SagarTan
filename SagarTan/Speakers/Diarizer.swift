import Accelerate
import Foundation

/// Finds who speaks when: voice fingerprints for short windows of each speech segment, grouped by
/// similarity into speakers, with segments split where the speaker changes mid-way.
nonisolated enum Diarizer {
    /// A stretch of speech and who said it (0-based, numbered in order of first appearance).
    struct Turn: Equatable {
        let range: Range<Int>
        let speaker: Int
    }

    /// Window length and step in feature-map frames (20 ms): 2 s windows every ~1 s.
    static let windowFrames = 100
    static let hopFrames = 48
    /// Segments this short (2.56 s) get one embedding over all of it.
    static let singleWindowFrames = 128
    /// Average cosine similarity above which two groups are taken to be one voice. Tuned for CAM++ on a
    /// narrator over music plus a two-person exchange, and a 4-voice `say` conversation: 0.46 is the one
    /// value right for both (0.48 splits the narrator, 0.44 splits a speaker, 0.40 merges two `say` voices).
    static let threshold: Float = 0.46
    /// Clusters are built from at most this many windows; the rest are matched to the nearest cluster.
    static let maxClusteringUnits = 3000

    private struct Window {
        let segment: Int
        /// Feature-map frames inside the segment.
        let frames: Range<Int>
        let embedding: [Float]
    }

    /// `speakers`: how many people, or nil to work it out. `progress` gets 0…1 from a background thread.
    /// Throws `CancellationError` if the calling task is cancelled.
    @concurrent static func diarize(_ samples: [Float], segments: [Range<Int>], embedder: CAMPPlusEmbedder,
                        speakers: Int?, progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> [Turn] {
        guard !segments.isEmpty else { return [] }

        // 1. Window embeddings, segments in parallel (the embedder is stateless).
        let store = WindowStore<Window>(count: segments.count)
        let done = Counter()
        let cancelled = Counter()
        await withTaskCancellationHandler {
            DispatchQueue.concurrentPerform(iterations: segments.count) { index in
            guard cancelled.value == 0 else { return }
            let range = segments[index]
            guard let map = embedder.featureMap(Array(samples[range])) else { return }
            var windows: [Window] = []
            if map.frames <= singleWindowFrames {
                windows.append(Window(segment: index, frames: 0..<map.frames,
                                      embedding: normalized(embedder.embedding(map, frames: 0..<map.frames))))
            } else {
                var starts = Array(stride(from: 0, through: map.frames - windowFrames, by: hopFrames))
                if let last = starts.last, last + windowFrames < map.frames { starts.append(map.frames - windowFrames) }
                for start in starts {
                    let frames = start..<start + windowFrames
                    windows.append(Window(segment: index, frames: frames,
                                          embedding: normalized(embedder.embedding(map, frames: frames))))
                }
            }
            store.set(index, windows)
            progress(Double(done.increment()) / Double(segments.count))
            }
        } onCancel: {
            cancelled.increment()
        }
        try Task.checkCancellation()
        let perSegment = store.all
        let windows = perSegment.flatMap { $0 }
        guard !windows.isEmpty else { return segments.map { Turn(range: $0, speaker: 0) } }

        // 2. Cluster the windows.
        let labels = cluster(windows.map(\.embedding), speakers: speakers)

        // 3. Turns: each segment split where its windows' speaker changes.
        var turns: [Turn] = []
        var offset = 0
        for (index, range) in segments.enumerated() {
            let count = perSegment[index].count
            let segmentWindows = Array(windows[offset..<offset + count])
            let segmentLabels = Array(labels[offset..<offset + count])
            offset += count
            guard !segmentLabels.isEmpty else {
                // Too short to embed: it belongs with whoever spoke just before.
                turns.append(Turn(range: range, speaker: turns.last?.speaker ?? 0))
                continue
            }
            turns += split(range, windows: segmentWindows, labels: segmentLabels, samples: samples, embedder: embedder)
        }
        // Number people by first appearance only now: clusters seen in a window or two get absorbed while
        // splitting, and numbering them earlier leaves gaps ("Person 1, Person 4").
        let speakerOf = renumberByFirstAppearance(turns.map(\.speaker))
        return zip(turns, speakerOf).map { Turn(range: $0.range, speaker: $1) }
    }

    // MARK: Clustering

    /// Average-linkage agglomerative clustering on cosine similarity. Returns a label per embedding.
    static func cluster(_ embeddings: [[Float]], speakers: Int?) -> [Int] {
        let n = embeddings.count
        guard n > 1 else { return [Int](repeating: 0, count: n) }

        // Too many windows for an n² matrix: cluster an even sample, then match everything to it.
        if n > maxClusteringUnits {
            let picks = (0..<maxClusteringUnits).map { $0 * n / maxClusteringUnits }
            let sampleLabels = cluster(picks.map { embeddings[$0] }, speakers: speakers)
            let centroids = centroidsOf(picks.map { embeddings[$0] }, labels: sampleLabels)
            return embeddings.map { nearest($0, centroids) }
        }

        // Distances (1 − cosine) between unit vectors, as one matrix product.
        let d = embeddings[0].count
        let flat = embeddings.flatMap { $0 }
        var distance = [Float](repeating: 0, count: n * n)
        vDSP_mmul(flat, 1, transpose(flat, rows: n, columns: d), 1, &distance, 1,
                  vDSP_Length(n), vDSP_Length(n), vDSP_Length(d))
        var minusOne: Float = -1, one: Float = 1
        vDSP_vsmsa(distance, 1, &minusOne, &one, &distance, 1, vDSP_Length(distance.count))

        // Nearest-neighbour chain: every merge of the full dendrogram in O(n²).
        var size = [Int](repeating: 1, count: n)
        var active = [Bool](repeating: true, count: n)
        var activeCount = n
        var chain: [Int] = []
        var merges: [(a: Int, b: Int, distance: Float)] = []
        while activeCount > 1 {
            if chain.isEmpty { chain.append(active.firstIndex(of: true)!) }
            let a = chain[chain.count - 1]
            let previous = chain.count >= 2 ? chain[chain.count - 2] : -1
            var best = previous, bestDistance = previous >= 0 ? distance[a * n + previous] : .infinity
            for k in 0..<n where active[k] && k != a && distance[a * n + k] < bestDistance {
                best = k
                bestDistance = distance[a * n + k]
            }
            if best == previous {
                chain.removeLast(2)
                let b = best
                merges.append((a, b, bestDistance))
                // Lance–Williams update for average linkage; a now stands for both.
                let wa = Float(size[a]), wb = Float(size[b])
                for k in 0..<n where active[k] && k != a && k != b {
                    let value = (wa * distance[a * n + k] + wb * distance[b * n + k]) / (wa + wb)
                    distance[a * n + k] = value
                    distance[k * n + a] = value
                }
                size[a] += size[b]
                active[b] = false
                activeCount -= 1
            } else {
                chain.append(best)
            }
        }

        // Replay the merges from closest to farthest and stop at the threshold or the speaker count.
        merges.sort { $0.distance < $1.distance }
        var parent = Array(0..<n)
        func root(_ i: Int) -> Int {
            var i = i
            while parent[i] != i { parent[i] = parent[parent[i]]; i = parent[i] }
            return i
        }
        let mergeCount = speakers.map { max(0, n - max(1, $0)) }
            ?? merges.prefix { $0.distance <= 1 - threshold }.count
        for merge in merges.prefix(mergeCount) { parent[root(merge.b)] = root(merge.a) }
        var labels = (0..<n).map(root)

        // Without a speaker count, a handful of stray windows (a cough, crosstalk) shouldn't become a
        // person: fold clusters under 3% of the windows into the most similar larger one.
        if speakers == nil {
            let counts = Dictionary(labels.map { ($0, 1) }, uniquingKeysWith: +)
            let minimum = max(2, n * 3 / 100)
            let keep = Set(counts.filter { $0.value >= minimum }.keys)
            if !keep.isEmpty, keep.count < counts.count {
                let all = centroidsOf(embeddings, labels: labels)
                let kept = all.filter { keep.contains($0.label) }
                labels = labels.enumerated().map { index, label in
                    keep.contains(label) ? label : nearest(embeddings[index], kept)
                }
            }
        }
        return labels
    }

    // MARK: Splitting

    /// One turn per run of the same speaker in a segment. A run shorter than two windows is absorbed by
    /// its neighbours. Each boundary is placed by `changePoint`, then moved to the quietest moment close by
    /// so words aren't cut.
    private static func split(_ range: Range<Int>, windows: [Window], labels: [Int], samples: [Float],
                              embedder: CAMPPlusEmbedder) -> [Turn] {
        var runs: [(label: Int, first: Int, last: Int)] = []
        for (index, label) in labels.enumerated() {
            if let last = runs.last, last.label == label { runs[runs.count - 1].last = index }
            else { runs.append((label, index, index)) }
        }
        // Absorb short runs into the longer neighbour, until every run is long enough or only one is left.
        while runs.count > 1, let shortest = runs.indices.min(by: { runs[$0].last - runs[$0].first < runs[$1].last - runs[$1].first }),
              runs[shortest].last - runs[shortest].first + 1 < 2 {
            let left = shortest > 0 ? shortest - 1 : nil, right = shortest + 1 < runs.count ? shortest + 1 : nil
            let target = [left, right].compactMap { $0 }.max { (runs[$0].last - runs[$0].first) < (runs[$1].last - runs[$1].first) }!
            runs[target].first = min(runs[target].first, runs[shortest].first)
            runs[target].last = max(runs[target].last, runs[shortest].last)
            runs.remove(at: shortest)
            // Neighbours with the same speaker join up.
            var i = 1
            while i < runs.count {
                if runs[i].label == runs[i - 1].label { runs[i - 1].last = runs[i].last; runs.remove(at: i) } else { i += 1 }
            }
        }
        guard runs.count > 1 else { return [Turn(range: range, speaker: runs[0].label)] }

        let samplesPerFrame = Int(CAMPPlusEmbedder.mapFrameSeconds * AudioRecorder.sampleRate)
        // The map was dropped after windowing to save memory; splits are rare, so run it again here.
        let map = embedder.featureMap(Array(samples[range]))
        var cuts: [Int] = []
        for i in 1..<runs.count {
            let before = Array(windows[runs[i - 1].first...runs[i - 1].last])
            let after = Array(windows[runs[i].first...runs[i].last])
            // The change lies between the middle of the last window of one run and the first of the next.
            let lastBefore = before[before.count - 1].frames, firstAfter = after[0].frames
            let lo = (lastBefore.lowerBound + lastBefore.upperBound) / 2
            let hi = max(lo + 1, (firstAfter.lowerBound + firstAfter.upperBound) / 2)
            let frame = map.map { changePoint($0, in: lo..<hi, before: before, after: after, embedder: embedder) }
                ?? (lo + hi) / 2
            let guess = range.lowerBound + frame * samplesPerFrame
            cuts.append(quietest(near: guess, in: range, samples: samples, reach: 0.15))
        }
        var turns: [Turn] = []
        var start = range.lowerBound
        for (i, cut) in cuts.enumerated() where cut > start {
            turns.append(Turn(range: start..<cut, speaker: runs[i].label))
            start = cut
        }
        turns.append(Turn(range: start..<range.upperBound, speaker: runs[runs.count - 1].label))
        // Pieces under half a second join their neighbour.
        let minimum = Int(0.5 * AudioRecorder.sampleRate)
        var merged: [Turn] = []
        for turn in turns {
            if let last = merged.last, turn.range.count < minimum || last.range.count < minimum {
                let speaker = last.range.count >= turn.range.count ? last.speaker : turn.speaker
                merged[merged.count - 1] = Turn(range: last.range.lowerBound..<turn.range.upperBound, speaker: speaker)
            } else {
                merged.append(turn)
            }
        }
        return merged
    }

    /// The feature-map column in `frames` where the voice most clearly switches from `before` to `after`.
    /// Short (0.8 s) windows around each column are scored as more like one side or the other; the
    /// boundary is where "before-like" on the left plus "after-like" on the right adds up highest.
    private static func changePoint(_ map: CAMPPlusEmbedder.FeatureMap, in frames: Range<Int>,
                                    before: [Window], after: [Window], embedder: CAMPPlusEmbedder) -> Int {
        func centroid(_ windows: [Window]) -> [Float] {
            var sum = [Float](repeating: 0, count: CAMPPlusEmbedder.dimension)
            for w in windows { vDSP_vadd(sum, 1, w.embedding, 1, &sum, 1, vDSP_Length(sum.count)) }
            return normalized(sum)
        }
        let a = centroid(before), b = centroid(after)
        let half = 20  // 0.8 s windows
        let columns = Array(max(0, frames.lowerBound)..<min(map.frames, frames.upperBound + 1))
        guard columns.count > 1 else { return frames.lowerBound }
        // Positive where the audio sounds like `before`.
        let leaning: [Float] = columns.map { c in
            let e = normalized(embedder.embedding(map, frames: max(0, c - half)..<min(map.frames, c + half)))
            var toA: Float = 0, toB: Float = 0
            vDSP_dotpr(e, 1, a, 1, &toA, vDSP_Length(e.count))
            vDSP_dotpr(e, 1, b, 1, &toB, vDSP_Length(e.count))
            return toA - toB
        }
        // score(k) = Σ leaning before k − Σ leaning from k on; maximise over k.
        let total = leaning.reduce(0, +)
        var prefix: Float = 0, best = 0, bestScore = -Float.infinity
        for k in 0...leaning.count {
            let score = prefix - (total - prefix)
            if score > bestScore { bestScore = score; best = k }
            if k < leaning.count { prefix += leaning[k] }
        }
        return columns[0] + best
    }

    /// The middle of the quietest stretch within `reach` seconds of `guess`, so both pieces keep a little
    /// silence (speech models stumble on audio that starts mid-breath).
    private static func quietest(near guess: Int, in range: Range<Int>, samples: [Float], reach seconds: Double = 0.4) -> Int {
        let rate = Int(AudioRecorder.sampleRate)
        let frame = rate / 50, step = frame / 2, reach = Int(seconds * Double(rate))
        let lower = max(range.lowerBound, guess - reach), upper = min(range.upperBound - frame, guess + reach)
        guard lower < upper else { return min(max(guess, range.lowerBound), range.upperBound) }
        let starts = Array(stride(from: lower, to: upper, by: step))
        let energies: [Float] = samples.withUnsafeBufferPointer { buffer in
            starts.map { start in
                var energy: Float = 0
                vDSP_svesq(buffer.baseAddress! + start, 1, &energy, vDSP_Length(frame))
                return energy
            }
        }
        guard let quietest = energies.indices.min(by: { energies[$0] < energies[$1] }) else { return guess }
        // Widen to the neighbouring frames within 3 dB of the quietest, then cut in the middle.
        let limit = max(energies[quietest] * 2, 1e-9)
        var first = quietest, last = quietest
        while first > 0, energies[first - 1] <= limit { first -= 1 }
        while last + 1 < energies.count, energies[last + 1] <= limit { last += 1 }
        return (starts[first] + starts[last] + frame) / 2
    }

    // MARK: Helpers

    private static func normalized(_ v: [Float]) -> [Float] {
        var norm: Float = 0
        vDSP_svesq(v, 1, &norm, vDSP_Length(v.count))
        var scale = 1 / max(norm.squareRoot(), 1e-9)
        var out = [Float](repeating: 0, count: v.count)
        vDSP_vsmul(v, 1, &scale, &out, 1, vDSP_Length(v.count))
        return out
    }

    private static func transpose(_ m: [Float], rows: Int, columns: Int) -> [Float] {
        var out = [Float](repeating: 0, count: m.count)
        vDSP_mtrans(m, 1, &out, 1, vDSP_Length(columns), vDSP_Length(rows))
        return out
    }

    private static func centroidsOf(_ embeddings: [[Float]], labels: [Int]) -> [(label: Int, vector: [Float])] {
        var sums: [Int: [Float]] = [:]
        for (embedding, label) in zip(embeddings, labels) {
            var sum = sums[label] ?? [Float](repeating: 0, count: embedding.count)
            vDSP_vadd(sum, 1, embedding, 1, &sum, 1, vDSP_Length(sum.count))
            sums[label] = sum
        }
        return sums.map { ($0.key, normalized($0.value)) }.sorted { $0.label < $1.label }
    }

    private static func nearest(_ embedding: [Float], _ centroids: [(label: Int, vector: [Float])]) -> Int {
        var best = centroids[0].label, bestScore = -Float.infinity
        for centroid in centroids {
            var score: Float = 0
            vDSP_dotpr(embedding, 1, centroid.vector, 1, &score, vDSP_Length(embedding.count))
            if score > bestScore { bestScore = score; best = centroid.label }
        }
        return best
    }

    private static func renumberByFirstAppearance(_ labels: [Int]) -> [Int] {
        var map: [Int: Int] = [:]
        return labels.map { label in
            if let mapped = map[label] { return mapped }
            map[label] = map.count
            return map.count - 1
        }
    }
}

/// Per-segment results written from concurrent workers.
nonisolated private final class WindowStore<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [[T]]
    init(count: Int) { items = Array(repeating: [], count: count) }
    func set(_ index: Int, _ value: [T]) { lock.withLock { items[index] = value } }
    var all: [[T]] { lock.withLock { items } }
}

nonisolated private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    @discardableResult func increment() -> Int { lock.withLock { count += 1; return count } }
}
