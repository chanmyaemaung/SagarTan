import Foundation

/// A stretch of speech in a file, in seconds.
nonisolated struct TranscriptSegment: Identifiable, Hashable, Sendable {
    let id: Int
    let start: Double
    let end: Double
    var text: String
    /// Who said it (0-based), when speaker detection ran.
    var speaker: Int? = nil
}

extension TranscriptSegment {
    /// "Person 1", or the name the user gave that speaker.
    nonisolated static func speakerName(_ speaker: Int, names: [Int: String]) -> String {
        let name = names[speaker]?.trimmingCharacters(in: .whitespaces) ?? ""
        return name.isEmpty ? "Person \(speaker + 1)" : name
    }
}

/// Splits long audio into short utterances at pauses, so each fits the models and gets a subtitle timestamp.
nonisolated enum SpeechSegmenter {
    static let maxDuration: Double = 15
    private static let frameSeconds: Double = 0.03
    /// A pause this long always ends a segment.
    private static let longPause: Double = 0.7
    /// A shorter pause ends a segment once it already has this much audio.
    private static let shortPause: Double = 0.3
    private static let comfortableLength: Double = 4
    private static let leadPadding: Double = 0.15
    /// Word endings fade below the threshold, so keep more after the last loud frame.
    private static let tailPadding: Double = 0.4

    /// Returns (start, end) sample ranges covering the speech in `samples`.
    static func segments(_ samples: [Float], sampleRate: Double = AudioRecorder.sampleRate) -> [Range<Int>] {
        let frameLength = Int(sampleRate * frameSeconds)
        guard samples.count > frameLength else { return samples.isEmpty ? [] : [0..<samples.count] }

        // Loudness per 30 ms frame, in dB.
        let frameCount = samples.count / frameLength
        var levels = [Float](repeating: -100, count: frameCount)
        samples.withUnsafeBufferPointer { buffer in
            for frame in 0..<frameCount {
                var sum: Float = 0
                for i in frame * frameLength..<(frame + 1) * frameLength { sum += buffer[i] * buffer[i] }
                levels[frame] = 10 * log10(max(sum / Float(frameLength), 1e-10))
            }
        }

        // Adaptive threshold between the noise floor and typical speech.
        let sorted = levels.sorted()
        let floor = sorted[sorted.count / 10]
        let loud = sorted[sorted.count * 9 / 10]
        let threshold = floor + max(6, (loud - floor) * 0.3)
        let voiced = levels.map { $0 > threshold }

        let framesPerSecond = 1 / frameSeconds
        let maxFrames = Int(maxDuration * framesPerSecond)
        let longPauseFrames = Int(longPause * framesPerSecond)
        let shortPauseFrames = Int(shortPause * framesPerSecond)
        let comfortableFrames = Int(comfortableLength * framesPerSecond)

        var ranges: [Range<Int>] = [] // in frames
        var start: Int?
        var lastVoiced = 0
        var frame = 0
        while frame < frameCount {
            if voiced[frame] {
                if start == nil { start = frame }
                lastVoiced = frame
            } else if let s = start {
                let pause = frame - lastVoiced
                let length = lastVoiced + 1 - s
                if pause >= longPauseFrames || (pause >= shortPauseFrames && length >= comfortableFrames) {
                    ranges.append(s..<lastVoiced + 1)
                    start = nil
                }
            }
            // Too long without a pause: cut at the quietest frame in the last third.
            if let s = start, frame - s + 1 >= maxFrames {
                let searchFrom = s + maxFrames * 2 / 3
                let cut = (searchFrom...frame).min { levels[$0] < levels[$1] } ?? frame
                ranges.append(s..<cut)
                start = cut
                // Speech after the cut still counts: measuring the next pause from the cut would close
                // the new segment at the cut and drop everything said since.
                lastVoiced = max(lastVoiced, cut)
            }
            frame += 1
        }
        if let s = start { ranges.append(s..<min(lastVoiced + 1, frameCount)) }

        // Drop blips, then pad and convert to samples.
        let minFrames = Int(0.25 * framesPerSecond)
        let lead = Int(leadPadding * sampleRate), tail = Int(tailPadding * sampleRate)
        let kept = ranges.filter { $0.count >= minFrames }.map { $0.lowerBound * frameLength..<$0.upperBound * frameLength }
        return kept.enumerated().map { index, range in
            // Pad, but don't run into the neighbours (or past a forced cut, which has no pause to pad into).
            let previousEnd = index > 0 ? kept[index - 1].upperBound : 0
            let nextStart = index + 1 < kept.count ? kept[index + 1].lowerBound : samples.count
            let lower = max(previousEnd, range.lowerBound - lead)
            let upper = min(nextStart, range.upperBound + tail)
            return lower..<upper
        }
    }
}

nonisolated enum TranscriptFormat: String, CaseIterable, Identifiable, Sendable {
    case text, srt

    var id: Self { self }
    var label: String { self == .text ? "Text" : "SRT" }
    var fileExtension: String { rawValue == "text" ? "txt" : "srt" }

    /// With speakers, Text gives one paragraph per turn ("Person 1: …") and SRT prefixes each cue.
    func render(_ segments: [TranscriptSegment], speakerNames: [Int: String] = [:]) -> String {
        let spoken = segments.filter { !$0.text.isEmpty }
        func name(_ s: Int) -> String { TranscriptSegment.speakerName(s, names: speakerNames) }
        switch self {
        case .text:
            guard spoken.contains(where: { $0.speaker != nil }) else { return spoken.map(\.text).joined(separator: "\n") }
            var paragraphs: [(speaker: Int?, lines: [String])] = []
            for segment in spoken {
                if let last = paragraphs.last, last.speaker == segment.speaker {
                    paragraphs[paragraphs.count - 1].lines.append(segment.text)
                } else {
                    paragraphs.append((segment.speaker, [segment.text]))
                }
            }
            return paragraphs.map { paragraph in
                let text = paragraph.lines.joined(separator: " ")
                return paragraph.speaker.map { "\(name($0)): \(text)" } ?? text
            }.joined(separator: "\n\n")
        case .srt:
            return spoken.enumerated().map { index, segment in
                let text = segment.speaker.map { "\(name($0)): \(segment.text)" } ?? segment.text
                return "\(index + 1)\n\(Self.timestamp(segment.start)) --> \(Self.timestamp(segment.end))\n\(text)\n"
            }.joined(separator: "\n")
        }
    }

    /// `HH:MM:SS,mmm`, as SubRip expects.
    static func timestamp(_ seconds: Double) -> String {
        let millis = Int((max(0, seconds) * 1000).rounded())
        return String(format: "%02d:%02d:%02d,%03d",
                      millis / 3_600_000, millis / 60_000 % 60, millis / 1000 % 60, millis % 1000)
    }
}
