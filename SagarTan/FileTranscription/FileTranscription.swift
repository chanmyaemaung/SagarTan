import Foundation
import Observation

/// Transcribes a dropped audio file segment by segment, keeping timestamps for SRT.
@Observable
final class FileTranscription {
    enum Phase: Equatable {
        case idle
        case loading
        case transcribing
        case done
        case failed(String)
    }

    private(set) var phase: Phase = .idle
    private(set) var fileURL: URL?
    /// The model that produced `segments`, which can differ from the picker after a change.
    private(set) var model: ASRModel?
    /// Editable, so mistakes can be fixed before export.
    var segments: [TranscriptSegment] = []
    private(set) var progress: Double = 0
    private(set) var duration: Double = 0
    /// When transcription (not loading) began, for the time-remaining estimate.
    private(set) var startedAt: Date?
    /// Progress of finding speakers (0…1) while that runs, before transcription starts.
    private(set) var speakerProgress: Double?
    /// The speaker setting `segments` were made with: -1 off, 0 automatic, n people.
    private(set) var speakerSetting = -1
    /// Names the user gave speakers; unnamed ones show as "Person n".
    var speakerNames: [Int: String] = [:]
    @ObservationIgnored private var embedder: CAMPPlusEmbedder?
    @ObservationIgnored private var task: Task<Void, Never>?

    /// Antigravity correction, run only from the toolbar button.
    private(set) var isCorrecting = false
    /// Share of segments corrected so far, 0…1.
    private(set) var correctionProgress: Double = 0
    /// Segment text from before the last correction, to restore it. Cleared by a new transcript.
    private(set) var textBeforeCorrection: [Int: String]?
    @ObservationIgnored private var correctionTask: Task<Void, Never>?

    /// Segments sent to agy per run: enough context for the model, short enough to answer in time.
    private static let correctionBatch = 20

    /// Meeting notes or a summary written by Antigravity from the whole transcript.
    struct Document: Equatable {
        enum State: Equatable {
            case writing
            case done
            case failed(String)
        }
        let kind: AgyDocument
        /// The transcript it was written from, to tell when it is out of date.
        let source: String
        let language: DocumentLanguage
        var text = ""
        var state = State.writing

        var isFailed: Bool {
            if case .failed = state { return true }
            return false
        }
    }

    /// The last document of each kind, kept until the transcript is replaced.
    private(set) var documents: [AgyDocument: Document] = [:]
    @ObservationIgnored private var documentTasks: [AgyDocument: Task<Void, Never>] = [:]

    var isWritingDocument: Bool { documents.values.contains { $0.state == .writing } }

    var isBusy: Bool { phase == .loading || phase == .transcribing }

    /// The speakers in the transcript, in order.
    var speakers: [Int] { Array(Set(segments.compactMap(\.speaker))).sorted() }

    func speakerName(_ speaker: Int) -> String { TranscriptSegment.speakerName(speaker, names: speakerNames) }

    /// `speakers`: -1 no speaker labels, 0 work out how many people, n that many. Ignored (off) unless
    /// the speaker model is downloaded.
    func start(_ url: URL, model: ASRModel?, transcriber: Transcriber, speakers: Int = -1) {
        task?.cancel()
        cancelCorrection()
        cancelDocuments()
        textBeforeCorrection = nil
        fileURL = url
        self.model = model
        segments = []
        progress = 0
        duration = 0
        startedAt = nil
        speakerProgress = nil
        speakerNames = [:]
        let speakers = CAMPPlusEmbedder.bundledURL != nil ? speakers : -1
        speakerSetting = speakers
        guard let model, model.isReady else {
            phase = .failed("Download a model in SagarTan Settings first.")
            return
        }
        phase = .loading
        task = Task { [weak self] in
            guard let self else { return }
            do {
                async let loading = Task.detached(priority: .userInitiated) {
                    let samples = try await AudioFileLoader.load(url)
                    return (samples, SpeechSegmenter.segments(samples))
                }.value
                try await transcriber.prepare(model)
                let (samples, ranges) = try await loading
                try Task.checkCancellation()

                // Who speaks when; segments split where the speaker changes.
                var turns = ranges.map { Diarizer.Turn(range: $0, speaker: -1) }
                if speakers >= 0, !ranges.isEmpty {
                    speakerProgress = 0
                    defer { speakerProgress = nil }
                    let embedder = try await loadEmbedder()
                    turns = try await Diarizer.diarize(samples, segments: ranges, embedder: embedder,
                                                       speakers: speakers == 0 ? nil : speakers) { value in
                        Task { @MainActor [weak self] in
                            if self?.speakerProgress != nil { self?.speakerProgress = value }
                        }
                    }
                    try Task.checkCancellation()
                }

                let rate = AudioRecorder.sampleRate
                duration = Double(samples.count) / rate
                phase = .transcribing
                startedAt = .now
                for (index, turn) in turns.enumerated() {
                    try Task.checkCancellation()
                    let range = turn.range
                    let text = try await transcriber.transcribe(Array(samples[range]))
                    try Task.checkCancellation()
                    segments.append(TranscriptSegment(
                        id: index,
                        start: Double(range.lowerBound) / rate,
                        end: Double(range.upperBound) / rate,
                        text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                        speaker: turn.speaker >= 0 ? turn.speaker : nil))
                    progress = Double(index + 1) / Double(turns.count)
                }
                progress = 1
                phase = .done
            } catch is CancellationError {
                // reset() or a new file took over.
            } catch {
                phase = .failed(error.localizedDescription)
            }
        }
    }

    /// The speaker model (bundled with the app), loaded once and kept for later files (it is small).
    private func loadEmbedder() async throws -> CAMPPlusEmbedder {
        if let embedder { return embedder }
        guard let url = CAMPPlusEmbedder.bundledURL else { throw CocoaError(.fileNoSuchFile) }
        let loaded = try await Task.detached(priority: .userInitiated) { try CAMPPlusEmbedder(url: url) }.value
        embedder = loaded
        return loaded
    }

    func cancel() {
        task?.cancel()
        task = nil
        phase = segments.isEmpty ? .idle : .done
    }

    func reset() {
        task?.cancel()
        cancelCorrection()
        cancelDocuments()
        textBeforeCorrection = nil
        task = nil
        phase = .idle
        fileURL = nil
        model = nil
        segments = []
        progress = 0
        duration = 0
        startedAt = nil
        speakerProgress = nil
        speakerNames = [:]
        speakerSetting = -1
    }

    /// Fixes every non-empty segment with Antigravity, in batches. A segment edited while its batch is
    /// out keeps the edit. Returns the number of segments changed, or throws the first failure (segments
    /// corrected before it stay corrected).
    func correct(with agy: Antigravity) async throws -> Int {
        guard !isCorrecting, !isBusy else { return 0 }
        isCorrecting = true
        correctionProgress = 0
        defer { isCorrecting = false; correctionTask = nil }
        let pending = segments.filter { !$0.text.trimmingCharacters(in: .whitespaces).isEmpty }
        let batches = stride(from: 0, to: pending.count, by: Self.correctionBatch).map {
            Array(pending[$0..<min($0 + Self.correctionBatch, pending.count)])
        }
        var before: [Int: String] = [:]
        var changed = 0
        defer {
            // Keep the oldest text for each segment across repeated corrections.
            if !before.isEmpty { textBeforeCorrection = before.merging(textBeforeCorrection ?? [:]) { _, old in old } }
        }
        for (index, batch) in batches.enumerated() {
            try Task.checkCancellation()
            let fixed = try await agy.correctLines(batch.map(\.text))
            try Task.checkCancellation()
            for (segment, text) in zip(batch, fixed) {
                guard let i = segments.firstIndex(where: { $0.id == segment.id }),
                      segments[i].text == segment.text, !text.isEmpty, text != segment.text else { continue }
                before[segment.id] = segment.text
                segments[i].text = text
                changed += 1
            }
            correctionProgress = Double(index + 1) / Double(batches.count)
        }
        return changed
    }

    /// Runs `correct(with:)` as a cancellable task. `done` gets the result on the main actor.
    func startCorrection(with agy: Antigravity, done: @escaping (Result<Int, Error>) -> Void) {
        guard !isCorrecting else { return }
        correctionTask = Task { [weak self] in
            guard let self else { return }
            do { done(.success(try await correct(with: agy))) }
            catch is CancellationError {}
            catch { done(.failure(error)) }
        }
    }

    func cancelCorrection() {
        correctionTask?.cancel()
        correctionTask = nil
    }

    /// Puts back the text from before Antigravity changed it.
    func restoreOriginalText() {
        guard let before = textBeforeCorrection else { return }
        for i in segments.indices {
            if let text = before[segments[i].id] { segments[i].text = text }
        }
        textBeforeCorrection = nil
    }

    /// The transcript as Antigravity reads it for documents.
    var documentSource: String { AgyDocument.transcript(segments, speakerNames: speakerNames) }

    /// Writes `kind` from the current transcript, replacing any earlier one. Streams into `documents`.
    func writeDocument(_ kind: AgyDocument, with agy: Antigravity) {
        documentTasks[kind]?.cancel()
        let source = documentSource
        guard !source.isEmpty else { return }
        let language = agy.documentLanguage
        documents[kind] = Document(kind: kind, source: source, language: language)
        documentTasks[kind] = Task { [weak self] in
            do {
                let text = try await agy.write(kind, language: language, transcript: source) { partial in
                    guard let self, self.documents[kind]?.source == source,
                          self.documents[kind]?.state == .writing else { return }
                    self.documents[kind]?.text = partial
                }
                try Task.checkCancellation()
                guard let self, self.documents[kind]?.source == source else { return }
                self.documents[kind]?.text = text
                self.documents[kind]?.state = .done
            } catch is CancellationError {
                // A new run, a new file, or Stop took over.
            } catch {
                guard let self, self.documents[kind]?.source == source else { return }
                self.documents[kind]?.state = .failed(error.localizedDescription)
            }
            if let self, self.documents[kind]?.source == source { self.documentTasks[kind] = nil }
        }
    }

    /// Stops writing `kind`; whatever streamed so far is dropped.
    func cancelDocument(_ kind: AgyDocument) {
        documentTasks[kind]?.cancel()
        documentTasks[kind] = nil
        if documents[kind]?.state == .writing { documents[kind] = nil }
    }

    private func cancelDocuments() {
        documentTasks.values.forEach { $0.cancel() }
        documentTasks = [:]
        documents = [:]
    }

    /// Seconds left, once there's enough progress to guess.
    var remaining: Double? {
        guard phase == .transcribing, let startedAt, progress > 0.05 else { return nil }
        let elapsed = Date.now.timeIntervalSince(startedAt)
        return elapsed / progress * (1 - progress)
    }
}
