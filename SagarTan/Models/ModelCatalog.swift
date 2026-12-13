import Foundation

/// A model the user can download from Hugging Face: a speech model, or Gemma for fixing text.
struct ASRModel: Identifiable, Hashable {
    let id: String
    let name: String
    let summary: String
    let repo: String
    /// Folder inside the repo the files live in ("" for the root).
    let subfolder: String
    let files: [String]
    let approxSize: String
    let kind: Kind

    nonisolated enum Kind: Hashable, Sendable { case conformer, raj(RajEngine.Variant), nara, gemmaText }

    /// Speech models, for the dictation and Transcribe File pickers.

    static let all: [ASRModel] = [
        ASRModel(
            id: "myanmar_asr",
            name: "Myanmar ASR (Conformer)",
            summary: "Small and fast Burmese-only model. Runs natively, nothing else to install.",
            repo: "freococo/myanmar_asr",
            subfolder: "",
            files: ConformerCTC.files,
            approxSize: "95 MB",
            kind: .conformer
        ),
        ASRModel(
            id: "raj-0.6b-gguf",
            name: "Raj 0.6B (Qwen3-ASR)",
            summary: "Compact Burmese + English model with word spacing. Lighter and faster; best for everyday dictation.",
            repo: "aungzaythant/Raj-0.6B",
            subfolder: "gguf",
            files: RajEngine.Variant.small.files,
            approxSize: "850 MB",
            kind: .raj(.small)
        ),
        ASRModel(
            id: "raj-1.7b-gguf",
            name: "Raj 1.7B (Qwen3-ASR)",
            summary: "Larger Burmese + English model with word spacing. More accurate, slower; best on Apple Silicon.",
            repo: "aungzaythant/Raj-1.7B",
            subfolder: "gguf",
            files: RajEngine.Variant.large.files,
            approxSize: "2.2 GB",
            kind: .raj(.large)
        ),
        ASRModel(
            id: "nara-sar",
            name: "Nara SAR",
            summary: "Burmese + English, with a language model and Burmese spelling rules. Powered by Nara SAR.",
            repo: "YeeNyunn/nara-sar",
            subfolder: "",
            files: NaraEngine.files,
            approxSize: "1.4 GB",
            kind: .nara
        ),
    ]

    /// Gemma 3 270M fine-tuned on Burmese and English dictation cleanup,
    /// which fixes dictated text on this Mac (Settings › Dictation Cleanup). Not a speech model.
    static let gemmaText = ASRModel(
        id: "gemma-3-270m-burmese-fix",
        name: "Gemma 3 270M (SagarTan)",
        summary: "Fixes dictated text on this Mac, without the internet: drops fillers, stutters and words you take back, writes lists and adds punctuation, in Burmese and English. Turn it on in Settings › Dictation Cleanup.",
        repo: "saturngod/gemma-3-270m-burmese-fix-GGUF",
        subfolder: "",
        files: [GemmaText.modelFile],
        approxSize: "292 MB",
        kind: .gemmaText
    )

    /// Every model the Models pane offers.
    static let downloadable = all + [gemmaText]

    var isSpeech: Bool { kind != .gemmaText }

    /// Finds a speech model.
    static func find(_ id: String) -> ASRModel? { all.first { $0.id == id } }

    func remoteURL(for file: String) -> URL {
        let path = subfolder.isEmpty ? file : "\(subfolder)/\(file)"
        return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(path)")!
    }

    var localDirectory: URL { AppPaths.models.appendingPathComponent(id, isDirectory: true) }

    /// Written once every file is downloaded.
    var readyMarker: URL { localDirectory.appendingPathComponent(".ready") }

    /// Loads the model. Slow; call it off the main thread.
    nonisolated static func makeEngine(_ kind: Kind, directory: URL) throws -> SpeechEngine {
        switch kind {
        case .conformer: try ConformerCTC(directory: directory)
        case let .raj(variant): try RajEngine(directory: directory, variant: variant)
        case .nara: try NaraEngine(directory: directory)
        case .gemmaText: throw GemmaText.GemmaError.failed("it is not a speech model")
        }
    }

    var isReady: Bool { FileManager.default.fileExists(atPath: readyMarker.path) }
}

enum AppPaths {
    static let support: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("SagarTan", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    static var models: URL { support.appendingPathComponent("models", isDirectory: true) }
}
