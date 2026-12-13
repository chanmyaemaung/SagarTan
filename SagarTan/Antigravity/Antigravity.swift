import Foundation
import Network
import Observation

/// Settings and state for the online AI (the Antigravity CLI `agy`, or the Gemini API with the user's own
/// key), which does the Transcribe File Fix Text, meeting notes and summaries, and for dictation cleanup,
/// which uses either Gemma 3 270M on this Mac or that online AI (`cleaner`).
@Observable
final class Antigravity {
    enum Provider: String, CaseIterable, Identifiable {
        case agy
        case gemini

        var id: Self { self }
        var title: String {
            switch self {
            case .agy: "Antigravity (agy)"
            case .gemini: "Gemini API Key"
            }
        }
        /// For "Fixing text with …".
        var name: String {
            switch self {
            case .agy: "Antigravity"
            case .gemini: "Gemini"
            }
        }
    }

    /// Who cleans up dictation: Gemma on this Mac, or the online provider.
    enum Cleaner: String, CaseIterable, Identifiable {
        case gemma
        case online

        var id: Self { self }
    }

    enum Availability: Equatable {
        case unknown
        case checking
        case ready(version: String, path: String)
        case missing
        case failed(String)
    }

    /// Clean up dictation before inserting it.
    var isEnabled: Bool {
        didSet {
            UserDefaults.standard.set(isEnabled, forKey: "agyEnabled")
            if isEnabled, cleaner == .online, provider == .agy, models.isEmpty { Task { await refresh() } }
        }
    }

    /// Who cleans up dictation.
    var cleaner: Cleaner {
        didSet { UserDefaults.standard.set(cleaner.rawValue, forKey: "dictationCleaner") }
    }

    /// The online AI: file Fix Text, meeting notes, summaries, and dictation cleanup when `cleaner` is `.online`.
    var provider: Provider {
        didSet {
            UserDefaults.standard.set(provider.rawValue, forKey: "aiProvider")
            if provider == .agy, models.isEmpty { Task { await refresh() } }
            if provider == .gemini, hasGeminiKey, geminiModels.isEmpty { Task { await loadGeminiModels() } }
        }
    }

    /// The online provider's name, for labels such as "Fix Text with Gemini".
    var providerName: String { provider.name }

    /// Who cleans up dictation, for "Correcting with …".
    var cleanerName: String { cleaner == .gemma ? "Gemma" : provider.name }

    /// The agy model ID. Picked from `agy models`, or typed in.
    var modelID: String {
        didSet { UserDefaults.standard.set(modelID, forKey: "agyModel") }
    }

    /// The Gemini model ID. Picked from the API's model list, or typed in.
    var geminiModelID: String {
        didSet { UserDefaults.standard.set(geminiModelID, forKey: "geminiModel") }
    }

    /// The language meeting notes and summaries are written in.
    var documentLanguage: DocumentLanguage {
        didSet { UserDefaults.standard.set(documentLanguage.identifier, forKey: "documentLanguage") }
    }

    /// Whether a Gemini key is saved. Tracked in UserDefaults so the Keychain is only read when the key is used.
    private(set) var hasGeminiKey: Bool {
        didSet { UserDefaults.standard.set(hasGeminiKey, forKey: "geminiKeySaved") }
    }
    @ObservationIgnored private var cachedGeminiKey: String?

    private(set) var geminiModels: [AgyModel] = []
    private(set) var isLoadingGeminiModels = false
    private(set) var geminiModelsError: String?

    private(set) var availability: Availability = .unknown
    private(set) var models: [AgyModel] = []
    private(set) var isLoadingModels = false
    private(set) var modelsError: String?

    /// Whether the Mac has a usable network path. agy needs the internet, so correction is skipped offline.
    private(set) var isOnline = true
    @ObservationIgnored private let pathMonitor = NWPathMonitor()

    /// Whether the online provider can fix file text and write documents now.
    var isAvailable: Bool { isOnline }

    /// Meeting notes and summaries need the online provider.
    var canWriteDocuments: Bool { isOnline }

    /// Why the online provider can't be used now, for tooltips.
    var unavailableReason: String { "\(providerName) needs an internet connection" }

    /// Dictation cleanup runs only when it is turned on and its cleaner is available: Gemma once it is
    /// downloaded, the online provider while online.
    var shouldCorrect: Bool { isEnabled && (cleaner == .gemma ? isGemmaDownloaded : isOnline) }

    var isGemmaDownloaded: Bool { ASRModel.gemmaText.isReady }

    /// Loaded on first use and kept, since it's small (about 300 MB).
    @ObservationIgnored private var gemma: GemmaText?

    init() {
        isEnabled = UserDefaults.standard.bool(forKey: "agyEnabled")
        modelID = UserDefaults.standard.string(forKey: "agyModel") ?? ""
        // Gemma used to be a third provider; it now only cleans up dictation.
        let storedProvider = UserDefaults.standard.string(forKey: "aiProvider")
        provider = storedProvider.flatMap(Provider.init) ?? .agy
        cleaner = UserDefaults.standard.string(forKey: "dictationCleaner").flatMap(Cleaner.init)
            ?? (storedProvider == "gemma" ? .gemma : .online)
        geminiModelID = UserDefaults.standard.string(forKey: "geminiModel") ?? ""
        hasGeminiKey = UserDefaults.standard.bool(forKey: "geminiKeySaved")
        documentLanguage = DocumentLanguage(identifier: UserDefaults.standard.string(forKey: "documentLanguage") ?? "")
        pathMonitor.pathUpdateHandler = { [weak self] path in
            let online = path.status == .satisfied
            Task { @MainActor in self?.isOnline = online }
        }
        pathMonitor.start(queue: DispatchQueue(label: "SagarTan.agy.network"))
    }

    deinit { pathMonitor.cancel() }

    // MARK: Gemma

    private func gemmaEngine() async throws -> GemmaText {
        if let gemma { return gemma }
        let model = ASRModel.gemmaText
        guard model.isReady else { throw GemmaText.GemmaError.notDownloaded }
        let engine = try await Task.detached { try GemmaText(directory: model.localDirectory) }.value
        gemma = engine
        return engine
    }

    /// Frees Gemma. llama.cpp's Metal backend asserts if the app quits with a model loaded, and a
    /// deleted download must not stay in use.
    func unloadGemma() { gemma = nil }

    private func gemmaCorrect(_ text: String, mode: GemmaText.Mode) async throws -> String {
        let engine = try await gemmaEngine()
        return try await Task.detached { try engine.correct(text, mode: mode) }.value
    }

    /// Checks the binary, then loads the model list.
    func refresh() async {
        await check()
        if case .ready = availability { await loadModels() }
    }

    /// Runs `agy --version`.
    func check() async {
        availability = .checking
        let found = await Task.detached { AgyCLI.locate() }.value
        guard let binary = found else {
            availability = .missing
            return
        }
        do {
            let version = try await AgyCLI.version(binary)
            availability = .ready(version: version, path: binary.path)
        } catch {
            availability = .failed(error.localizedDescription)
        }
    }

    /// Runs `agy models`. Picks the first model if none is chosen yet.
    func loadModels() async {
        isLoadingModels = true
        modelsError = nil
        defer { isLoadingModels = false }
        do {
            guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
                throw AgyError.notInstalled
            }
            let list = try await AgyCLI.models(binary)
            models = list
            if list.isEmpty {
                modelsError = AgyError.modelsUnavailable.localizedDescription
            } else if modelID.trimmingCharacters(in: .whitespaces).isEmpty {
                // Low effort spends far fewer thinking tokens and answers sooner; plenty for fixing text.
                modelID = (list.first { $0.id.hasSuffix("-low") } ?? list[0]).id
            }
        } catch {
            modelsError = error.localizedDescription
        }
    }

    // MARK: Gemini

    /// Saves the key in the Keychain (an empty key removes it), then loads the model list to check it.
    func setGeminiKey(_ key: String) async {
        let key = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if key.isEmpty {
            GeminiKeychain.delete()
            cachedGeminiKey = nil
            hasGeminiKey = false
            geminiModels = []
            geminiModelsError = nil
            return
        }
        guard GeminiKeychain.save(key) else {
            geminiModelsError = "The key could not be saved in the Keychain."
            return
        }
        cachedGeminiKey = key
        hasGeminiKey = true
        await loadGeminiModels()
    }

    private func geminiKey() throws -> String {
        if let cachedGeminiKey { return cachedGeminiKey }
        guard hasGeminiKey, let key = GeminiKeychain.read(), !key.isEmpty else {
            throw GeminiError.noKey
        }
        cachedGeminiKey = key
        return key
    }

    /// Loads the Gemini model list, which also checks the key. Picks a Flash model if none is chosen yet.
    func loadGeminiModels() async {
        isLoadingGeminiModels = true
        geminiModelsError = nil
        defer { isLoadingGeminiModels = false }
        do {
            let list = try await GeminiAPI.models(key: try geminiKey())
            geminiModels = list
            if list.isEmpty {
                geminiModelsError = GeminiError.modelsUnavailable.localizedDescription
            } else if geminiModelID.trimmingCharacters(in: .whitespaces).isEmpty,
                      let preferred = GeminiAPI.preferredModel(in: list) {
                geminiModelID = preferred.id
            }
        } catch {
            geminiModelsError = error.localizedDescription
        }
    }

    /// Makes sure a Gemini model is chosen before a request.
    private func geminiModel() async throws -> (model: String, key: String) {
        let key = try geminiKey()
        if geminiModelID.trimmingCharacters(in: .whitespaces).isEmpty { await loadGeminiModels() }
        guard !geminiModelID.trimmingCharacters(in: .whitespaces).isEmpty else { throw GeminiError.noModel }
        return (geminiModelID, key)
    }

    // MARK: Requests

    /// Cleans up dictated `text` with the chosen cleaner. `preview` gets the streamed reply on the main actor.
    /// Throws `CancellationError` if the calling task is cancelled.
    func correct(_ text: String, preview: @escaping (String) -> Void = { _ in }) async throws -> String {
        if cleaner == .gemma { return try await gemmaCorrect(text, mode: .dictation) }
        switch provider {
        case .agy: return try await agyCorrect(text, preview: preview)
        case .gemini:
            let (model, key) = try await geminiModel()
            return try await GeminiAPI.correct(text, model: model, key: key) { partial in
                Task { @MainActor in preview(partial) }
            }
        }
    }

    /// Corrects subtitle lines in one request, with the online provider.
    func correctLines(_ lines: [String]) async throws -> [String] {
        switch provider {
        case .agy: return try await agyCorrectLines(lines)
        case .gemini:
            let (model, key) = try await geminiModel()
            return try await GeminiAPI.correctLines(lines, model: model, key: key)
        }
    }

    /// Writes meeting notes or a summary from a transcript in one request. `preview` gets the streamed
    /// reply on the main actor.
    func write(_ kind: AgyDocument, language: DocumentLanguage, transcript: String,
               preview: @escaping (String) -> Void = { _ in }) async throws -> String {
        switch provider {
        case .agy: return try await agyWrite(kind, language: language, transcript: transcript, preview: preview)
        case .gemini:
            let (model, key) = try await geminiModel()
            return try await GeminiAPI.write(kind, language: language, transcript: transcript, model: model, key: key) { partial in
                Task { @MainActor in preview(partial) }
            }
        }
    }

    // MARK: agy requests

    private func agyCorrect(_ text: String, preview: @escaping (String) -> Void = { _ in }) async throws -> String {
        guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
            throw AgyError.notInstalled
        }
        return try await AgyCLI.correct(text, model: modelID, binary: binary) { partial in
            Task { @MainActor in preview(partial) }
        }
    }

    /// Corrects subtitle lines (one agy run per call). Loads the model list first if no model is chosen.
    private func agyCorrectLines(_ lines: [String]) async throws -> [String] {
        if modelID.trimmingCharacters(in: .whitespaces).isEmpty { await refresh() }
        guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
            throw AgyError.notInstalled
        }
        return try await AgyCLI.correctLines(lines, model: modelID, binary: binary)
    }

    /// Writes meeting notes or a summary from a transcript in one agy run. `preview` gets the streamed
    /// reply on the main actor. Loads the model list first if no model is chosen.
    private func agyWrite(_ kind: AgyDocument, language: DocumentLanguage, transcript: String,
                          preview: @escaping (String) -> Void) async throws -> String {
        if modelID.trimmingCharacters(in: .whitespaces).isEmpty { await refresh() }
        guard let binary = await Task.detached(operation: { AgyCLI.locate() }).value else {
            throw AgyError.notInstalled
        }
        return try await AgyCLI.write(kind, language: language, transcript: transcript, model: modelID, binary: binary) { partial in
            Task { @MainActor in preview(partial) }
        }
    }
}
