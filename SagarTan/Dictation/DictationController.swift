import AppKit
import AVFoundation
import Observation

/// Ties it together: shortcut → record + live transcript in the overlay → shortcut → paste.
@Observable
final class DictationController {
    enum State: Equatable {
        case idle
        case loading
        case listening
        case finishing
        /// Antigravity is fixing the transcript before it is inserted.
        case correcting
        case error(String)
    }

    private(set) var state: State = .idle
    private(set) var liveText = ""
    private(set) var level: Float = 0

    var shortcut: Shortcut {
        didSet {
            hotkeys.shortcut = shortcut
            if let data = try? JSONEncoder().encode(shortcut) {
                UserDefaults.standard.set(data, forKey: "shortcut")
            }
        }
    }

    var selectedModelID: String {
        didSet {
            UserDefaults.standard.set(selectedModelID, forKey: "selectedModel")
            preload()
        }
    }

    /// Model for the Transcribe File window, chosen separately from the dictation model.
    var fileModelID: String {
        didSet { UserDefaults.standard.set(fileModelID, forKey: "fileModel") }
    }

    /// Speaker labels for files: -1 off, 0 work out how many people, n that many.
    var fileSpeakers: Int {
        didSet { UserDefaults.standard.set(fileSpeakers, forKey: "fileSpeakers") }
    }

    /// The file model if it's downloaded, otherwise the dictation model.
    var fileModel: ASRModel? {
        if let model = ASRModel.find(fileModelID), models.readyIDs.contains(model.id) { return model }
        return selectedModel
    }

    var shortcutHint: String { shortcut.display }
    var selectedModel: ASRModel? { ASRModel.find(selectedModelID) }

    let models = ModelManager()
    let microphones = AudioDevices()
    let files = FileTranscription()
    /// Optional correction of dictated text with the Antigravity CLI before it is inserted.
    let agy = Antigravity()
    /// The main window's selected pane, so the menu can open it where it's needed.
    var pane: AppPane?
    private let hotkeys = HotkeyMonitor()
    private let recorder = AudioRecorder()
    private let transcriber = Transcriber()
    /// Used only when files use a different model than dictation, so neither unloads the other's.
    private let fileTranscriber = Transcriber()
    @ObservationIgnored private lazy var panel = OverlayPanel(controller: self)
    @ObservationIgnored private var liveTask: Task<Void, Never>?
    @ObservationIgnored private var hideTask: Task<Void, Never>?

    init() {
        if let data = UserDefaults.standard.data(forKey: "shortcut"),
           let saved = try? JSONDecoder().decode(Shortcut.self, from: data) {
            // Older builds could save a key with only fn (e.g. "fn ←"), which would now take that
            // key away from every app.
            shortcut = saved.normalized ?? .default
        } else {
            shortcut = .default
        }
        selectedModelID = UserDefaults.standard.string(forKey: "selectedModel") ?? ASRModel.all[0].id
        fileModelID = UserDefaults.standard.string(forKey: "fileModel")
            ?? UserDefaults.standard.string(forKey: "selectedModel") ?? ASRModel.all[0].id
        fileSpeakers = UserDefaults.standard.object(forKey: "fileSpeakers") as? Int ?? 0

        hotkeys.shortcut = shortcut
        hotkeys.onTrigger = { [weak self] in self?.toggle() }
        hotkeys.onEscape = { [weak self] in self?.cancel() }
        hotkeys.start()
        preload()

        // llama.cpp's Metal backend asserts if the process exits with a model still loaded.
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification,
                                               object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.transcriber.unload()
                self?.fileTranscriber.unload()
                self?.agy.unloadGemma()
            }
        }
    }

    /// Transcribes an audio file with the selected model, for the Transcribe File window.
    func transcribeFile(_ url: URL) {
        let model = fileModel
        if model?.id == selectedModelID {
            fileTranscriber.unload()
            files.start(url, model: model, transcriber: transcriber, speakers: fileSpeakers)
        } else {
            files.start(url, model: model, transcriber: fileTranscriber, speakers: fileSpeakers)
        }
    }

    /// Frees the file-only model when the Transcribe File window closes.
    func releaseFileModel() {
        guard !files.isBusy else { return }
        fileTranscriber.unload()
    }

    /// While the settings window records a new shortcut, the old one must not fire.
    func pauseHotkey(_ paused: Bool) { hotkeys.isPaused = paused }

    /// Loads the selected model in the background so the first dictation starts quickly.
    func preload() {
        guard let model = selectedModel, model.isReady else { return }
        Task { try? await transcriber.prepare(model) }
    }

    func toggle() {
        switch state {
        case .idle, .error: start()
        case .listening, .loading: finish()
        case .finishing, .correcting: break
        }
    }

    // MARK: Flow

    private func start() {
        hideTask?.cancel()
        liveText = ""
        guard let model = selectedModel, model.isReady else {
            return showError("Download a model in SagarTan Settings first.")
        }
        guard AVCaptureDevice.authorizationStatus(for: .audio) != .denied else {
            return showError("Microphone access is off. Turn it on in System Settings › Privacy.")
        }
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            AVCaptureDevice.requestAccess(for: .audio) { _ in }
            return
        }
        do {
            try recorder.start(deviceUID: microphones.activeDeviceUID)
        } catch {
            return showError("Couldn't start the microphone: \(error.localizedDescription)")
        }
        state = .loading
        panel.present()

        liveTask = Task { [weak self] in
            guard let self else { return }
            do {
                try await transcriber.prepare(model)
            } catch {
                recorder.stop()
                return showError(error.localizedDescription)
            }
            if state == .loading { state = .listening }
            await liveLoop()
        }
        Task { [weak self] in
            while let self, state == .listening || state == .loading {
                level = recorder.currentLevel
                try? await Task.sleep(for: .milliseconds(60))
            }
        }
    }

    /// Re-transcribes everything recorded so far, as fast as the model allows.
    private func liveLoop() async {
        var transcribedCount = 0
        while state == .listening, !Task.isCancelled {
            let audio = recorder.snapshot
            if audio.count - transcribedCount >= Int(AudioRecorder.sampleRate * 0.4) {
                transcribedCount = audio.count
                if let text = try? await transcriber.transcribe(audio), state == .listening {
                    liveText = text
                }
            } else {
                try? await Task.sleep(for: .milliseconds(150))
            }
        }
    }

    private func finish() {
        recorder.stop()
        level = 0
        state = .finishing
        let audio = recorder.snapshot
        let previous = liveTask
        liveTask = Task { [weak self] in
            guard let self else { return }
            await previous?.value // let an in-flight partial finish; the helper runs one job at a time
            guard state == .finishing else { return }
            do {
                var text = try await transcriber.transcribe(audio)
                guard state == .finishing else { return }
                var correctionProblem: String?
                if agy.shouldCorrect, !text.isEmpty { // offline: insert as transcribed, without calling agy
                    state = .correcting
                    liveText = ""
                    do {
                        text = try await agy.correct(text) { [weak self] partial in
                            guard let self, state == .correcting else { return }
                            liveText = partial
                        }
                    } catch is CancellationError {
                        return
                    } catch {
                        // Never lose the dictation: insert it as transcribed and say why.
                        correctionProblem = error.localizedDescription
                    }
                    guard state == .correcting else { return }
                }
                hide()
                try? await Task.sleep(for: .milliseconds(120))
                if TextInserter.insert(text) == .copiedOnly {
                    TextInserter.requestAccessibility()
                    showError("Copied — press ⌘V to paste. Allow SagarTan in Accessibility to insert automatically.",
                              for: .seconds(6))
                } else if let correctionProblem {
                    showError("Inserted without correction. \(correctionProblem)", for: .seconds(6))
                }
            } catch is CancellationError {
                return
            } catch {
                showError(error.localizedDescription)
            }
        }
    }

    private func cancel() {
        guard state != .idle else { return }
        recorder.stop()
        liveTask?.cancel()
        hide()
    }

    private func hide() {
        state = .idle
        liveText = ""
        level = 0
        panel.orderOut(nil)
    }

    private func showError(_ message: String, for duration: Duration = .seconds(3)) {
        state = .error(message)
        panel.present()
        hideTask?.cancel()
        hideTask = Task { [weak self] in
            try? await Task.sleep(for: duration)
            guard !Task.isCancelled, let self, case .error = state else { return }
            hide()
        }
    }
}
