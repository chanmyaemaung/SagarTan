import AVFoundation
import SwiftUI

/// Where the main window's sidebar points.
enum AppPane: String, CaseIterable, Identifiable {
    case transcribe, general, models, cleanup, antigravity, permissions

    static let settings: [AppPane] = [.general, .models, .cleanup, .antigravity, .permissions]

    var id: Self { self }
    var title: String {
        switch self {
        case .transcribe: "Transcribe File"
        case .general: "General"
        case .models: "Models"
        case .cleanup: "Dictation Cleanup"
        case .antigravity: "Gemini"
        case .permissions: "Permissions"
        }
    }
    var symbol: String {
        switch self {
        case .transcribe: "waveform.badge.plus"
        case .general: "gearshape"
        case .models: "waveform"
        case .cleanup: "text.badge.checkmark"
        case .antigravity: "sparkles"
        case .permissions: "lock.shield"
        }
    }
}

/// The one app window: Transcribe File plus the settings panes, in a System Settings–style sidebar.
/// On macOS 26 the sidebar and toolbar are Liquid Glass; panes use standard controls.
struct MainWindowView: View {
    @Bindable var controller: DictationController
    @State private var permissions = PermissionStatus()
    @Environment(\.openWindow) private var openWindow
    /// Always both columns: the sidebar toggle is removed, so a sidebar dragged shut (and remembered
    /// by the window) could not be brought back.
    @State private var columns = NavigationSplitViewVisibility.all

    private var pane: AppPane { controller.pane ?? .general }

    var body: some View {
        NavigationSplitView(columnVisibility: $columns) {
            List(selection: $controller.pane) {
                Section {
                    row(.transcribe)
                }
                Section("Settings") {
                    ForEach(AppPane.settings) { row($0) }
                }
            }
            .navigationSplitViewColumnWidth(min: 200, ideal: 210, max: 260)
            .toolbar(removing: .sidebarToggle)
        } detail: {
            Group {
                switch pane {
                case .transcribe: FileTranscriptionView(controller: controller)
                case .general: GeneralPane(controller: controller)
                case .models: ModelsPane(controller: controller)
                case .cleanup: CleanupPane(agy: controller.agy, models: controller.models,
                                           showModels: { controller.pane = .models },
                                           showOnline: { controller.pane = .antigravity })
                case .antigravity: AntigravityPane(agy: controller.agy)
                case .permissions: PermissionsPane(status: permissions, comeBack: bringToFront)
                }
            }
            .navigationTitle(pane.title)
        }
        .frame(minWidth: 780, minHeight: 540)
        .onChange(of: columns) { _, new in
            if new != .all { columns = .all }
        }
        .onAppear {
            if controller.pane == nil {
                controller.pane = controller.models.readyIDs.isEmpty ? .models
                    : permissions.missingCount > 0 ? .permissions : .transcribe
            }
        }
        .onAppear {
            // A menu-bar app's window has no Dock icon, so it gets lost behind System Settings or a
            // permission prompt. Act as a regular app (Dock, ⌘-Tab) while the window is open.
            NSApp.setActivationPolicy(.regular)
        }
        .onDisappear {
            controller.releaseFileModel()
            NSApp.setActivationPolicy(.accessory)
        }
        .task { await permissions.watch() }
        .onChange(of: permissions.microphone) { _, new in
            if new == .authorized { bringToFront() }
        }
        .onChange(of: permissions.accessibility) { _, granted in
            if granted { bringToFront() }
        }
    }

    /// Pulls the window back in front after the user answers a prompt or grants access in System Settings.
    private func bringToFront() {
        openWindow(id: "main")
        NSApp.activate()
    }

    private func row(_ pane: AppPane) -> some View {
        Label(pane.title, systemImage: pane.symbol)
            .badge(pane == .permissions ? permissions.missingCount : 0)
            .tag(pane)
    }
}

// MARK: General

private struct GeneralPane: View {
    @Bindable var controller: DictationController

    var body: some View {
        Form {
            Section {
                LabeledContent("Start and insert") {
                    ShortcutRecorder(controller: controller)
                }
            } header: {
                Text("Dictation")
            } footer: {
                Text("Press once to start dictating and again to type the text at your cursor. Press Esc to cancel.")
            }

            Section {
                MicrophonePicker(devices: controller.microphones)
            } header: {
                Text("Microphone")
            } footer: {
                if controller.microphones.isSelectedMissing {
                    Label("The chosen microphone isn't connected, so the system default is used.",
                          systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                }
            }

        }
        .formStyle(.grouped)
    }
}

// MARK: Models

private struct ModelsPane: View {
    @Bindable var controller: DictationController

    private var ready: [ASRModel] { ASRModel.all.filter { controller.models.readyIDs.contains($0.id) } }

    var body: some View {
        Form {
            Section {
                if ready.isEmpty {
                    LabeledContent("Dictation model") {
                        Text("Download a model below").foregroundStyle(.secondary)
                    }
                } else {
                    Picker("Dictation model", selection: $controller.selectedModelID) {
                        ForEach(ready) { Text($0.name).tag($0.id) }
                    }
                }
            } footer: {
                Text("Used for dictation. Transcribe File has its own model picker. Models run on this Mac; your audio never leaves it.")
            }

            Section("Available Models") {
                ForEach(ASRModel.all) { model in
                    ModelRow(model: model, controller: controller)
                }
            }

            Section {
                ModelRow(model: .gemmaText, controller: controller)
            } header: {
                Text("Clean Up Text (Experimental)")
            } footer: {
                Text("Optional. Turn it on in Settings › Dictation Cleanup to clean up dictation offline, instead of sending it to Gemini.")
            }
        }
        .formStyle(.grouped)
    }
}

private struct ModelRow: View {
    let model: ASRModel
    var controller: DictationController
    @State private var confirmingDelete = false

    private var manager: ModelManager { controller.models }
    private var ready: Bool { manager.readyIDs.contains(model.id) }
    private var inUse: Bool {
        guard ready else { return false }
        return model.isSpeech ? controller.selectedModelID == model.id : controller.agy.isEnabled && controller.agy.cleaner == .gemma
    }

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: model.isSpeech ? (ready ? "waveform.circle.fill" : "waveform.circle")
                                             : (ready ? "text.badge.checkmark" : "text.badge.plus"))
                .font(.title)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(ready ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(model.name).font(.headline)
                    if inUse {
                        Text("In Use")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.tint)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.15), in: .capsule)
                    }
                }
                Text(model.summary)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 4) {
                    Text(model.approxSize)
                    Text("·")
                    Link(model.repo, destination: URL(string: "https://huggingface.co/\(model.repo)")!)
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                status
            }

            Spacer(minLength: 12)
            actions
        }
        .padding(.vertical, 6)
        .animation(.snappy, value: manager.phase(model))
        .onChange(of: manager.readyIDs) { old, new in
            guard model.isSpeech, !old.contains(model.id), new.contains(model.id) else { return }
            if !new.contains(controller.selectedModelID) { controller.selectedModelID = model.id }
            controller.preload()
        }
        .confirmationDialog("Delete \(model.name)?", isPresented: $confirmingDelete) {
            Button("Delete", role: .destructive) {
                if !model.isSpeech { controller.agy.unloadGemma() }
                manager.delete(model)
            }
        } message: {
            Text("This frees \(model.approxSize). You can download it again at any time.")
        }
    }

    @ViewBuilder private var status: some View {
        switch manager.phase(model) {
        case let .downloading(progress):
            ProgressView(value: progress) {
                Text("Downloading… \(progress, format: .percent.precision(.fractionLength(0)))")
                    .font(.caption)
                    .monospacedDigit()
            }
            .padding(.top, 2)
        case let .failed(message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .font(.caption)
                .foregroundStyle(.red)
                .textSelection(.enabled)
        case .idle:
            EmptyView()
        }
    }

    @ViewBuilder private var actions: some View {
        if manager.isBusy(model) {
            Button("Cancel") { manager.cancel(model) }
                .buttonStyle(.glass)
        } else if ready {
            HStack(spacing: 8) {
                if model.isSpeech, !inUse {
                    Button("Use") { controller.selectedModelID = model.id }
                        .buttonStyle(.glass)
                        .help("Use for dictation")
                }
                Menu {
                    Button("Show in Finder", systemImage: "folder") {
                        NSWorkspace.shared.activateFileViewerSelecting([model.localDirectory])
                    }
                    Divider()
                    Button("Delete Download…", systemImage: "trash", role: .destructive) {
                        confirmingDelete = true
                    }
                } label: {
                    Label("More", systemImage: "ellipsis")
                        .labelStyle(.iconOnly)
                }
                .menuIndicator(.hidden)
                .buttonStyle(.glass)
                .fixedSize()
                .help("More actions for \(model.name)")
            }
        } else {
            Button("Download", systemImage: "arrow.down.circle") { manager.install(model) }
                .buttonStyle(.glassProminent)
        }
    }
}

// MARK: Permissions

@Observable
final class PermissionStatus {
    private(set) var microphone = AVCaptureDevice.authorizationStatus(for: .audio)
    private(set) var accessibility = TextInserter.hasAccessibility

    var missingCount: Int { (microphone == .authorized ? 0 : 1) + (accessibility ? 0 : 1) }

    /// Re-checks every second while the window is open, since grants happen in System Settings.
    func watch() async {
        while !Task.isCancelled {
            refresh()
            try? await Task.sleep(for: .seconds(1))
        }
    }

    func refresh() {
        microphone = AVCaptureDevice.authorizationStatus(for: .audio)
        accessibility = TextInserter.hasAccessibility
    }
}

private struct PermissionsPane: View {
    var status: PermissionStatus
    var comeBack: () -> Void

    var body: some View {
        Form {
            Section {
                row("Microphone", symbol: "mic.fill", granted: status.microphone == .authorized,
                    detail: "To hear you while you dictate.") {
                    if status.microphone == .notDetermined {
                        AVCaptureDevice.requestAccess(for: .audio) { _ in
                            DispatchQueue.main.async {
                                status.refresh()
                                comeBack()
                            }
                        }
                    } else {
                        open("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
                    }
                }
                row("Accessibility", symbol: "accessibility", granted: status.accessibility,
                    detail: "To notice the shortcut in any app and type the text at your cursor.") {
                    TextInserter.requestAccessibility()
                    open("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
                }
            } footer: {
                Text("Changes you make in System Settings show up here automatically.")
            }
        }
        .formStyle(.grouped)
    }

    private func row(_ title: String, symbol: String, granted: Bool, detail: String,
                     action: @escaping () -> Void) -> some View {
        LabeledContent {
            if granted {
                Label("Allowed", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green)
            } else {
                Button("Allow…", action: action)
                    .buttonStyle(.glassProminent)
            }
        } label: {
            Label {
                Text(title)
                Text(detail)
            } icon: {
                Image(systemName: symbol)
                    .foregroundStyle(.white)
                    .frame(width: 24, height: 24)
                    .background(granted ? Color.green : .orange, in: .rect(cornerRadius: 6))
            }
        }
        .padding(.vertical, 2)
    }

    private func open(_ url: String) {
        if let u = URL(string: url) { NSWorkspace.shared.open(u) }
    }
}

// MARK: Controls

private struct MicrophonePicker: View {
    @Bindable var devices: AudioDevices

    var body: some View {
        Picker("Input", selection: $devices.selectedUID) {
            Text(devices.defaultName.isEmpty ? "System default" : "System default (\(devices.defaultName))")
                .tag(String?.none)
            if !devices.inputs.isEmpty { Divider() }
            ForEach(devices.inputs) { device in
                Text(device.name).tag(Optional(device.uid))
            }
            if devices.isSelectedMissing, let uid = devices.selectedUID {
                Text("Disconnected microphone").tag(Optional(uid))
            }
        }
    }
}

private struct ShortcutRecorder: View {
    var controller: DictationController
    @State private var recording = false
    @State private var peak: NSEvent.ModifierFlags = []
    @State private var monitor: Any?
    /// A key was pressed during this hold of the modifiers.
    @State private var sawKey = false

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            row
            if recording {
                // A key another app holds as its hot key never reaches this window, so holding
                // ⌃⌘ and pressing it would look like ⌃⌘ alone.
                Text("If a key doesn't show up, another app already uses that combination.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.trailing)
            }
        }
        .animation(.snappy, value: recording)
        .onDisappear(perform: stop)
    }

    private var row: some View {
        HStack(spacing: 8) {
            if !recording && controller.shortcut != .default {
                Button("Reset to Default", systemImage: "arrow.counterclockwise") {
                    controller.shortcut = .default
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .help("Reset to \(Shortcut.default.display)")
            }
            Button {
                recording ? stop() : begin()
            } label: {
                Text(recording ? (peak.isEmpty ? "Type Shortcut…" : Shortcut(modifiers: peak.rawValue).display)
                               : controller.shortcut.display)
                    .font(.system(.body, design: .rounded).weight(.semibold))
                    .foregroundStyle(recording ? AnyShapeStyle(.tint) : AnyShapeStyle(.primary))
                    .frame(minWidth: 96)
                    .contentTransition(.numericText())
            }
            .buttonStyle(.glass)
            .help(recording ? "Press the new shortcut, or Esc to cancel" : "Click to record a new shortcut")
            .accessibilityLabel("Shortcut \(controller.shortcut.display)")
            .accessibilityHint("Records a new shortcut")
        }
    }

    private func begin() {
        recording = true
        peak = []
        sawKey = false
        controller.pauseHotkey(true)
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { event in
            handle(event)
            return nil
        }
    }

    private func handle(_ event: NSEvent) {
        var flags = event.modifierFlags.intersection(Shortcut.relevant)
        if event.type == .keyDown {
            guard !event.isARepeat else { return }
            if event.keyCode == 53, flags.isEmpty { stop(); return } // Esc cancels
            // Only a key pressed while modifiers are held stops them saving on release; a bare key
            // has no release to reset the flag.
            if !peak.isEmpty { sawKey = true }
            flags.remove(.function) // can't be part of a hot key; see Shortcut.normalized
            let pressed = Shortcut(modifiers: flags.rawValue, keyCode: event.keyCode,
                                   keyLabel: Shortcut.label(for: event))
            // A key needs a modifier (F-keys excepted), mustn't be one of macOS's own shortcuts,
            // and macOS must accept it as a hot key.
            guard let candidate = pressed.normalized, !candidate.isReservedBySystem,
                  HotkeyMonitor.canRegister(candidate) else {
                NSSound.beep()
                return
            }
            controller.shortcut = candidate
            stop()
            return
        }
        if flags.isEmpty {
            // All modifiers released. A modifier-only shortcut needs at least two keys, and not
            // if a key was pressed with them: that key was refused, not left out.
            if !sawKey, let candidate = Shortcut(modifiers: peak.rawValue).normalized {
                controller.shortcut = candidate
                stop()
            }
            peak = []
            sawKey = false
        } else {
            peak.formUnion(flags)
        }
    }

    private func stop() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        recording = false
        controller.pauseHotkey(false)
    }
}

