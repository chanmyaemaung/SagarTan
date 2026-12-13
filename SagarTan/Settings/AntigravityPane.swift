import SwiftUI

/// Settings › Gemini: the online AI, the agy CLI or the Gemini API with the user's own key. It fixes
/// Transcribe File text and writes meeting notes and summaries, and cleans up dictation when Settings ›
/// Dictation Cleanup is set to it.
struct AntigravityPane: View {
    @Bindable var agy: Antigravity
    @State private var keyDraft = ""
    @State private var isEditingKey = false

    var body: some View {
        Form {
            Section {
                Picker("Provider", selection: $agy.provider) {
                    ForEach(Antigravity.Provider.allCases) { Text($0.title).tag($0) }
                }
            } footer: {
                if !agy.isOnline {
                    Text("Offline: \(agy.providerName) is unavailable until the Mac is back online.")
                        .foregroundStyle(.orange)
                }
                switch agy.provider {
                case .agy:
                    Text("Used for Fix Text, Meeting Notes and Summary in Transcribe File, and for dictation cleanup when it is set to Online. Your audio stays on this Mac: only the transcript is sent to Antigravity through the agy app.")
                case .gemini:
                    Text("Used for Fix Text, Meeting Notes and Summary in Transcribe File, and for dictation cleanup when it is set to Online. Your audio stays on this Mac: only the transcript is sent to Google's Gemini API with your own key.")
                }
            }

            switch agy.provider {
            case .agy: agySections
            case .gemini: geminiSections
            }

            Section {
                Picker("Language", selection: $agy.documentLanguage) {
                    ForEach(DocumentLanguage.all) { language in
                        Text(language.title).tag(language)
                        if language == .auto { Divider() }
                    }
                }
            } header: {
                Text("Meeting Notes & Summary")
            } footer: {
                Text("The language \(agy.providerName) writes meeting notes and summaries in, whatever language was spoken. Same as Transcript uses the language of the recording.")
            }
        }
        .formStyle(.grouped)
        .task {
            switch agy.provider {
            case .agy: if agy.availability == .unknown { await agy.refresh() }
            case .gemini: if agy.hasGeminiKey, agy.geminiModels.isEmpty { await agy.loadGeminiModels() }
            }
        }
    }

    // MARK: Gemini

    @ViewBuilder private var geminiSections: some View {
        Section {
            if agy.hasGeminiKey, !isEditingKey {
                LabeledContent("API Key") {
                    HStack(spacing: 8) {
                        Label("Saved in Keychain", systemImage: "checkmark.circle.fill")
                            .labelStyle(.iconOnly)
                            .foregroundStyle(.green)
                            .help("Saved in Keychain")
                        Button("Change") { keyDraft = ""; isEditingKey = true }
                            .buttonStyle(.glass)
                        Button("Remove", role: .destructive) { Task { await agy.setGeminiKey("") } }
                            .buttonStyle(.glass)
                    }
                }
            } else {
                LabeledContent("API Key") {
                    HStack(spacing: 8) {
                        SecureField("API Key", text: $keyDraft, prompt: Text("Paste your Gemini API key"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            .frame(maxWidth: 260)
                            .onSubmit(saveKey)
                        Button("Save", action: saveKey)
                            .buttonStyle(.glass)
                            .disabled(keyDraft.trimmingCharacters(in: .whitespaces).isEmpty)
                        if isEditingKey {
                            Button("Cancel") { keyDraft = ""; isEditingKey = false }
                                .buttonStyle(.glass)
                        }
                    }
                }
            }
        } header: {
            Text("Gemini API")
        } footer: {
            VStack(alignment: .leading, spacing: 4) {
                Text("Use your own key from Google AI Studio. It is kept in your Mac's Keychain and only sent to Google. Usage counts against your key's quota or billing.")
                Link("Get an API key at aistudio.google.com", destination: URL(string: "https://aistudio.google.com/apikey")!)
            }
        }

        if agy.hasGeminiKey {
            Section {
                if !agy.geminiModels.isEmpty {
                    Picker("Model", selection: $agy.geminiModelID) {
                        ForEach(agy.geminiModels) { Text($0.label).tag($0.id) }
                        if !agy.geminiModels.contains(where: { $0.id == agy.geminiModelID }) {
                            Text(agy.geminiModelID.isEmpty ? "None" : agy.geminiModelID).tag(agy.geminiModelID)
                        }
                    }
                }
                LabeledContent("Model ID") {
                    HStack(spacing: 8) {
                        TextField("Model ID", text: $agy.geminiModelID, prompt: Text("e.g. gemini-flash-latest"))
                            .labelsHidden()
                            .textFieldStyle(.roundedBorder)
                            .font(.body.monospaced())
                            .frame(maxWidth: 260)
                        if agy.isLoadingGeminiModels {
                            ProgressView().controlSize(.small)
                        } else {
                            Button("Refresh", systemImage: "arrow.clockwise") { Task { await agy.loadGeminiModels() } }
                                .labelStyle(.iconOnly)
                                .buttonStyle(.glass)
                                .help("Reload the model list from Gemini")
                        }
                    }
                }
            } header: {
                Text("Model")
            } footer: {
                if let error = agy.geminiModelsError {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                } else {
                    Text("A Flash model keeps the wait short. You can also type any Gemini model ID.")
                }
            }
        }
    }

    private func saveKey() {
        let key = keyDraft
        guard !key.trimmingCharacters(in: .whitespaces).isEmpty else { return }
        keyDraft = ""
        isEditingKey = false
        Task { await agy.setGeminiKey(key) }
    }

    // MARK: agy

    @ViewBuilder private var agySections: some View {
        Section {
            LabeledContent("Status") {
                HStack(spacing: 8) {
                    status
                    Button("Check") { Task { await agy.refresh() } }
                        .buttonStyle(.glass)
                        .disabled(agy.availability == .checking)
                }
            }
        } header: {
            Text("agy Command Line Tool")
        } footer: {
            if case .missing = agy.availability {
                Text("Install Antigravity's agy tool and sign in to it once in Terminal, then click Check.")
            } else {
                Text("Sign in to agy once in Terminal. SagarTan looks for agy on your shell's PATH and in ~/.local/bin, /opt/homebrew/bin and /usr/local/bin.")
            }
        }

        Section {
            if !agy.models.isEmpty {
                Picker("Model", selection: $agy.modelID) {
                    ForEach(agy.models) { Text($0.label).tag($0.id) }
                    if !agy.models.contains(where: { $0.id == agy.modelID }) {
                        Text(agy.modelID.isEmpty ? "None" : agy.modelID).tag(agy.modelID)
                    }
                }
            }
            LabeledContent("Model ID") {
                HStack(spacing: 8) {
                    TextField("Model ID", text: $agy.modelID, prompt: Text("e.g. gemini-…-low"))
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .font(.body.monospaced())
                        .frame(maxWidth: 260)
                    if agy.isLoadingModels {
                        ProgressView().controlSize(.small)
                    } else {
                        Button("Refresh", systemImage: "arrow.clockwise") { Task { await agy.loadModels() } }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.glass)
                            .help("Reload the model list from agy")
                    }
                }
            }
        } header: {
            Text("Model")
        } footer: {
            if let error = agy.modelsError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.orange)
            } else {
                Text("A faster model (such as one marked Low) keeps the wait short. You can also type any model ID agy accepts.")
            }
        }
    }

    @ViewBuilder private var status: some View {
        switch agy.availability {
        case .unknown:
            Text("Not checked").foregroundStyle(.secondary)
        case .checking:
            ProgressView().controlSize(.small)
        case let .ready(version, path):
            Label("agy \(version)", systemImage: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .help(path)
        case .missing:
            Label("Not found", systemImage: "xmark.circle.fill")
                .foregroundStyle(.orange)
        case let .failed(message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .lineLimit(2)
        }
    }
}
