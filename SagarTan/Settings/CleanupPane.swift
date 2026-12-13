import SwiftUI

/// Settings › Dictation Cleanup: fix dictated text before it is typed, with Gemma 3 270M on this Mac
/// or with the online AI chosen in Settings › Gemini.
struct CleanupPane: View {
    @Bindable var agy: Antigravity
    /// For Gemma's download state.
    var models: ModelManager
    /// Opens Settings › Models.
    var showModels: () -> Void = {}
    /// Opens Settings › Gemini.
    var showOnline: () -> Void = {}

    var body: some View {
        Form {
            Section {
                Toggle(isOn: $agy.isEnabled) {
                    Text("Clean up dictation")
                    Text("Fixes misheard words, English names written in Burmese, spacing and punctuation before the text is typed.")
                }
                Picker("Clean up with", selection: $agy.cleaner) {
                    Text("Gemma 3 270M (on this Mac, Experimental)").tag(Antigravity.Cleaner.gemma)
                    Text("Online: \(agy.provider.title)").tag(Antigravity.Cleaner.online)
                }
            } footer: {
                switch agy.cleaner {
                case .gemma:
                    if agy.isEnabled, !agy.isGemmaDownloaded {
                        Text("Gemma isn't downloaded yet: dictation is typed as transcribed until it is.")
                            .foregroundStyle(.orange)
                    }
                    Text("Everything stays on this Mac, and it works offline. Gemma removes fillers and words you take back, and adds punctuation. It never adds words, so a reply that doesn't fit is dropped and the text is typed as transcribed.")
                case .online:
                    if agy.isEnabled, !agy.isOnline {
                        Text("Offline: dictation is typed as transcribed until the Mac is back online.")
                            .foregroundStyle(.orange)
                    }
                    Text("Your audio stays on this Mac. The transcript is sent to \(agy.providerName), which adds a moment before the text is typed. If it fails, the text is typed as transcribed.")
                }
            }

            switch agy.cleaner {
            case .gemma: gemmaSection
            case .online: onlineSection
            }
        }
        .formStyle(.grouped)
    }

    @ViewBuilder private var gemmaSection: some View {
        let model = ASRModel.gemmaText
        Section {
            LabeledContent("Status") {
                HStack(spacing: 8) {
                    if models.readyIDs.contains(model.id) {
                        Label("Downloaded", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else if case let .downloading(progress) = models.phase(model) {
                        ProgressView(value: progress).frame(width: 120)
                        Text(progress, format: .percent.precision(.fractionLength(0))).monospacedDigit()
                    } else {
                        Text("Not downloaded").foregroundStyle(.secondary)
                        Button("Download (\(model.approxSize))") { models.install(model) }
                            .buttonStyle(.glass)
                    }
                    Button("Models…", action: showModels)
                        .buttonStyle(.glass)
                }
            }
        } header: {
            Text("Gemma 3 270M")
        } footer: {
            Text("Google's smallest Gemma model, fine-tuned for SagarTan on Burmese and English dictation and run with llama.cpp. It handles corrections, fillers, stutters and lists, but it is far smaller than Gemini: it may miss a correction or leave an English name in Burmese. It only cleans up dictation; Transcribe File uses the online AI.")
        }
    }

    @ViewBuilder private var onlineSection: some View {
        Section {
            LabeledContent("Provider") {
                HStack(spacing: 8) {
                    Text(agy.provider.title)
                    Button("Gemini Settings…", action: showOnline)
                        .buttonStyle(.glass)
                }
            }
        } footer: {
            Text("The same provider and model as Fix Text, Meeting Notes and Summary. Change them in Settings › Gemini.")
        }
    }
}
