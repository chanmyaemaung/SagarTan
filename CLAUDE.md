# SagarTan

A macOS menu-bar dictation app for Burmese (and English), in the spirit of FluidVoice but simpler.
Press the shortcut (default ⌥⌘, fires on release) to start; live text shows in a bar at the bottom
of the screen; press again to paste the transcript at the cursor. Esc cancels.

## Hard rules

- **Native only.** End users must not install Python, uv, Homebrew or anything else. Models run
  in-process: Accelerate (CPU/AMX) or llama.cpp (Metal). No ONNX Runtime: Microsoft's official
  repo/SPM package is gone and third-party ORT builds were rejected.
- Speech models are **downloaded from Hugging Face inside the app** (Settings), never bundled. The one
  exception is the 27 MB speaker model, which ships inside the app (see Speakers).
- Ported model code keeps its license: add a provenance header to derived files and update
  `SagarTan/Credits/ThirdPartyNotices.md` (bundled in the app). Nara SAR's UI label must say
  "Powered by Nara SAR".

## Layout

- `SagarTan/ASR/` — speech engines, all conforming to `SpeechEngine` (`transcribe([Float]) throws -> String`,
  16 kHz mono, blocking; call off the main thread).
  - `ConformerCTC` + `MelSpectrogram` + `SafeTensors`: freococo/myanmar_asr (24M Conformer, greedy CTC).
  - `RajEngine`: aungzaythant/Raj-0.6B or Raj-1.7B GGUF + mmproj (`RajEngine.Variant` `.small`/`.large`,
    `Kind.raj(variant)`) via llama.cpp/libmtmd. Prompt is
    `<|im_start|>user\n<__media__><|im_end|>\n<|im_start|>assistant\n`; output is `language …<asr_text>TEXT`.
  - `NaraAcoustic` + `NaraDecoder` + `NaraEngine` + `MappedFile`: YeeNyunn/nara-sar (wav2vec2-large,
    325M) with its CTC prefix beam search, `language.lm` char 6-gram LM and Burmese syllable gate.
- `SagarTan/Models/` — `ModelCatalog` (`ASRModel.all`, `Kind`, `makeEngine`) and `ModelManager` (downloads).
- `SagarTan/Dictation/` — `DictationController` (state machine, live loop), `AudioRecorder`, `AudioDevices`
  (mic picker), `HotkeyMonitor`/`Shortcut` (both in `Shortcut.swift`), `TextInserter` (⌘V paste, clipboard
  restore), `Transcriber`.
  - `AudioRecorder` uses an **AudioQueue**, not AVAudioEngine: the engine's input node stays locked to the
    default (aggregate) device's format, so a picked mic with a different sample rate records silence. The
    queue takes a device **UID** (`kAudioQueueProperty_CurrentDevice`) and converts to 16 kHz Float32 itself.
  - `AudioDevices` keys the selection by UID (`activeDeviceUID`, nil = system default) and hides Core Audio's
    private `CADefaultDeviceAggregate*` devices.
- `SagarTan/Overlay/` — non-activating bottom panel.
- `SagarTan/Settings/` — `MainWindowView` (in `SettingsView.swift`), the app's single window: a sidebar with Transcribe File plus the
  General / Models / Permissions settings panes (`AppPane`; `controller.pane` picks it from the menu).
- `SagarTan/FileTranscription/` — audio or video file (MP4/MOV/M4V) → 16 kHz via AVAssetReader (`AudioFileLoader`), pause-based `SpeechSegmenter`
  (≤15 s), `FileTranscription` job, Text/SRT export, `SegmentPlayer` (play one segment back via AVPlayer). Files have their own model (`fileModelID`), loaded in a
  second `Transcriber` only when it differs from the dictation model.
- `SagarTan/Speakers/` — speaker detection for Transcribe File (who speaks when; "Person 1, Person 2…").
  - `CAMPPlusEmbedder` (in use): WeSpeaker CAM++ (Wespeaker/wespeaker-voxceleb-campplus-LM, Apache 2.0) on Accelerate:
    FCM 2-D ResNet front end (stride along frequency only), dense TDNN blocks with context-aware masking (CAM, 100-frame
    segment means), TSTP pooling, 512-dim. `featureMap` runs once per segment (20 ms columns); `embedding(_:frames:)` pools
    any column range. ~0.5 s for a minute of audio. `Fbank` (torchaudio's Kaldi fbank, 80 bins, CMN) lives in `SpeakerEmbedder.swift`.
  - `SpeakerEmbedder`: the earlier WeSpeaker ResNet34 (pyannote/wespeaker-voxceleb-resnet34-LM, CC BY 4.0), no longer used.
    It split a narrator over music into several people; CAM++ didn't.
  - `TorchCheckpoint`: reads PyTorch zip checkpoints (stored entries) with a data-only pickle interpreter — never imports
    or calls anything. Use it for models that only ship `pytorch_model.bin`.
  - `Diarizer`: 2 s windows / ~1 s hop per segment → average-linkage clustering (NN-chain, cosine, `threshold` 0.46 or a
    fixed count; ≤3000 units, rest matched to centroids; clusters <3% folded in) → segments split at speaker changes:
    `changePoint` scores 0.8 s windows against each side's centroid (cumulative-sum change point, ~frame accurate),
    then `quietest` snaps within ±0.15 s to the middle of the quietest stretch so both pieces keep some silence. Runs before transcription in `FileTranscription.start` (`speakers`: -1 off, 0 auto, n).
  - The weights are **bundled**: `Speakers/Model/wespeaker-campplus.pt` (gitignored, the repo's `avg_model.pt`, 66 MB of
    which 37 MB is the unused training classifier) is copied to Resources by the synchronized group and loaded via
    `CAMPPlusEmbedder.bundledURL`. It is not in
    `ASRModel`/the Models pane. `scripts/fetch-speaker-model.sh` downloads it (sha256-checked); the "Check Speaker
    Model" build phase fails the build while it is missing, so no app or DMG ships without it.
  - Checked with a harness: (ResNet34) conv vs naive loops (~1e-6), fbank vs a pure-Python Kaldi fbank (1e-4). CAM++ has no
    PyTorch reference here; checked on a 4-voice `say` conversation (correct at 0.42–0.48) and a film clip with a narrator over
    music plus two speakers (correct only at 0.46). Speaker numbers are assigned after splitting, so they have no gaps.
- `SagarTan/Antigravity/` — optional AI text work. The `Antigravity` class holds settings. Two separate choices:
  - `provider` (`.agy` default, `.gemini`): the online AI, Settings pane "Gemini" (`AppPane.antigravity`). Does Transcribe File's
    Fix Text, Meeting Notes and Summary, and dictation cleanup when `cleaner == .online`. Gemma is not a provider.
  - `cleaner` (`.gemma`/`.online`, key `dictationCleaner`; old `aiProvider == "gemma"` migrates to `.gemma`) + `isEnabled`: dictation
    cleanup, Settings pane "Dictation Cleanup" (`AppPane.cleanup`, `CleanupPane.swift`). `cleanerName` labels the overlay.
  - agy: the user's Antigravity CLI (`agy`, run as a child process, prompt on stdin as stream-json, agent file in a temp work dir).
  - Gemini: `GeminiAPI` calls `streamGenerateContent?alt=sse` with the user's own key (`x-goog-api-key` header), same
    prompts as agy (`AgyCLI.systemPrompt`, `AgyDocument.systemPrompt(language:)`), least thinking for dictation (`quickThinking`).
    The key lives in the Keychain (`GeminiKeychain`); UserDefaults only records `geminiKeySaved`, so the Keychain is
    read on first use, not at launch. UI labels use `providerName`.
  `AgyCLI` (process, stream decoding), `Antigravity` (settings, state); pane in `Settings/AntigravityPane.swift`.
  On failure agy's own reason (stderr `AGY_ERROR` `short_error`, e.g. quota) surfaces as `AgyError.service`.
  Runs once per dictation at insert, never on live partials; skipped while offline (`NWPathMonitor`, `shouldCorrect`); on any failure the raw transcript is inserted.
  The prompt also applies the speaker's self-corrections ("10 PM, sorry, 9 PM" → "9 PM") and drops fillers; subtitle lines stay verbatim.
  - Gemma (`Cleaner.gemma`): `GemmaText` runs our fine-tune of Gemma 3 270M (Q8_0 GGUF, 292 MB, Gemma Terms
    of Use; HF repo saturngod/gemma-3-270m-burmese-fix-GGUF, MLX copy in ...-mlx; training code lives outside this repo) on llama.cpp. Prompt is one user turn with only
    the heard text, as trained. Works offline (`shouldCorrect` checks the download). Dictation only (`.subtitle` mode unused for now). `looksLikeFix` = the training evaluation's `safe`: every Burmese syllable
    (`pieces`, same syllable split as the training data) and other word of the reply was heard, no more often, except English names whose Burmese
    spelling was heard (`loanAllowance`, keep in step with the training data's `LOANWORDS`); `.subtitle` may only gain punctuation. Rejects ~4% (repeated
    list items, loops); then the raw transcript is pasted.
    Downloaded via `ASRModel.gemmaText` (`Kind.gemmaText`, not in `ASRModel.all`; `downloadable` = all + Gemma; `isSpeech`), shown in
    its own Models section; loaded on first use, freed by `unloadGemma()` on quit and on delete. ~0.1 s per dictation.
  Files: the Transcribe File toolbar's Fix Text button (manual only, independent of `isEnabled`) sends segments in batches of 20
  as `[n] text` lines (`AgyCLI.correctLines`/`parseLines`); a reply missing a line fails the batch; Restore Original Text undoes it.
  The same menu writes Meeting Notes / Summary (`AgyDocument`, `AgyCLI.write`): the whole transcript as `[m:ss] text`
  lines in one agy run with its own agent, Markdown back, streamed into `FileTranscription.documents` and shown in
  `DocumentSheet` (copy, save .md). Kept until the transcript is replaced; reopened as-is unless the text or language changed.
  Output language: `DocumentLanguage` (a language identifier, "" = same as transcript; `all` lists every macOS
  language, Chinese as Simplified/Traditional), `Antigravity.documentLanguage`, picked in the Gemini settings pane.
- `Packages/LlamaCpp/` — local SwiftPM package with the official ggml-org llama.cpp xcframework as a
  binary target (pinned tag + checksum). Update via new URL + `swift package compute-checksum`.

## Adding a model

1. Write an engine in `ASR/` conforming to `SpeechEngine` (`nonisolated`, `@unchecked Sendable`, lock if stateful).
2. Add a `Kind` case, an `ASRModel` entry (repo, subfolder, files, size) and a `makeEngine` branch.
3. Verify against a reference before wiring it in (see Testing).

## Build & run

```bash
./scripts/fetch-speaker-model.sh   # once after cloning: the bundled speaker model
xcodebuild -project SagarTan.xcodeproj -scheme SagarTan -configuration Debug -derivedDataPath /tmp/sagartan-dd build
```

- Swift 5 mode with `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`: mark engine/DSP types `nonisolated`.
- Debug uses `-O` (the Accelerate loops are ~20× slower unoptimised) and hardened runtime **off**
  (ad-hoc signing can't load llama.framework under library validation). Release keeps it on.
- App sandbox is off (needs global key monitoring and synthetic ⌘V).
- No signing team is set in the project: ad-hoc Debug builds lose the Accessibility grant on every rebuild,
  so paste falls back to "copied, press ⌘V". Setting a team in Signing & Capabilities fixes it.
- `build.sh` (local, gitignored) archives Release with Developer ID, builds the DMG, notarises and staples
  (`SKIP_NOTARIZE=1` to skip). It holds account settings: never commit it or copy its values elsewhere.
- llama.cpp's Metal backend asserts if the process exits with a model loaded; `Transcriber.unload()`
  runs on `willTerminate`.

## Testing engines

There are no unit tests. Engines are checked with a throwaway harness compiled with `swiftc -O` against
`SagarTan/ASR/*.swift` (add `-F <llama.xcframework/macos-arm64_x86_64> -framework llama -rpath` for Raj),
loading audio with AVAudioFile. Reference sample: myanmar_asr's `example.mp3`, expected
`စစ်ကောင်စီအတွက်လေယာဉ်ဆီရောင်းချဖြန့်ဖြူးပေးနေတဲ့လူ` (abrupt ending; engines pad trailing silence).
Nara's decoder is stdlib-only Python, so dump top-10 rows and compare with `sar_decoder.py` for parity.
Don't install Python packages to test.

## Not done yet

- Signing team in the Xcode project itself (only `build.sh` sets one), so Debug builds stay ad-hoc.
