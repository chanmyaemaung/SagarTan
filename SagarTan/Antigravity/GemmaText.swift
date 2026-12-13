// Runs Google's Gemma 3 270M, fine-tuned for SagarTan on Burmese and English dictation cleanup
// (huggingface.co/saturngod/gemma-3-270m-burmese-fix-GGUF), on llama.cpp. Gemma is provided under and subject to the Gemma Terms
// of Use (https://ai.google.dev/gemma/terms); see Credits/ThirdPartyNotices.md.

import Foundation
import llama

/// Fixes dictated text on this Mac with a fine-tuned Gemma 3 270M, the offline alternative to agy and
/// Gemini: it applies the speaker's corrections, drops fillers, stutters and "delete that", writes
/// lists, and adds punctuation. A reply that adds anything that wasn't heard is discarded.
nonisolated final class GemmaText: @unchecked Sendable {
    static let modelFile = "gemma-3-270m-burmese-fix-Q8_0.gguf"

    enum Mode: Sendable {
        /// Dictation: also apply the speaker's own corrections and drop fillers.
        case dictation
        /// Subtitle lines: keep every word, fix only punctuation and obvious slips.
        case subtitle
    }

    enum GemmaError: LocalizedError {
        case notDownloaded
        case loadFailed
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .notDownloaded: "Gemma 3 270M isn't downloaded. Download it in Settings › Models."
            case .loadFailed: "Couldn't load Gemma 3 270M. Delete it in Settings › Models and download it again."
            case let .failed(what): "Gemma couldn't fix the text: \(what)."
            }
        }
    }

    private static let contextSize: UInt32 = 4096
    private static let batchSize: UInt32 = 2048
    private let lock = NSLock()
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let vocab: OpaquePointer
    private let sampler: UnsafeMutablePointer<llama_sampler>
    private let batch: OpaquePointer

    init(directory: URL) throws {
        Self.initializeBackend()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        guard let model = llama_model_load_from_file(directory.appendingPathComponent(Self.modelFile).path, modelParams)
        else { throw GemmaError.loadFailed }

        var contextParams = llama_context_default_params()
        contextParams.n_ctx = Self.contextSize
        contextParams.n_batch = Self.batchSize
        contextParams.no_perf = true
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw GemmaError.loadFailed
        }

        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy())

        self.model = model
        self.context = context
        self.vocab = llama_model_get_vocab(model)
        self.sampler = sampler
        self.batch = llama_batch_ext_init(context)
    }

    deinit {
        llama_batch_ext_free(batch)
        llama_sampler_free(sampler)
        llama_free(context)
        llama_model_free(model)
    }

    /// Returns the fixed text, or `text` itself when the reply doesn't look like a fix of it.
    /// Blocking; call it off the main thread.
    func correct(_ text: String, mode: Mode) throws -> String {
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return text }
        lock.lock()
        defer { lock.unlock() }

        let prompt = Self.prompt(for: input)
        let tokens = tokenize(prompt)
        let inputTokens = tokenize(input).count
        // Too long for one pass: leave it as transcribed rather than cut it.
        guard !tokens.isEmpty, tokens.count + inputTokens * 2 + 64 < Int(Self.contextSize),
              tokens.count <= Int(Self.batchSize)
        else { return text }

        llama_memory_clear(llama_get_memory(context), true)
        llama_sampler_reset(sampler)

        llama_batch_ext_clear(batch)
        for (i, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(batch, 0, token)
            var position = llama_pos(i)
            llama_batch_ext_set_pos(batch, index, &position)
            llama_batch_ext_set_output_logits(batch, index, i == tokens.count - 1)
        }
        guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
            throw GemmaError.failed("reading the text")
        }

        var position = llama_pos(tokens.count)
        // Lists gain a number and a line break per item.
        let maxTokens = inputTokens * 2 + 32
        var bytes: [UInt8] = []
        var piece = [CChar](repeating: 0, count: 256)
        for _ in 0..<maxTokens {
            let token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            let n = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            if n > 0 { bytes += piece[0..<Int(n)].map { UInt8(bitPattern: $0) } }

            llama_batch_ext_clear(batch)
            let index = llama_batch_ext_add_token(batch, 0, token)
            llama_batch_ext_set_pos(batch, index, &position)
            llama_batch_ext_set_output_logits(batch, index, true)
            guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else {
                throw GemmaError.failed("writing the text")
            }
            position += 1
        }

        let reply = Self.clean(String(decoding: bytes, as: UTF8.self))
        return Self.looksLikeFix(reply, of: input, mode: mode) ? reply : text
    }

    private func tokenize(_ text: String) -> [llama_token] {
        let utf8 = Int32(text.utf8.count)
        var tokens = [llama_token](repeating: 0, count: Int(utf8) + 8)
        let count = llama_tokenize(vocab, text, utf8, &tokens, Int32(tokens.count), true, true)
        return count > 0 ? Array(tokens[0..<Int(count)]) : []
    }

    // MARK: Prompt

    /// The tuned model was trained on the transcript alone as the user turn, so no instructions or
    /// examples: they would only pull it away from what it learned.
    static func prompt(for text: String) -> String {
        "<start_of_turn>user\n\(text)<end_of_turn>\n<start_of_turn>model\n"
    }

    /// Strips what small models wrap a reply in: whitespace, quotes, a trailing turn marker.
    static func clean(_ reply: String) -> String {
        var text = reply
        if let end = text.range(of: "<end_of_turn>") { text = String(text[..<end.lowerBound]) }
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        for (open, close) in [("\"", "\""), ("“", "”"), ("'", "'")]
        where text.count > 1 && text.hasPrefix(open) && text.hasSuffix(close) {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespaces)
        }
        return text
    }

    // MARK: Checking the reply

    /// A fix may delete and move what was heard and add punctuation, list numbers and line breaks,
    /// never add anything: every Burmese syllable and other word of the reply must have been heard,
    /// no more often than heard. The one exception is an English name the training data turns a
    /// heard Burmese spelling into (ကေဘီဇက်ပေး → KBZPay). Tested on 300 unseen sentences, this
    /// rejected the two replies with an invented word and passed every other one. Subtitle lines
    /// keep every word, so there the reply must match the input apart from punctuation and spaces.
    static func looksLikeFix(_ reply: String, of input: String, mode: Mode) -> Bool {
        let heard = pieces(input), said = pieces(reply)
        guard !said.isEmpty else { return false }
        switch mode {
        case .subtitle:
            return said == heard
        case .dictation:
            var extra = said
            for (name, part) in extra {
                let allowed = (heard[name] ?? 0) + (loanAllowance[name].map { spellings in
                    spellings.contains { input.contains($0) } ? part : 0 } ?? 0)
                extra[name] = part > allowed ? part - allowed : nil
            }
            return extra.isEmpty
        }
    }

    /// English names (lowercased, word by word) and the Burmese spellings they may stand for, from
    /// the training data's `LOANWORDS`.
    private static let loanAllowance: [String: [String]] = {
        let loanwords: [String: [String]] = [
            "Google": ["ဂူဂဲလ်", "ဂူဂယ်"], "Google Meet": ["ဂူဂဲလ် မိ", "ဂူဂယ်မိ", "ဂူဂဲလ်မိ"],
            "YouTube": ["ယူကျု", "ယူကျုပ်"], "Facebook": ["ဖေ့စ်ဘွတ်ခ်", "ဖေ့ဘွတ်"],
            "TikTok": ["တစ်တော့", "တိတ်တော့ခ်"], "Instagram": ["အင်စတာဂရမ်"], "ChatGPT": ["ချတ်ဂျီပီတီ"],
            "Zoom": ["ဇွမ်း", "ဇုမ်း"], "Teams": ["တီးမ်", "တီးမ်း"], "Viber": ["ဗိုက်ဘာ"],
            "Telegram": ["တယ်လီဂရမ်"], "Messenger": ["မက်ဆင်ဂျာ"], "Gmail": ["ဂျီမေးလ်"],
            "Excel": ["အက်ဆဲလ်", "အိတ်ဆဲလ်"], "PDF": ["ပီဒီအက်ဖ်"], "PowerPoint": ["ပါဝါပွိုင့်"],
            "Word": ["ဝေါ့ဒ်"], "KBZPay": ["ကေဘီဇက်ပေး", "ကေဘီဇက် ပေး"], "WavePay": ["ဝေ့ဗ်ပေး", "ဝေ့ပေး"],
            "CB Pay": ["စီဘီပေး"], "Grab": ["ဂရက်ဘ်", "ဂရပ်"], "Foodpanda": ["ဖုဒ်ပန်ဒါ"],
            "iPhone": ["အိုင်ဖုန်း"], "Samsung": ["ဆမ်ဆောင်း"], "Xiaomi": ["ရှောင်မီ"],
            "AYA Pay": ["ဧရာပေး", "အေဝိုင်အေပေး"], "WhatsApp": ["ဝှတ်စ်အက်ပ်", "ဝပ်ဆက်"],
            "Google Drive": ["ဂူဂယ် ဒရိုက်ဗ်", "ဂူဂယ်ဒရိုက်ဗ်"], "Google Docs": ["ဂူဂယ် ဒေါ့ခ်", "ဂူဂယ်ဒေါ့ခ်"],
            "Google Sheets": ["ဂူဂယ် ရှီး", "ဂူဂယ်ရှီး"], "Outlook": ["အောက်လုတ်"], "Canva": ["ကန်ဗာ"],
            "CapCut": ["ကပ်ကတ်"], "Spotify": ["စပေါ်တီဖိုင်"], "Netflix": ["နက်ဖလစ်"],
            "Shopee": ["ရှော့ပီး", "ရှော့ပီ"], "Lazada": ["လာဇာဒါ"], "Toyota": ["တိုယိုတာ"],
            "Honda": ["ဟွန်ဒါ"], "Yamaha": ["ယာမာဟာ"], "Suzuki": ["ဆူဇူကီး"], "Vivo": ["ဗီဗို"],
            "Huawei": ["ဟွာဝေး"], "Realme": ["ရီးလ်မီ"], "Apple": ["အက်ပယ်"],
            "GrabFood": ["ဂရက်ဘ်ဖုဒ်"], "Oppo": ["အော်ပို"],
        ]
        var allowance: [String: [String]] = [:]
        for (english, spellings) in loanwords {
            for word in english.lowercased().split(separator: " ") { allowance[String(word), default: []] += spellings }
        }
        return allowance
    }()

    /// Counts of Burmese syllables and other words (lowercased), leaving out punctuation and the
    /// numbers that start list lines (၁။). Same split as the training data's `syllables`.
    static func pieces(_ text: String) -> [String: Int] {
        var text = listNumber.stringByReplacingMatches(
            in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "$1")
        text = String(text.lowercased().unicodeScalars.map { scalar -> Character in
            punctuation.contains(scalar) ? " " : Character(scalar)
        })
        var counts: [String: Int] = [:]
        for chunk in text.split(whereSeparator: \.isWhitespace) {
            var word = ""
            var burmese: Bool?
            func flush() {
                guard !word.isEmpty else { return }
                if burmese == true {
                    let range = NSRange(word.startIndex..., in: word)
                    let split = syllableStart.stringByReplacingMatches(in: word, range: range, withTemplate: " $1")
                    for syllable in split.split(separator: " ") { counts[String(syllable), default: 0] += 1 }
                } else {
                    counts[word, default: 0] += 1
                }
                word = ""
            }
            for scalar in chunk.unicodeScalars {
                let isBurmese = (0x1000...0x109F).contains(scalar.value)
                if burmese != nil, burmese != isBurmese { flush() }
                burmese = isBurmese
                word.unicodeScalars.append(scalar)
            }
            flush()
        }
        return counts
    }

    private static let punctuation = CharacterSet(charactersIn: ".,?!'\"။၊")
    private static let listNumber = try! NSRegularExpression(pattern: "(^|\n)[၀-၉]+။ ")
    private static let syllableStart = try! NSRegularExpression(
        pattern: #"((?<!\u1039)[\u1000-\u1021](?![\u103A\u1039])|[a-zA-Z0-9\u1023-\u102A\u103F\u104C-\u104F\u1040-\u1049\u104A\u104B])"#)

    private static let backend: Void = {
        llama_log_set({ _, _, _ in }, nil)
        llama_backend_init()
    }()

    private static func initializeBackend() { _ = backend }
}
