import Foundation
import Security

nonisolated enum GeminiError: LocalizedError, Equatable {
    case noKey
    case noModel
    case timedOut
    case modelsUnavailable
    case failed
    /// The API's own explanation, such as an invalid key or a used-up quota.
    case service(String)

    var errorDescription: String? {
        switch self {
        case .noKey: "Add your Gemini API key in Settings › Gemini."
        case .noModel: "Choose a Gemini model in Settings › Gemini."
        case .timedOut: "Gemini took too long to answer."
        case .modelsUnavailable: "Gemini models could not be loaded. Check your API key, then retry."
        case .failed: "Gemini did not return a complete result. Check the model, then retry."
        case .service(let message): "Gemini: \(message)"
        }
    }
}

/// Talks to the Gemini API (generativelanguage.googleapis.com) with the user's own API key.
/// Uses the same prompts as the agy agent, so both providers correct and write the same way.
nonisolated enum GeminiAPI {
    static let base = URL(string: "https://generativelanguage.googleapis.com/v1beta/")!

    /// Models that can generate text, newest Gemini first as the API lists them.
    static func models(key: String) async throws -> [AgyModel] {
        var request = URLRequest(url: base.appendingPathComponent("models").appending(queryItems: [
            URLQueryItem(name: "pageSize", value: "1000"),
        ]))
        request.setValue(key, forHTTPHeaderField: "x-goog-api-key")
        request.timeoutInterval = 20
        let (data, response) = try await URLSession.shared.data(for: request)
        try check(response, body: data)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = json["models"] as? [[String: Any]] else { throw GeminiError.modelsUnavailable }
        return list.compactMap { model in
            guard let name = model["name"] as? String, name.hasPrefix("models/gemini"),
                  let methods = model["supportedGenerationMethods"] as? [String],
                  methods.contains("generateContent") else { return nil }
            let id = String(name.dropFirst("models/".count))
            // Image, audio and embedding variants can't answer with plain text.
            guard !["image", "tts", "audio", "embedding", "live"].contains(where: id.contains) else { return nil }
            return AgyModel(id: id, label: (model["displayName"] as? String) ?? id)
        }
    }

    /// The model picked when none is chosen yet: a Flash model answers fastest.
    static func preferredModel(in models: [AgyModel]) -> AgyModel? {
        if let latest = models.first(where: { $0.id == "gemini-flash-latest" }) { return latest }
        let flash = models.filter { $0.id.contains("flash") }
        let stable = flash.first { !$0.id.contains("lite") && !$0.id.contains("preview") }
        return stable ?? flash.first ?? models.first
    }

    /// Corrects dictated text. `preview` gets the reply streamed so far, on a background task.
    static func correct(_ text: String, model: String, key: String, timeout seconds: Int = 60,
                        preview: (@Sendable (String) -> Void)? = nil) async throws -> String {
        let reply = try await generate(system: AgyCLI.systemPrompt, content: "<transcript>\n\(text)\n</transcript>",
                                       model: model, key: key, timeout: seconds, preview: preview)
        let corrected = AgyCLI.clean(reply)
        // An empty or far longer reply means the model answered the text instead of correcting it.
        guard !corrected.isEmpty, corrected.count <= text.count * 2 + 60 else { throw GeminiError.failed }
        return corrected
    }

    /// Corrects subtitle lines in one request, sent as `[1] …` lines.
    static func correctLines(_ lines: [String], model: String, key: String) async throws -> [String] {
        let text = lines.enumerated().map { "[\($0.offset + 1)] \($0.element)" }.joined(separator: "\n")
        let reply = try await correct(text, model: model, key: key, timeout: 30 + 6 * lines.count)
        do {
            return try AgyCLI.parseLines(reply, count: lines.count)
        } catch {
            throw GeminiError.failed
        }
    }

    /// Writes meeting notes or a summary from a whole transcript. Returns Markdown.
    static func write(_ kind: AgyDocument, language: DocumentLanguage, transcript: String, model: String, key: String,
                      preview: (@Sendable (String) -> Void)? = nil) async throws -> String {
        let seconds = min(600, 90 + transcript.count / 40)
        let reply = try await generate(system: kind.systemPrompt(language: language), content: "<transcript>\n\(transcript)\n</transcript>",
                                       model: model, key: key, timeout: seconds, preview: preview, quick: false)
        let text = AgyCLI.clean(reply)
        guard !text.isEmpty else { throw GeminiError.failed }
        return text
    }

    /// One streamed `streamGenerateContent` call. Returns the whole reply. Cancelling the task stops it.
    /// `quick` asks for as little thinking as the model allows, to keep dictation waits short.
    private static func generate(system: String, content: String, model: String, key: String,
                                 timeout seconds: Int, preview: (@Sendable (String) -> Void)?,
                                 quick: Bool = true) async throws -> String {
        let key = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { throw GeminiError.noKey }
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty, !model.contains("/"), !model.contains("?") else { throw GeminiError.noModel }

        var body: [String: Any] = [
            "systemInstruction": ["parts": [["text": system]]],
            "contents": [["role": "user", "parts": [["text": content]]]],
        ]
        if quick, let thinking = quickThinking(for: model) {
            body["generationConfig"] = ["thinkingConfig": thinking]
        }

        var request = URLRequest(url: base.appendingPathComponent("models/\(model):streamGenerateContent")
            .appending(queryItems: [URLQueryItem(name: "alt", value: "sse")]))
        request.httpMethod = "POST"
        request.setValue(key, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        request.timeoutInterval = TimeInterval(seconds)

        return try await withThrowingTaskGroup(of: String.self) { group in
            group.addTask {
                try await stream(request, preview: preview)
            }
            group.addTask {
                try await Task.sleep(for: .seconds(seconds))
                throw GeminiError.timedOut
            }
            defer { group.cancelAll() }
            return try await group.next()!
        }
    }

    /// The least thinking a model accepts: Gemini 3 takes a level, 2.5 Flash a zero budget.
    /// Pro models can't turn thinking off, so they keep their default.
    static func quickThinking(for model: String) -> [String: Any]? {
        if model.hasPrefix("gemini-3") { return ["thinkingLevel": "low"] }
        if model.hasPrefix("gemini-2.5-flash") || model == "gemini-flash-latest"
            || model == "gemini-flash-lite-latest" { return ["thinkingBudget": 0] }
        return nil
    }

    /// Reads the server-sent events: each `data:` line is a JSON chunk whose candidate parts carry text.
    private static func stream(_ request: URLRequest, preview: (@Sendable (String) -> Void)?) async throws -> String {
        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            var data = Data()
            for try await byte in bytes {
                data.append(byte)
                if data.count > 64_000 { break }
            }
            try check(response, body: data)
        }

        var text = ""
        var finished = false
        for try await line in bytes.lines {
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst("data:".count).trimmingCharacters(in: .whitespaces)
            guard let data = payload.data(using: .utf8),
                  let chunk = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                throw GeminiError.failed
            }
            if let error = chunk["error"] as? [String: Any] {
                throw GeminiError.service((error["message"] as? String) ?? "request failed")
            }
            if let feedback = chunk["promptFeedback"] as? [String: Any], let reason = feedback["blockReason"] as? String {
                throw GeminiError.service("the request was blocked (\(reason))")
            }
            guard let candidate = (chunk["candidates"] as? [[String: Any]])?.first else { continue }
            let parts = (candidate["content"] as? [String: Any])?["parts"] as? [[String: Any]] ?? []
            let delta = parts.filter { $0["thought"] as? Bool != true }.compactMap { $0["text"] as? String }.joined()
            if !delta.isEmpty {
                text += delta
                preview?(text)
            }
            if let reason = candidate["finishReason"] as? String {
                guard reason == "STOP" else { throw GeminiError.service("the answer stopped early (\(reason))") }
                finished = true
            }
        }
        guard finished else { throw GeminiError.failed }
        return text
    }

    /// Throws the API's error message for a non-200 response.
    private static func check(_ response: URLResponse, body: Data) throws {
        guard let http = response as? HTTPURLResponse, http.statusCode != 200 else { return }
        let message = ((try? JSONSerialization.jsonObject(with: body)) as? [String: Any])
            .flatMap { $0["error"] as? [String: Any] }
            .flatMap { $0["message"] as? String }
        throw GeminiError.service(message.map { String($0.prefix(300)) } ?? "HTTP \(http.statusCode)")
    }
}

/// The Gemini API key, kept in the login Keychain (never in UserDefaults).
nonisolated enum GeminiKeychain {
    private static let service = "SagarTan.GeminiAPIKey"
    private static let account = "default"

    private static var query: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }

    static func read() -> String? {
        var query = query
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    @discardableResult
    static func save(_ key: String) -> Bool {
        SecItemDelete(query as CFDictionary)
        var item = query
        item[kSecValueData as String] = Data(key.utf8)
        item[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
    }

    static func delete() {
        SecItemDelete(query as CFDictionary)
    }
}
