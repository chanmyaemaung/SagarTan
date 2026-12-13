import Foundation
import Observation

/// Downloads models from Hugging Face.
@Observable
final class ModelManager {
    enum Phase: Equatable {
        case idle
        case downloading(Double)
        case failed(String)
    }

    private(set) var phases: [String: Phase] = [:]
    private(set) var readyIDs: Set<String> = []
    private var tasks: [String: Task<Void, Never>] = [:]

    init() { refresh() }

    func refresh() {
        readyIDs = Set(ASRModel.downloadable.filter(\.isReady).map(\.id))
    }

    func phase(_ model: ASRModel) -> Phase { phases[model.id] ?? .idle }

    func isBusy(_ model: ASRModel) -> Bool {
        switch phase(model) {
        case .downloading: true
        default: false
        }
    }

    func install(_ model: ASRModel) {
        guard tasks[model.id] == nil else { return }
        tasks[model.id] = Task {
            do {
                try await download(model)
                FileManager.default.createFile(atPath: model.readyMarker.path, contents: Data())
                phases[model.id] = .idle
            } catch is CancellationError {
                phases[model.id] = .idle
            } catch {
                phases[model.id] = .failed(error.localizedDescription)
            }
            tasks[model.id] = nil
            refresh()
        }
    }

    func cancel(_ model: ASRModel) {
        tasks[model.id]?.cancel()
    }

    func delete(_ model: ASRModel) {
        cancel(model)
        try? FileManager.default.removeItem(at: model.localDirectory)
        phases[model.id] = .idle
        refresh()
    }

    // MARK: Download

    private func download(_ model: ASRModel) async throws {
        let dir = model.localDirectory
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let sizes = await remoteSizes(model)
        let total = Double(max(sizes.values.reduce(0, +), 1))
        var done: Int64 = 0
        phases[model.id] = .downloading(0)

        for file in model.files {
            try Task.checkCancellation()
            let dest = dir.appendingPathComponent(file)
            if let size = sizes[file],
               let attrs = try? FileManager.default.attributesOfItem(atPath: dest.path),
               (attrs[.size] as? Int64) == size {
                done += size
                continue // already have it from an earlier attempt
            }
            let base = done
            try await Self.fetch(model.remoteURL(for: file), to: dest) { received in
                Task { @MainActor in
                    self.phases[model.id] = .downloading(Double(base + received) / total)
                }
            }
            done += sizes[file] ?? 0
        }
    }

    /// File sizes from the Hugging Face tree API, so progress covers the whole model.
    private func remoteSizes(_ model: ASRModel) async -> [String: Int64] {
        var path = "https://huggingface.co/api/models/\(model.repo)/tree/main"
        if !model.subfolder.isEmpty { path += "/\(model.subfolder)" }
        guard let url = URL(string: path),
              let (data, _) = try? await URLSession.shared.data(from: url),
              let items = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
        else { return [:] }
        var result: [String: Int64] = [:]
        for item in items {
            guard let p = item["path"] as? String, let size = item["size"] as? NSNumber else { continue }
            result[(p as NSString).lastPathComponent] = size.int64Value
        }
        return result
    }

    nonisolated private static func fetch(
        _ url: URL, to dest: URL, progress: @escaping @Sendable (Int64) -> Void
    ) async throws {
        let box = TaskBox()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                let task = URLSession.shared.downloadTask(with: url) { tmp, response, error in
                    if let error { return cont.resume(throwing: error) }
                    if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                        return cont.resume(throwing: DownloadError.http(http.statusCode, url.lastPathComponent))
                    }
                    guard let tmp else { return cont.resume(throwing: DownloadError.http(0, url.lastPathComponent)) }
                    do {
                        try? FileManager.default.removeItem(at: dest)
                        try FileManager.default.moveItem(at: tmp, to: dest)
                        cont.resume()
                    } catch {
                        cont.resume(throwing: error)
                    }
                }
                box.task = task
                task.resume()
                Task.detached {
                    while task.state == .running || task.state == .suspended {
                        progress(task.countOfBytesReceived)
                        try? await Task.sleep(for: .milliseconds(250))
                    }
                }
            }
        } onCancel: {
            box.task?.cancel()
        }
    }

}

nonisolated private final class TaskBox: @unchecked Sendable {
    var task: URLSessionTask?
}

enum DownloadError: LocalizedError {
    case http(Int, String)

    var errorDescription: String? {
        switch self {
        case let .http(code, file): "Download of \(file) failed (HTTP \(code))."
        }
    }
}
