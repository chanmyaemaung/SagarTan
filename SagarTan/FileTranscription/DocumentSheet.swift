import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Meeting notes or a summary from Antigravity or Gemini: streams in while it writes, then copy or save as Markdown.
struct DocumentSheet: View {
    let job: FileTranscription
    let kind: AgyDocument
    let agy: Antigravity
    /// The audio file's name without extension, for the saved file.
    let baseName: String
    @Environment(\.dismiss) private var dismiss
    @State private var copied = false

    private var document: FileTranscription.Document? { job.documents[kind] }
    private var isWriting: Bool { document?.state == .writing }
    private var isOutOfDate: Bool { document.map { $0.source != job.documentSource } ?? false }


    var body: some View {
        VStack(spacing: 0) {
            content
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            footer
                .padding(16)
        }
        .frame(minWidth: 560, idealWidth: 640, minHeight: 420, idealHeight: 620)
    }

    @ViewBuilder private var content: some View {
        if case .failed(let message) = document?.state {
            ContentUnavailableView {
                Label("Couldn't Write \(kind.title)", systemImage: "exclamationmark.triangle")
            } description: {
                Text(message)
            } actions: {
                Button("Try Again") { job.writeDocument(kind, with: agy) }
                    .disabled(!agy.canWriteDocuments)
            }
        } else if let text = document?.text, !text.isEmpty {
            ScrollView {
                MarkdownView(markdown: text)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(24)
            }
            .defaultScrollAnchor(isWriting ? .bottom : .top)
        } else if isWriting {
            ProgressView("Writing \(kind.noun) with \(agy.providerName)…")
        } else {
            ContentUnavailableView(kind.title, systemImage: kind.systemImage)
        }
    }

    private var footer: some View {
        HStack(spacing: 10) {
            if isWriting {
                Button("Stop", systemImage: "stop.fill") { job.cancelDocument(kind) }
                    .fixedSize()
                ProgressView().controlSize(.small)
                Text("Writing \(kind.noun)…")
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            } else {
                Button("Write Again", systemImage: "arrow.clockwise") { job.writeDocument(kind, with: agy) }
                    .fixedSize()
                    .disabled(!agy.canWriteDocuments || job.documentSource.isEmpty)
                    .help(agy.canWriteDocuments ? "Write it again from the current transcript"
                          : "\(agy.providerName) needs an internet connection")
                if isOutOfDate {
                    Label("Transcript changed", systemImage: "exclamationmark.circle")
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .help("The transcript changed since this was written. Write Again to update it.")
                }
            }
            Spacer(minLength: 12)
            Group {
                Button(copied ? "Copied" : "Copy", systemImage: copied ? "checkmark" : "doc.on.doc", action: copy)
                    .disabled(!hasText)
                Button("Save…", systemImage: "square.and.arrow.down", action: save)
                    .disabled(!hasText)
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }
            .fixedSize()
        }
        .font(.callout)
    }

    private var hasText: Bool { !isWriting && !(document?.text.isEmpty ?? true) }

    private func copy() {
        guard let text = document?.text else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        copied = true
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            copied = false
        }
    }

    private func save() {
        guard let text = document?.text else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(baseName) \(kind.title).md"
        panel.allowedContentTypes = [UTType(filenameExtension: "md") ?? .plainText]
        panel.directoryURL = job.fileURL?.deletingLastPathComponent()
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try text.write(to: url, atomically: true, encoding: .utf8)
        } catch {
            NSAlert(error: error).runModal()
        }
    }
}

/// Just enough Markdown for agy's notes: `#` headings, `-`/`*`/numbered bullets, `- [ ]` tasks and
/// inline styles. Selectable, so a part can be copied.
private struct MarkdownView: View {
    let markdown: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
        .textSelection(.enabled)
    }

    private enum Block {
        case heading(Int, String)
        case bullet(String, marker: String, indent: Int)
        case paragraph(String)
    }

    private var blocks: [Block] {
        markdown.split(whereSeparator: \.isNewline).compactMap { raw in
            let indent = raw.prefix { $0 == " " }.count / 2
            let line = raw.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty, line != "---" else { return nil }
            if let hashes = line.firstIndex(where: { $0 != "#" }), hashes != line.startIndex,
               line[hashes] == " " {
                return .heading(line.distance(from: line.startIndex, to: hashes),
                                String(line[line.index(after: hashes)...]))
            }
            for (prefix, marker) in [("- [ ] ", "☐"), ("- [x] ", "☑"), ("- ", "•"), ("* ", "•")]
            where line.hasPrefix(prefix) {
                return .bullet(String(line.dropFirst(prefix.count)), marker: marker, indent: indent)
            }
            if let dot = line.firstIndex(of: "."), line[..<dot].allSatisfy(\.isNumber), !line[..<dot].isEmpty,
               line[line.index(after: dot)...].hasPrefix(" ") {
                return .bullet(String(line[line.index(dot, offsetBy: 2)...]),
                               marker: String(line[...dot]), indent: indent)
            }
            return .paragraph(line)
        }
    }

    @ViewBuilder private func view(for block: Block) -> some View {
        switch block {
        case .heading(let level, let text):
            Text(inline(text))
                .font(level <= 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
                .padding(.top, 8)
        case .bullet(let text, let marker, let indent):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(marker).foregroundStyle(.secondary)
                Text(inline(text))
            }
            .padding(.leading, CGFloat(indent) * 18)
        case .paragraph(let text):
            Text(inline(text))
        }
    }

    private func inline(_ text: String) -> AttributedString {
        (try? AttributedString(markdown: text,
                               options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(text)
    }
}
