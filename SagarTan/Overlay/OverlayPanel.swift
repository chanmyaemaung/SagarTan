import AppKit
import SwiftUI

/// A borderless panel pinned to the bottom of the screen that never takes focus,
/// so the app you're typing into keeps its cursor.
final class OverlayPanel: NSPanel {
    private static let size = NSSize(width: 640, height: 150)

    init(controller: DictationController) {
        super.init(contentRect: NSRect(origin: .zero, size: Self.size),
                   styleMask: [.borderless, .nonactivatingPanel],
                   backing: .buffered, defer: true)
        isFloatingPanel = true
        level = .statusBar
        backgroundColor = .clear
        isOpaque = false
        hasShadow = false
        ignoresMouseEvents = true
        hidesOnDeactivate = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        contentView = NSHostingView(rootView: OverlayView(controller: controller))
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    func present() {
        let mouse = NSEvent.mouseLocation
        let screen = NSScreen.screens.first { $0.frame.contains(mouse) } ?? NSScreen.main
        if let visible = screen?.visibleFrame {
            setFrameOrigin(NSPoint(x: visible.midX - Self.size.width / 2, y: visible.minY + 24))
        }
        orderFrontRegardless()
    }
}

struct OverlayView: View {
    var controller: DictationController

    var body: some View {
        VStack {
            Spacer(minLength: 0)
            HStack(alignment: .center, spacing: 14) {
                indicator
                    .frame(width: 44, height: 28)
                Text(displayText)
                    .font(.system(size: 17))
                    .foregroundStyle(isPlaceholder ? .white.opacity(0.55) : .white)
                    .lineLimit(2)
                    .truncationMode(.head)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .animation(.easeOut(duration: 0.15), value: displayText)
                Text(controller.shortcutHint)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.white.opacity(0.45))
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 14)
            .frame(minHeight: 56)
            .background(
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .fill(.black.opacity(0.82))
                    .overlay(RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .strokeBorder(.white.opacity(0.12)))
            )
            .shadow(color: .black.opacity(0.3), radius: 12, y: 4)
            .padding(.horizontal, 12)
            .padding(.bottom, 8)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var isPlaceholder: Bool { controller.liveText.isEmpty }

    private var displayText: String {
        switch controller.state {
        case let .error(msg): msg
        case .loading: "Loading model…"
        case .finishing where controller.liveText.isEmpty: "Transcribing…"
        case .correcting where controller.liveText.isEmpty: "Correcting with \(controller.agy.cleanerName)…"
        default: controller.liveText.isEmpty ? "Listening…" : controller.liveText
        }
    }

    @ViewBuilder private var indicator: some View {
        switch controller.state {
        case .error:
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
        case .loading, .finishing:
            ProgressView().controlSize(.small).tint(.white)
        case .correcting:
            Image(systemName: "sparkles")
                .font(.system(size: 18))
                .foregroundStyle(.white)
                .symbolEffect(.pulse)
        default:
            Waveform(level: controller.level)
        }
    }
}

struct Waveform: View {
    var level: Float
    private let weights: [Float] = [0.45, 0.75, 1.0, 0.75, 0.45]

    var body: some View {
        HStack(spacing: 4) {
            ForEach(weights.indices, id: \.self) { i in
                Capsule()
                    .fill(.white)
                    .frame(width: 4, height: CGFloat(4 + 24 * level * weights[i]))
            }
        }
        .animation(.easeOut(duration: 0.12), value: level)
    }
}
