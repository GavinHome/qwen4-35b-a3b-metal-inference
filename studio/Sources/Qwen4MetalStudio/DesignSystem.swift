import SwiftUI

/// Builds a color that resolves differently for light and dark appearance.
private func studioAdaptiveColor(light: Color, dark: Color) -> Color {
    Color(nsColor: NSColor(name: nil) { appearance in
        let isDark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        return isDark ? NSColor(dark) : NSColor(light)
    })
}

private extension Color {
    init(studioHex hex: UInt32) {
        self.init(
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0
        )
    }
}

/// Design tokens for the v6/v7 single-page layout. Every token resolves in
/// both light and dark appearance; dark values follow the approved mockup
/// palette (#0d1117 canvas, GitHub-style accents).
enum StudioTheme {
    // MARK: Surfaces

    /// Window background: systemBackground / #0d1117.
    static let background = studioAdaptiveColor(
        light: Color(studioHex: 0xFFFFFF),
        dark: Color(studioHex: 0x0D1117)
    )
    /// Card surface: secondarySystemBackground / #161b22.
    static let card = studioAdaptiveColor(
        light: Color(studioHex: 0xF2F2F7),
        dark: Color(studioHex: 0x161B22)
    )
    /// Hairline: separator / #21262d.
    static let border = studioAdaptiveColor(
        light: Color.black.opacity(0.115),
        dark: Color(studioHex: 0x21262D)
    )
    /// Console surface: very light gray / near-black.
    static let logBackground = studioAdaptiveColor(
        light: Color(studioHex: 0xF6F8FA),
        dark: Color(studioHex: 0x010409)
    )

    // MARK: Text

    /// Primary label color.
    static let text = studioAdaptiveColor(
        light: Color(studioHex: 0x1F2328),
        dark: Color(studioHex: 0xE6EDF3)
    )
    /// Secondary label color.
    static let textSecondary = studioAdaptiveColor(
        light: Color(studioHex: 0x59636E),
        dark: Color(studioHex: 0x8B949E)
    )

    // MARK: Accents

    /// Success / start button: #238636.
    static let green = studioAdaptiveColor(
        light: Color(studioHex: 0x1A7F37),
        dark: Color(studioHex: 0x238636)
    )
    /// Primary brand accent: #1f6feb.
    static let blue = studioAdaptiveColor(
        light: Color(studioHex: 0x0969DA),
        dark: Color(studioHex: 0x1F6FEB)
    )
    /// Transient states (starting, downloading): #f0883e.
    static let orange = studioAdaptiveColor(
        light: Color(studioHex: 0xBC4C00),
        dark: Color(studioHex: 0xF0883E)
    )
    /// Destructive / stop: #f85149.
    static let red = studioAdaptiveColor(
        light: Color(studioHex: 0xCF222E),
        dark: Color(studioHex: 0xF85149)
    )
    /// Logo gradient tail / speculative features: #a371f3.
    static let purple = studioAdaptiveColor(
        light: Color(studioHex: 0x8250DF),
        dark: Color(studioHex: 0xA371F3)
    )

    /// Subtle row stripe for dense lists.
    static let stripe = studioAdaptiveColor(
        light: Color.black.opacity(0.035),
        dark: Color.white.opacity(0.02)
    )

    // MARK: Legacy aliases

    /// Previous token names retained for views outside the single page
    /// (ChatView, ModelDownloadSheet).
    static let canvas = background
    static let canvasSecondary = background
    static let surface = card
    static let surfaceRaised = card
    static let insetBackground = logBackground
    static let primaryText = text
    static let secondaryText = textSecondary
    static let accent = blue
    static let accentSecondary = orange
    static let info = blue
    static let warning = orange
    static let danger = red
    static let success = green
}

// MARK: - Duration formatting

enum StudioFormat {
    /// Latency in milliseconds shown in the unit that reads best: below one
    /// second as milliseconds, below one minute as seconds, then as minutes.
    static func duration(milliseconds ms: Double) -> String {
        switch ms {
        case ..<999.5:
            String(format: "%.0f ms", ms)
        case ..<59_950:
            String(format: "%.1f s", ms / 1_000)
        default:
            String(format: "%.1f min", ms / 60_000)
        }
    }
}

// MARK: - Shared components

struct StudioPageHeader: View {
    let eyebrow: String
    let title: String
    let subtitle: String
    var trailing: () -> AnyView = { AnyView(EmptyView()) }

    var body: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 7) {
                Text(eyebrow.uppercased())
                    .font(.system(size: 10, weight: .bold, design: .rounded))
                    .tracking(1.6)
                    .foregroundStyle(StudioTheme.blue)
                Text(title)
                    .font(.system(size: 24, weight: .semibold, design: .rounded))
                    .foregroundStyle(StudioTheme.text)
                Text(subtitle)
                    .font(.system(size: 13))
                    .foregroundStyle(StudioTheme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 20)
            trailing()
        }
    }
}

struct StudioTag: View {
    let title: String
    var tint: Color = StudioTheme.blue
    var systemImage: String? = nil

    var body: some View {
        HStack(spacing: 5) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: 9, weight: .bold))
            }
            Text(title)
                .font(.system(size: 10, weight: .semibold, design: .rounded))
                .lineLimit(1)
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(tint.opacity(0.11), in: Capsule())
        .overlay {
            Capsule().stroke(tint.opacity(0.20), lineWidth: 1)
        }
    }
}

/// Hoverable "?" badge that carries a per-row explanation.
struct StudioInfoBadge: View {
    let text: String

    var body: some View {
        Image(systemName: "questionmark.circle")
            .font(.system(size: 11))
            .foregroundStyle(StudioTheme.textSecondary)
            .help(text)
    }
}

struct StudioEmptyState: View {
    let systemImage: String
    let title: String
    let message: String
    var action: () -> AnyView = { AnyView(EmptyView()) }

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: systemImage)
                .font(.system(size: 30, weight: .light))
                .foregroundStyle(StudioTheme.blue.opacity(0.85))
                .frame(width: 68, height: 68)
                .background(StudioTheme.blue.opacity(0.08), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            Text(title)
                .font(.system(size: 17, weight: .semibold, design: .rounded))
                .foregroundStyle(StudioTheme.text)
            Text(message)
                .font(.system(size: 12))
                .foregroundStyle(StudioTheme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 390)
            action()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(40)
    }
}

// MARK: - Buttons

/// A solid, filled button style whose fill and label colors are pinned to
/// concrete values and rendered entirely in SwiftUI. The system
/// `.borderedProminent` / `.bordered` styles derive their fill from
/// `Color.accentColor`, which AppKit re-resolves when the window loses key
/// focus — on an unfocused window the accent fill washes out and the label
/// can render blank. This style ignores window focus entirely, so buttons
/// look identical whether the window is key or not.
struct StudioSolidButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    /// Fill color. StudioTheme colors only adapt to light/dark appearance,
    /// never to window focus.
    var tint: Color
    var font: Font = .system(size: 12, weight: .semibold)
    var cornerRadius: CGFloat = 6
    var horizontalPadding: CGFloat = 16
    var verticalPadding: CGFloat = 5
    /// Optional minimum width for the whole button (padding included).
    var minWidth: CGFloat? = nil

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(font)
            .foregroundStyle(Color.white)
            .padding(.horizontal, horizontalPadding)
            .padding(.vertical, verticalPadding)
            .frame(minWidth: minWidth, alignment: .center)
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(tint.opacity(configuration.isPressed ? 0.78 : 1))
            )
            .opacity(isEnabled ? 1 : 0.4)
            .contentShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
    }
}

// MARK: - State colors

extension EngineSupervisor.RunState {
    var tint: Color {
        switch self {
        case .running: StudioTheme.green
        case .starting, .stopping: StudioTheme.orange
        case .failed: StudioTheme.red
        case .stopped: StudioTheme.textSecondary
        }
    }
}

extension ModelCompleteness {
    var tint: Color {
        switch self {
        case .ready: StudioTheme.green
        case .missingWeights, .emptyWeights, .missingShards, .incompleteDownload: StudioTheme.orange
        case .invalidConfig, .invalidIndex: StudioTheme.red
        }
    }
}
