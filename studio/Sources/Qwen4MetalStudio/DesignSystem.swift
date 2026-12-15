import SwiftUI

enum StudioTheme {
    /// Builds a color that resolves differently for light and dark appearance.
    private static func adaptive(light: Color, dark: Color) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let isDark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            return isDark ? NSColor(dark) : NSColor(light)
        })
    }

    static let canvas = adaptive(
        light: Color(red: 0.953, green: 0.961, blue: 0.976),
        dark: Color(red: 0.027, green: 0.039, blue: 0.055)
    )
    static let canvasSecondary = adaptive(
        light: Color(red: 0.910, green: 0.925, blue: 0.949),
        dark: Color(red: 0.043, green: 0.063, blue: 0.082)
    )
    static let surface = adaptive(
        light: .white,
        dark: Color(red: 0.067, green: 0.091, blue: 0.112)
    )
    static let surfaceRaised = adaptive(
        light: .white,
        dark: Color(red: 0.086, green: 0.116, blue: 0.139)
    )
    static let accent = adaptive(
        light: Color(red: 0.027, green: 0.620, blue: 0.500),
        dark: Color(red: 0.365, green: 0.898, blue: 0.780)
    )
    static let accentSecondary = adaptive(
        light: Color(red: 0.800, green: 0.420, blue: 0.050),
        dark: Color(red: 0.976, green: 0.655, blue: 0.412)
    )
    static let info = adaptive(
        light: Color(red: 0.145, green: 0.475, blue: 0.878),
        dark: Color(red: 0.451, green: 0.686, blue: 0.980)
    )
    static let warning = adaptive(
        light: Color(red: 0.760, green: 0.500, blue: 0.020),
        dark: Color(red: 0.980, green: 0.761, blue: 0.412)
    )
    static let danger = adaptive(
        light: Color(red: 0.820, green: 0.200, blue: 0.240),
        dark: Color(red: 0.980, green: 0.451, blue: 0.471)
    )
    static let success = adaptive(
        light: Color(red: 0.090, green: 0.620, blue: 0.360),
        dark: Color(red: 0.451, green: 0.898, blue: 0.620)
    )
    static let primaryText = adaptive(
        light: Color(red: 0.090, green: 0.125, blue: 0.169),
        dark: Color(red: 0.937, green: 0.961, blue: 0.976)
    )
    static let secondaryText = adaptive(
        light: Color(red: 0.365, green: 0.420, blue: 0.478),
        dark: Color(red: 0.604, green: 0.671, blue: 0.714)
    )
    static let border = adaptive(
        light: Color.black.opacity(0.10),
        dark: Color.white.opacity(0.085)
    )
    /// Subtle row stripe for dense lists.
    static let stripe = adaptive(
        light: Color.black.opacity(0.04),
        dark: Color.white.opacity(0.018)
    )
    /// Inset background for embedded list surfaces.
    static let insetBackground = adaptive(
        light: Color.black.opacity(0.05),
        dark: Color.black.opacity(0.16)
    )
}

struct StudioCanvas: View {
    var body: some View {
        ZStack {
            LinearGradient(
                colors: [StudioTheme.canvas, StudioTheme.canvasSecondary],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            RadialGradient(
                colors: [StudioTheme.accent.opacity(0.075), .clear],
                center: .topTrailing,
                startRadius: 20,
                endRadius: 620
            )
            RadialGradient(
                colors: [StudioTheme.accentSecondary.opacity(0.035), .clear],
                center: .bottomLeading,
                startRadius: 40,
                endRadius: 520
            )
        }
        .ignoresSafeArea()
    }
}

struct StudioCard<Content: View>: View {
    private let padding: CGFloat
    private let content: Content

    init(padding: CGFloat = 20, @ViewBuilder content: () -> Content) {
        self.padding = padding
        self.content = content()
    }

    var body: some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .stroke(StudioTheme.border, lineWidth: 1)
            }
            .shadow(color: .black.opacity(0.18), radius: 18, y: 8)
    }
}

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
                    .foregroundStyle(StudioTheme.accent)
                Text(title)
                    .font(.system(size: 30, weight: .semibold, design: .rounded))
                    .foregroundStyle(StudioTheme.primaryText)
                Text(subtitle)
                    .font(.system(size: 13))
                    .foregroundStyle(StudioTheme.secondaryText)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 20)
            trailing()
        }
    }
}

struct StudioTag: View {
    let title: String
    var tint: Color = StudioTheme.accent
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

/// Hoverable "?" badge that carries a per-row explanation formerly placed in
/// long section footers.
struct StudioInfoBadge: View {
    let text: String

    var body: some View {
        Image(systemName: "questionmark.circle")
            .font(.system(size: 11))
            .foregroundStyle(StudioTheme.secondaryText)
            .help(text)
    }
}

struct StudioMetric: View {
    let title: String
    let value: String
    var detail: String? = nil
    var systemImage: String

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack {
                Image(systemName: systemImage)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(StudioTheme.accent)
                Spacer()
            }
            Text(value)
                .font(.system(size: 21, weight: .semibold, design: .rounded))
                .foregroundStyle(StudioTheme.primaryText)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(StudioTheme.secondaryText)
                if let detail {
                    Text(detail)
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.secondaryText.opacity(0.75))
                        .lineLimit(2)
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioTheme.surface.opacity(0.72), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(StudioTheme.border, lineWidth: 1)
        }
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
                .foregroundStyle(StudioTheme.accent.opacity(0.85))
                .frame(width: 68, height: 68)
                .background(StudioTheme.accent.opacity(0.08), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            Text(title)
                .font(.system(size: 17, weight: .semibold, design: .rounded))
                .foregroundStyle(StudioTheme.primaryText)
            Text(message)
                .font(.system(size: 12))
                .foregroundStyle(StudioTheme.secondaryText)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 390)
            action()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(40)
    }
}

extension EngineSupervisor.RunState {
    var tint: Color {
        switch self {
        case .running: StudioTheme.success
        case .starting, .stopping: StudioTheme.warning
        case .failed: StudioTheme.danger
        case .stopped: StudioTheme.secondaryText
        }
    }
}

extension ModelCompleteness {
    var tint: Color {
        switch self {
        case .ready: StudioTheme.success
        case .missingWeights, .emptyWeights, .missingShards, .incompleteDownload: StudioTheme.warning
        case .invalidConfig, .invalidIndex: StudioTheme.danger
        }
    }
}
