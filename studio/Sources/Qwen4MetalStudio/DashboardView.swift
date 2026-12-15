import SwiftUI

struct DashboardView: View {
    @EnvironmentObject private var appState: AppState
    let onOpenModels: () -> Void
    let onOpenLogs: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                StudioPageHeader(
                    eyebrow: "Local inference",
                    title: "Engine",
                    subtitle: "Launch, monitor, and control the native qwen4-metal4 server.",
                    trailing: {
                        AnyView(
                            Button {
                                Task { await appState.refresh() }
                            } label: {
                                if appState.isRefreshing {
                                    ProgressView().controlSize(.small)
                                } else {
                                    Label("Refresh", systemImage: "arrow.clockwise")
                                }
                            }
                            .buttonStyle(.bordered)
                        )
                    }
                )

                engineHero

                if let message = failureMessage {
                    notice(message, tint: StudioTheme.danger, systemImage: "exclamationmark.octagon.fill")
                }

                if appState.restartRequired {
                    notice(
                        "The launch profile changed while the engine was running. Restart to apply the new settings.",
                        tint: StudioTheme.warning,
                        systemImage: "exclamationmark.triangle.fill"
                    )
                }

                LazyVGrid(columns: [GridItem(.adaptive(minimum: 190))], spacing: 12) {
                    StudioMetric(
                        title: "API status",
                        value: appState.health?.status.capitalized ?? "Unavailable",
                        detail: appState.health == nil ? "Waiting for /health" : "127.0.0.1:\(appState.configuration.port)",
                        systemImage: "stethoscope"
                    )
                    StudioMetric(
                        title: "Loaded model",
                        value: appState.health?.model ?? appState.configuration.displayModelName,
                        detail: appState.health?.arch.map { "Architecture: \($0)" } ?? "No health payload yet",
                        systemImage: "cube"
                    )
                    StudioMetric(
                        title: "Cached position",
                        value: appState.health?.position.map(Self.tokenCount) ?? "—",
                        detail: "Tokens already in the KV context",
                        systemImage: "memorychip"
                    )
                    StudioMetric(
                        title: "Context capacity",
                        value: Self.tokenCount(appState.configuration.maxSequenceLength),
                        detail: "\(appState.configuration.kvBits)-bit KV cache",
                        systemImage: "rectangle.and.hand.point.up.left"
                    )
                }

                HStack(alignment: .top, spacing: 18) {
                    StudioCard {
                        VStack(alignment: .leading, spacing: 15) {
                            sectionTitle("Runtime statistics", systemImage: "chart.xyaxis.line")
                            if let stats = appState.stats {
                                statisticRow("Decode", value: Self.rate(stats.tokensPerSecond))
                                statisticRow("Prefill", value: Self.rate(stats.prefillTokensPerSecond))
                                statisticRow("TTFT", value: stats.ttftMs?.avgMs.map { String(format: "%.0f ms", $0) } ?? "—")
                                statisticRow("Draft acceptance", value: stats.speculationAcceptance.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
                                statisticRow("Prompt tokens", value: stats.promptTokens.map(Self.tokenCount) ?? "—")
                                statisticRow("Generated tokens", value: stats.generatedTokens.map(Self.tokenCount) ?? "—")
                                statisticRow("Active requests", value: stats.activeRequests.map(String.init) ?? "—")
                            } else if appState.health == nil {
                                Text("Start the engine to load runtime statistics.")
                                    .font(.system(size: 12))
                                    .foregroundStyle(StudioTheme.secondaryText)
                                    .fixedSize(horizontal: false, vertical: true)
                            } else {
                                Text("This engine build does not expose /v1/stats.")
                                    .font(.system(size: 12))
                                    .foregroundStyle(StudioTheme.secondaryText)
                                    .fixedSize(horizontal: false, vertical: true)
                                Text("Health, model discovery, and chat remain fully functional.")
                                    .font(.system(size: 11))
                                    .foregroundStyle(StudioTheme.secondaryText.opacity(0.8))
                            }

                            if let status = appState.status {
                                Divider().overlay(StudioTheme.border)
                                sectionTitle("Memory & process", systemImage: "memorychip")
                                statisticRow("RSS", value: status.process?.residentSizeBytes.map(Self.bytes) ?? "—")
                                statisticRow("Peak RSS", value: status.process?.residentPeakBytes.map(Self.bytes) ?? "—")
                                statisticRow("Phys footprint", value: status.process?.physFootprintBytes.map(Self.bytes) ?? "—")
                                statisticRow("GPU allocated", value: status.gpu?.currentAllocatedBytes.map(Self.bytes) ?? "—")
                                statisticRow("KV cache", value: status.model?.kvBytes.map(Self.bytes) ?? "—")
                                statisticRow("Mapped weights", value: status.model?.mappedWeightBytes.map(Self.bytes) ?? "—")
                                statisticRow("Uptime", value: status.uptimeSeconds.map(Self.duration) ?? "—")
                            }
                        }
                    }

                    StudioCard {
                        VStack(alignment: .leading, spacing: 15) {
                            sectionTitle("Launch profile", systemImage: "slider.horizontal.3")
                            HStack(spacing: 7) {
                                StudioTag(title: "\(appState.configuration.kvBits)-bit KV", systemImage: "memorychip")
                                StudioTag(
                                    title: appState.configuration.dflashMode == .off ? "DFlash off" : "DFlash 2",
                                    tint: StudioTheme.accentSecondary,
                                    systemImage: "bolt"
                                )
                                StudioTag(
                                    title: appState.configuration.aneMode == .off ? "GPU only" : "ANE auto",
                                    tint: StudioTheme.info,
                                    systemImage: "cpu"
                                )
                            }
                            VStack(alignment: .leading, spacing: 9) {
                                profileRow("Engine", value: EngineLocator.expandedPath(appState.configuration.enginePath))
                                profileRow("Model", value: appState.configuration.expandedModelPath)
                                profileRow("Bind address", value: "127.0.0.1:\(appState.configuration.port)")
                                profileRow("Strict math", value: appState.configuration.strictMath ? "Enabled" : "Disabled")
                            }
                            HStack(spacing: 10) {
                                Button("Manage Models", systemImage: "square.stack.3d.up") {
                                    onOpenModels()
                                }
                                .buttonStyle(.bordered)
                                Button("View Logs", systemImage: "terminal") {
                                    onOpenLogs()
                                }
                                .buttonStyle(.bordered)
                            }
                            .padding(.top, 2)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .topLeading)
            }
            .padding(.bottom, 12)
        }
    }

    private var engineHero: some View {
        StudioCard(padding: 24) {
            HStack(spacing: 20) {
                ZStack {
                    Circle()
                        .fill(appState.engineState.tint.opacity(0.12))
                        .frame(width: 60, height: 60)
                    Image(systemName: appState.engineState == .running ? "waveform.path" : "power")
                        .font(.system(size: 25, weight: .medium))
                        .foregroundStyle(appState.engineState.tint)
                }

                VStack(alignment: .leading, spacing: 7) {
                    HStack(spacing: 9) {
                        Text(appState.engineState.title)
                            .font(.system(size: 21, weight: .semibold, design: .rounded))
                            .foregroundStyle(StudioTheme.primaryText)
                        if appState.engineState == .starting || appState.engineState == .stopping {
                            ProgressView()
                                .controlSize(.small)
                        }
                    }
                    Text(appState.configuration.displayModelName)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .lineLimit(1)
                    Text("OpenAI-compatible API at \(appState.apiBaseURL.absoluteString)")
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.secondaryText.opacity(0.85))
                }

                Spacer()

                HStack(spacing: 10) {
                    Button {
                        Task { await appState.restartEngine() }
                    } label: {
                        Label("Restart", systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .disabled(appState.engineState == .starting || appState.engineState == .stopping)

                    Button {
                        Task { await appState.toggleEngine() }
                    } label: {
                        Label(
                            appState.engineState.isActive ? "Stop" : "Start Engine",
                            systemImage: appState.engineState.isActive ? "stop.fill" : "play.fill"
                        )
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(appState.engineState.isActive ? StudioTheme.danger : StudioTheme.accent)
                    .disabled(appState.engineState == .starting || appState.engineState == .stopping)
                }
            }
        }
    }

    private var failureMessage: String? {
        if case .failed(let message) = appState.engineState {
            return message
        }
        return nil
    }

    private func notice(_ message: String, tint: Color, systemImage: String) -> some View {
        HStack(alignment: .top, spacing: 11) {
            Image(systemName: systemImage)
                .foregroundStyle(tint)
                .padding(.top, 1)
            Text(message)
                .font(.system(size: 12))
                .foregroundStyle(StudioTheme.primaryText.opacity(0.9))
                .fixedSize(horizontal: false, vertical: true)
            Spacer()
        }
        .padding(14)
        .background(tint.opacity(0.09), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(tint.opacity(0.22), lineWidth: 1)
        }
    }

    private func sectionTitle(_ title: String, systemImage: String) -> some View {
        Label(title, systemImage: systemImage)
            .font(.system(size: 14, weight: .semibold, design: .rounded))
            .foregroundStyle(StudioTheme.primaryText)
    }

    private func statisticRow(_ title: String, value: String) -> some View {
        HStack {
            Text(title)
                .foregroundStyle(StudioTheme.secondaryText)
            Spacer()
            Text(value)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(StudioTheme.primaryText)
        }
        .font(.system(size: 12))
    }

    private func profileRow(_ title: String, value: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Text(title)
                .frame(width: 82, alignment: .leading)
                .foregroundStyle(StudioTheme.secondaryText)
            Text(value)
                .textSelection(.enabled)
                .lineLimit(2)
                .truncationMode(.middle)
                .foregroundStyle(StudioTheme.primaryText.opacity(0.88))
            Spacer(minLength: 0)
        }
        .font(.system(size: 11, design: .monospaced))
    }

    private static func tokenCount(_ value: Int) -> String {
        if value >= 1_000_000 {
            return String(format: "%.1fM", Double(value) / 1_000_000)
        }
        if value >= 1_000 {
            return String(format: "%.1fK", Double(value) / 1_000)
        }
        return String(value)
    }

    private static func rate(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f tok/s", value)
    }

    private static func bytes(_ value: Int64) -> String {
        let bytes = Double(max(value, 0))
        if bytes >= 1_073_741_824 {
            return String(format: "%.2f GB", bytes / 1_073_741_824)
        }
        if bytes >= 1_048_576 {
            return String(format: "%.1f MB", bytes / 1_048_576)
        }
        if bytes >= 1_024 {
            return String(format: "%.1f KB", bytes / 1_024)
        }
        return String(format: "%.0f B", bytes)
    }

    private static func duration(_ seconds: Double) -> String {
        let total = Int(max(seconds, 0))
        let hours = total / 3_600
        let minutes = (total % 3_600) / 60
        let secs = total % 60
        if hours > 0 { return String(format: "%dh %dm", hours, minutes) }
        if minutes > 0 { return String(format: "%dm %ds", minutes, secs) }
        return String(format: "%ds", secs)
    }
}
