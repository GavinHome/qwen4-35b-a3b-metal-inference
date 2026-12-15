import SwiftUI

struct DashboardView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    let onOpenModels: () -> Void
    let onOpenLogs: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                StudioPageHeader(
                    eyebrow: L("Local inference"),
                    title: L("Engine"),
                    subtitle: L("Launch, monitor, and control the native qwen4-metal4 server."),
                    trailing: {
                        AnyView(
                            Button {
                                Task { await appState.refresh() }
                            } label: {
                                if appState.isRefreshing {
                                    ProgressView().controlSize(.small)
                                } else {
                                    Label(L("Refresh"), systemImage: "arrow.clockwise")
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
                        L("The launch profile changed while the engine was running. Restart to apply the new settings."),
                        tint: StudioTheme.warning,
                        systemImage: "exclamationmark.triangle.fill"
                    )
                }

                LazyVGrid(columns: [
                    GridItem(.flexible(), spacing: 12),
                    GridItem(.flexible(), spacing: 12),
                    GridItem(.flexible(), spacing: 12),
                    GridItem(.flexible(), spacing: 12),
                ], spacing: 12) {
                    StudioMetric(
                        title: L("API status"),
                        value: appState.health?.status.capitalized ?? lastRunHealth?.status.capitalized ?? L("Unavailable"),
                        detail: apiStatusDetail,
                        systemImage: "stethoscope"
                    )
                    StudioMetric(
                        title: L("Loaded model"),
                        value: loadedModelValue,
                        detail: loadedModelDetail,
                        systemImage: "cube"
                    )
                    StudioMetric(
                        title: L("Cached position"),
                        value: appState.health?.position.map(Self.tokenCount) ?? lastRunHealth?.position.map(Self.tokenCount) ?? "—",
                        detail: L("Tokens already in the KV context"),
                        systemImage: "memorychip"
                    )
                    StudioMetric(
                        title: L("Context capacity"),
                        value: Self.tokenCount(appState.configuration.maxSequenceLength),
                        detail: String(format: L("%lld-bit KV cache"), appState.configuration.kvBits),
                        systemImage: "rectangle.and.hand.point.up.left"
                    )
                }

                HStack(alignment: .top, spacing: 18) {
                    StudioCard {
                        VStack(alignment: .leading, spacing: 15) {
                            sectionTitle(L("Runtime statistics"), systemImage: "chart.xyaxis.line")
                            if let stats = appState.stats {
                                statisticRow(L("Decode"), value: Self.rate(stats.tokensPerSecond))
                                statisticRow(L("Prefill"), value: Self.rate(stats.prefillTokensPerSecond))
                                statisticRow("TTFT", value: stats.ttftMs?.avgMs.map { String(format: "%.0f ms", $0) } ?? "—")
                                statisticRow(L("Draft acceptance"), value: stats.speculationAcceptance.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
                                statisticRow(L("Prompt tokens"), value: stats.promptTokens.map(Self.tokenCount) ?? "—")
                                statisticRow(L("Generated tokens"), value: stats.generatedTokens.map(Self.tokenCount) ?? "—")
                                statisticRow(L("Active requests"), value: stats.activeRequests.map(String.init) ?? "—")
                            } else if let snapshot = appState.lastRunStore.snapshot, let stats = snapshot.stats {
                                statisticRow(L("Decode"), value: Self.rate(stats.tokensPerSecond))
                                statisticRow(L("Prefill"), value: Self.rate(stats.prefillTokensPerSecond))
                                statisticRow("TTFT", value: stats.ttftMs?.avgMs.map { String(format: "%.0f ms", $0) } ?? "—")
                                statisticRow(L("Draft acceptance"), value: stats.speculationAcceptance.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
                                statisticRow(L("Prompt tokens"), value: stats.promptTokens.map(Self.tokenCount) ?? "—")
                                statisticRow(L("Generated tokens"), value: stats.generatedTokens.map(Self.tokenCount) ?? "—")
                                statisticRow(L("Active requests"), value: stats.activeRequests.map(String.init) ?? "—")
                                if let timestamp = lastRunTimestampText {
                                    Text(String(format: L("Showing statistics from the last engine run at %@."), timestamp))
                                        .font(.system(size: 12))
                                        .foregroundStyle(StudioTheme.secondaryText)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            } else if appState.health == nil {
                                Text(L("Start the engine to load runtime statistics."))
                                    .font(.system(size: 12))
                                    .foregroundStyle(StudioTheme.secondaryText)
                                    .fixedSize(horizontal: false, vertical: true)
                            } else {
                                Text(L("This engine build does not expose /v1/stats."))
                                    .font(.system(size: 12))
                                    .foregroundStyle(StudioTheme.secondaryText)
                                    .fixedSize(horizontal: false, vertical: true)
                                Text(L("Health, model discovery, and chat remain fully functional."))
                                    .font(.system(size: 11))
                                    .foregroundStyle(StudioTheme.secondaryText.opacity(0.8))
                            }

                            if let status = appState.status {
                                Divider().overlay(StudioTheme.border)
                                sectionTitle(L("Memory & process"), systemImage: "memorychip")
                                statisticRow("RSS", value: status.process?.residentSizeBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("Peak RSS"), value: status.process?.residentPeakBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("Phys footprint"), value: status.process?.physFootprintBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("GPU allocated"), value: status.gpu?.currentAllocatedBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("KV cache"), value: status.model?.kvBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("Mapped weights"), value: status.model?.mappedWeightBytes.map(Self.bytes) ?? "—")
                                statisticRow(L("Uptime"), value: status.uptimeSeconds.map(Self.duration) ?? "—")
                            }
                        }
                    }

                    StudioCard {
                        VStack(alignment: .leading, spacing: 15) {
                            sectionTitle(L("Launch profile"), systemImage: "slider.horizontal.3")
                            HStack(spacing: 7) {
                                StudioTag(title: String(format: L("%lld-bit KV"), appState.configuration.kvBits), systemImage: "memorychip")
                                StudioTag(
                                    title: appState.configuration.dflashMode == .off ? L("DFlash off") : "DFlash 2",
                                    tint: StudioTheme.accentSecondary,
                                    systemImage: "bolt"
                                )
                                StudioTag(
                                    title: appState.configuration.aneMode == .off ? L("GPU only") : L("ANE auto"),
                                    tint: StudioTheme.info,
                                    systemImage: "cpu"
                                )
                            }
                            VStack(alignment: .leading, spacing: 9) {
                                profileRow(L("Engine"), value: EngineLocator.abbreviatingHome(EngineLocator.expandedPath(appState.configuration.enginePath)))
                                profileRow(L("Model"), value: EngineLocator.abbreviatingHome(appState.configuration.expandedModelPath))
                                profileRow(L("Bind address"), value: "127.0.0.1:\(appState.configuration.port)")
                                profileRow(L("Strict math"), value: appState.configuration.strictMath ? L("Enabled") : L("Disabled"))
                            }
                            HStack(spacing: 10) {
                                Button(L("Manage Models"), systemImage: "square.stack.3d.up") {
                                    onOpenModels()
                                }
                                .buttonStyle(.bordered)
                                Button(L("View Logs"), systemImage: "terminal") {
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
                        Text(L(appState.engineState.title))
                            .font(.system(size: 21, weight: .semibold, design: .rounded))
                            .foregroundStyle(StudioTheme.primaryText)
                        if appState.engineState == .starting || appState.engineState == .stopping {
                            ProgressView()
                                .controlSize(.small)
                        }
                        if !appState.engineState.isActive, appState.lastRunStore.snapshot != nil {
                            StudioTag(title: L("Last run"), systemImage: "clock.arrow.circlepath")
                        }
                    }
                    Text(appState.configuration.displayModelName)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .lineLimit(1)
                    Text(String(format: L("OpenAI-compatible API at %@"), appState.apiBaseURL.absoluteString))
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.secondaryText.opacity(0.85))
                }

                Spacer()

                HStack(spacing: 10) {
                    Button {
                        Task { await appState.restartEngine() }
                    } label: {
                        Label(L("Restart"), systemImage: "arrow.clockwise")
                    }
                    .buttonStyle(.bordered)
                    .disabled(appState.engineState == .starting || appState.engineState == .stopping)

                    Button {
                        Task { await appState.toggleEngine() }
                    } label: {
                        Label(
                            appState.engineState.isActive ? L("Stop") : L("Start Engine"),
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

    @MainActor private static let lastRunFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        return formatter
    }()

    /// Snapshot captured during the previous engine run, surfaced only while
    /// the live health payload is unavailable.
    @MainActor private var lastRunSnapshot: LastRunSnapshot? {
        appState.lastRunStore.snapshot
    }

    @MainActor private var lastRunHealth: HealthResponse? {
        appState.health == nil ? lastRunSnapshot?.health : nil
    }

    @MainActor private var lastRunTimestampText: String? {
        guard let capturedAt = lastRunSnapshot?.capturedAt else { return nil }
        return Self.lastRunFormatter.string(from: capturedAt)
    }

    @MainActor private var apiStatusDetail: String {
        if appState.health != nil {
            return "127.0.0.1:\(appState.configuration.port)"
        }
        if lastRunHealth != nil, let timestamp = lastRunTimestampText {
            return String(format: L("Last run at %@"), timestamp)
        }
        return L("Waiting for /health")
    }

    @MainActor private var loadedModelValue: String {
        if let model = appState.health?.model {
            return model
        }
        if let snapshot = lastRunSnapshot,
           let model = snapshot.health?.model ?? snapshot.status?.model?.id {
            return model
        }
        return appState.configuration.displayModelName
    }

    @MainActor private var loadedModelDetail: String {
        if appState.health != nil {
            return appState.health?.arch.map { L("Architecture") + ": \($0)" } ?? L("No health payload yet")
        }
        if let arch = lastRunHealth?.arch {
            return L("Architecture") + ": \(arch)"
        }
        if lastRunHealth != nil {
            return L("From the last engine run")
        }
        return L("No health payload yet")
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
