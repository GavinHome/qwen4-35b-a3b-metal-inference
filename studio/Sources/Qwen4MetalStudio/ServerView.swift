import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// The single-page studio surface (v6/v7 design): fixed TopBar, scrollable
/// content with statistics, models, engine options and a collapsible Logs
/// section, and a fixed bottom control bar. Replaces the former sidebar
/// navigation and the Engine / Models / Settings / Logs pages.
struct ServerView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    @Environment(\.openWindow) private var openWindow

    @State private var showingDownloadSheet = false
    @State private var showAdvancedOptions = false
    @State private var environment = EnvironmentReport.healthy

    private var library: ModelLibrary { appState.modelLibrary }
    private var downloadManager: ModelDownloadManager { appState.modelDownloadManager }

    var body: some View {
        VStack(spacing: 0) {
            TopBar(
                onOpenChat: { openWindow(id: "chat") },
                onOpenDownloadSheet: { showingDownloadSheet = true }
            )

            Rectangle()
                .fill(StudioTheme.border)
                .frame(height: 1)

            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    ForEach(environment.issues, id: \.self) { issue in
                        notice(
                            issue.message,
                            tint: issue.isBlocking ? StudioTheme.red : StudioTheme.orange,
                            systemImage: issue.isBlocking
                                ? "exclamationmark.octagon.fill"
                                : "exclamationmark.triangle.fill"
                        )
                    }
                    if let message = failureMessage {
                        notice(message, tint: StudioTheme.red, systemImage: "exclamationmark.octagon.fill")
                    }
                    if appState.restartRequired {
                        notice(
                            L("The launch profile changed while the engine was running. Restart to apply the new settings."),
                            tint: StudioTheme.orange,
                            systemImage: "exclamationmark.triangle.fill"
                        )
                    }

                    if appState.engineState == .running {
                        StatisticsBar()
                    }

                    if appState.engineState == .starting {
                        LaunchProgressCard()
                    }

                    // While the engine is launching nothing on the page can be
                    // changed; only Stop in the control bar stays available.
                    Group {
                        ModelsSection(
                            onOpenDownloadSheet: { showingDownloadSheet = true }
                        )

                        EngineOptionsSection(showAdvanced: $showAdvancedOptions)
                    }
                    .disabled(appState.engineState == .starting)
                    .opacity(appState.engineState == .starting ? 0.55 : 1)

                    LogsSection()
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 16)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(StudioTheme.background)

            Rectangle()
                .fill(StudioTheme.border)
                .frame(height: 1)

            BottomControlBar()
        }
        .background(StudioTheme.background)
        .sheet(isPresented: $showingDownloadSheet) {
            ModelDownloadSheet(manager: appState.modelDownloadManager)
                .environmentObject(appState)
                .environmentObject(appSettings)
        }
        .onAppear { environment = EnvironmentReport.evaluate() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            appState.shutdown()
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
                .foregroundStyle(StudioTheme.text.opacity(0.9))
                .fixedSize(horizontal: false, vertical: true)
            Spacer()
        }
        .padding(12)
        .background(tint.opacity(0.09), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(tint.opacity(0.22), lineWidth: 1)
        }
    }
}

// MARK: - TopBar

private struct TopBar: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings

    let onOpenChat: () -> Void
    let onOpenDownloadSheet: () -> Void

    private var downloadManager: ModelDownloadManager { appState.modelDownloadManager }

    var body: some View {
        HStack(spacing: 10) {
            HStack(spacing: 9) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [StudioTheme.blue, StudioTheme.purple],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                    Text("Q4")
                        .font(.system(size: 12, weight: .black, design: .rounded))
                        .foregroundStyle(.white)
                }
                .frame(width: 30, height: 30)

                VStack(alignment: .leading, spacing: 1) {
                    Text("Qwen4 Metal Studio")
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .foregroundStyle(StudioTheme.text)
                    Text(verbatim: "LOCAL INFERENCE")
                        .font(.system(size: 8, weight: .bold, design: .rounded))
                        .tracking(1.8)
                        .foregroundStyle(StudioTheme.blue)
                }
            }

            Spacer(minLength: 12)

            statusPill

            // Engine start/stop lives in the bottom control bar; the top bar
            // keeps only status and the Chat shortcut.
            Button {
                onOpenChat()
            } label: {
                Label(L("Chat"), systemImage: "bubble.left.and.bubble.right")
            }
            .disabled(appState.engineState == .starting || appState.engineState == .stopping)
            // Custom style with pinned colors: the system prominent style
            // derives its fill from the accent color, which AppKit fades
            // when the window is not key, leaving the label blank.
            .buttonStyle(StudioSolidButtonStyle(tint: StudioTheme.blue))
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    private var statusPill: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(pillTint)
                .frame(width: 7, height: 7)
            Text(pillTitle)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(StudioTheme.text)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(pillTint.opacity(0.10), in: Capsule())
        .overlay {
            Capsule().stroke(pillTint.opacity(0.22), lineWidth: 1)
        }
    }

    private var pillTint: Color {
        if downloadManager.isActive { return StudioTheme.orange }
        return appState.engineState.tint
    }

    private var pillTitle: String {
        if downloadManager.isActive { return L("Downloading") }
        switch appState.engineState {
        case .running:
            if let pid = appState.enginePID {
                return String(format: L("Running · PID %lld"), Int(pid))
            }
            return L("Running")
        case .starting: return L("Starting")
        case .stopping: return L("Stopping")
        case .failed: return L("Needs attention")
        case .stopped: return L("Stopped")
        }
    }
}

// MARK: - Coding agent install guide

/// How to install a coding agent Studio could not find.
private struct CodingAgentGuideView: View {
    @EnvironmentObject private var appSettings: AppSettings
    @Environment(\.dismiss) private var dismiss

    let kind: CodingAgentKind

    @State private var didCopy = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "terminal")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(StudioTheme.blue)
                    .frame(width: 26)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: kind.title)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(StudioTheme.text)
                    Text(String(format: L("%@ is not installed. Install it, then relaunch Studio."), kind.title))
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.textSecondary)
                }
            }

            if kind.installCommands.isEmpty {
                Text(L("No install command is listed here; see the project's website."))
                    .font(.system(size: 12))
                    .foregroundStyle(StudioTheme.textSecondary)
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(kind.installCommands, id: \.self) { command in
                        HStack(spacing: 8) {
                            Text(verbatim: command)
                                .font(.system(size: 12, design: .monospaced))
                                .textSelection(.enabled)
                                .foregroundStyle(StudioTheme.text)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(StudioTheme.blue.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
                            Button(didCopy ? L("Copied") : L("Copy")) {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(command, forType: .string)
                                didCopy = true
                            }
                            .buttonStyle(.borderless)
                            .controlSize(.small)
                        }
                    }
                }
            }

            if !kind.canLaunch, CodingAgentLocator.isInstalled(kind) {
                Text(String(format: L("Studio cannot launch %@ yet."), kind.title))
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            HStack {
                Button(L("Open Website")) {
                    NSWorkspace.shared.open(kind.website)
                }
                Spacer()
                Button(L("OK")) {
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 460)
        .background(StudioTheme.background)
    }
}

// MARK: - Launch progress

/// Shown at the top of the page while the engine starts, in the style of a
/// setup progress card: title, "n of m", a bar and a short hint. The engine
/// never reports a percentage, so the bar advances one step at a time.
private struct LaunchProgressCard: View {
    @EnvironmentObject private var appState: AppState

    private var total: Int { max(appState.launchStepCount, 1) }

    /// The step being worked on has not completed yet, so the bar never
    /// reads "full" before the engine is actually ready.
    private var completed: Int { min(appState.launchCompletedSteps, total - 1) }

    var body: some View {
        let steps = EngineLaunchProgress.applicableSteps(for: appState.configuration)

        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(String(format: L("Starting %@"), appState.configuration.displayModelName))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(StudioTheme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Text(verbatim: "\(completed) of \(total)")
                    .font(.system(size: 12)).monospacedDigit()
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(StudioTheme.blue.opacity(0.18))
                    Capsule()
                        .fill(
                            LinearGradient(
                                colors: [StudioTheme.blue, StudioTheme.purple],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: proxy.size.width * Double(completed) / Double(total))
                        .animation(.easeOut(duration: 0.3), value: completed)
                }
            }
            .frame(height: 6)

            HStack(spacing: 6) {
                Image(systemName: "gearshape.2")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(StudioTheme.blue)
                Text(currentStepTitle(steps))
                    .font(.system(size: 12))
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            Text(L("The first start of a model prepares the GPU and can take a while. Other controls are unavailable until the engine is ready."))
                .font(.system(size: 11))
                .foregroundStyle(StudioTheme.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioTheme.card, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(StudioTheme.border, lineWidth: 1)
        }
    }

    private func currentStepTitle(_ steps: [EngineLaunchStep]) -> String {
        guard completed < steps.count else { return L("Engine is getting ready.") }
        return L(steps[completed].titleKey)
    }
}

// MARK: - Statistics bar

private struct StatisticsBar: View {
    @EnvironmentObject private var appState: AppState

    var body: some View {
        LazyVGrid(columns: [
            GridItem(.flexible(), spacing: 10),
            GridItem(.flexible(), spacing: 10),
            GridItem(.flexible(), spacing: 10),
            GridItem(.flexible(), spacing: 10),
            GridItem(.flexible(), spacing: 10),
        ], spacing: 10) {
            statisticCell(L("Decode"), value: rate(stats?.tokensPerSecond))
            statisticCell(L("Prefill"), value: rate(stats?.prefillTokensPerSecond))
            statisticCell("TTFT", value: stats?.ttftMs?.avgMs.map { StudioFormat.duration(milliseconds: $0) } ?? "—")
            statisticCell(L("Accept"), value: stats?.speculationAcceptance.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
            statisticCell("RSS", value: rssText)
        }
    }

    /// Live stats while the engine reports them, otherwise the snapshot
    /// captured during the previous run.
    private var stats: EngineStatsResponse? {
        appState.stats ?? appState.lastRunStore.snapshot?.stats
    }

    /// Resident memory reported by the engine process, falling back to the
    /// snapshot captured during the previous run. Formatted in GB.
    private var rssText: String {
        let bytes = appState.status?.process?.residentSizeBytes
            ?? appState.lastRunStore.snapshot?.status?.process?.residentSizeBytes
        guard let bytes else { return "—" }
        return String(format: "%.1f GB", Double(bytes) / 1_000_000_000)
    }

    private func statisticCell(_ title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(StudioTheme.textSecondary)
            Text(value)
                .font(.system(size: 17, weight: .bold, design: .rounded))
                .monospacedDigit()
                .foregroundStyle(StudioTheme.text)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioTheme.card, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(StudioTheme.border, lineWidth: 1)
        }
    }

    private func rate(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f tok/s", value)
    }
}

// MARK: - Models section

/// DFlash 2 is a draft/auxiliary model, never a standalone inference model:
/// it stays in the library scan but is excluded from the main-model selection
/// list and surfaced as a badge/hint instead. Resolves the draft that pairs
/// with the current launch configuration (explicit path first, then the first
/// ready draft in the library while DFlash is in Auto mode).
@MainActor
private func studioDetectedDraft(
    library: ModelLibrary,
    configuration: EngineConfiguration
) -> LocalModel? {
    guard configuration.dflashMode != .off else { return nil }
    if !configuration.dflashPath.isEmpty {
        let draftPath = EngineLocator.expandedURL(configuration.dflashPath).standardizedFileURL
        if let explicit = library.models.first(where: { $0.kind == .dflash2 && $0.id == draftPath }) {
            return explicit
        }
    }
    if configuration.dflashMode == .auto {
        return library.models.first { $0.kind == .dflash2 && $0.completeness.isReady }
    }
    return nil
}

/// "Draft: DFlash2 · 790 MB" caption for the paired main-model card and the
/// engine option hint.
@MainActor
private func studioDraftCaption(_ draft: LocalModel) -> String {
    "\(L("Draft")): \(draft.name) · \(draft.formattedSize)"
}

private struct ModelsSection: View {
    @EnvironmentObject private var appState: AppState

    let onOpenDownloadSheet: () -> Void

    @State private var deleteError: String?

    private var library: ModelLibrary { appState.modelLibrary }
    private var downloadManager: ModelDownloadManager { appState.modelDownloadManager }
    private var launchStepCount: Int { appState.launchStepCount }

    /// Main-model rows. DFlash 2 drafts are excluded here and shown as a
    /// badge on the main model they pair with instead.
    private var visibleModels: [LocalModel] {
        library.models.filter { $0.kind != .dflash2 }
    }

    /// The DFlash 2 draft detected for the current launch configuration.
    private var detectedDraft: LocalModel? {
        studioDetectedDraft(library: library, configuration: appState.configuration)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header

            if library.isScanning && library.models.isEmpty {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(L("Scanning local models"))
                        .font(.system(size: 12))
                        .foregroundStyle(StudioTheme.textSecondary)
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
            } else if visibleModels.isEmpty {
                emptyHint
                availableToDownload
                downloadToolHint
            } else {
                VStack(spacing: 8) {
                    ForEach(visibleModels) { model in
                        modelRow(model)
                    }
                }
            }

            if downloadManager.isActive {
                downloadingRow
            }

            if let error = deleteError ?? library.scanError {
                Text(error)
                    .font(.system(size: 12))
                    .foregroundStyle(StudioTheme.red)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(StudioTheme.red.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
            }

            HStack(spacing: 16) {
                Button(L("Download Another Model…")) {
                    onOpenDownloadSheet()
                }
                .buttonStyle(.link)

                Button(L("Open in Finder…")) {
                    NSWorkspace.shared.open(library.modelsDirectory)
                }
                .buttonStyle(.link)

                Spacer()

                Button {
                    Task { await library.scan() }
                } label: {
                    Label(L("Rescan"), systemImage: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .disabled(library.isScanning)
            }
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(L("Models on This Mac"))
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .foregroundStyle(StudioTheme.text)
            Spacer()
            Text(subtitle)
                .font(.system(size: 11))
                .foregroundStyle(StudioTheme.textSecondary)
        }
    }

    private var subtitle: String {
        let count = visibleModels.count
        let total = ByteCountFormatter.string(
            fromByteCount: Int64(clamping: visibleModels.reduce(UInt64(0)) { $0 + $1.weightBytes }),
            countStyle: .file
        )
        // "0 available · Zero KB" reads like an error; show the count alone.
        guard count > 0 else { return String(format: L("%lld available"), 0) }
        return String(format: L("%lld available"), count) + " · " + total
    }

    private var emptyHint: some View {
        VStack(spacing: 6) {
            Text(L("No models on this Mac"))
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(StudioTheme.text)
            Text(String(
                format: L("Download a Qwen4 checkpoint into %@, or pick one of the suggestions below."),
                EngineLocator.abbreviatingHome(library.modelsDirectory.path)
            ))
                .font(.system(size: 11))
                .foregroundStyle(StudioTheme.textSecondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(18)
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(StudioTheme.border, style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
        }
    }

    private var availableToDownload: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L("Available to Download"))
                .font(.system(size: 11, weight: .semibold, design: .rounded))
                .tracking(0.6)
                .foregroundStyle(StudioTheme.textSecondary)

            VStack(spacing: 8) {
                ForEach(Self.suggestedDownloads.filter { item in
                    !library.models.contains { $0.name == item.folderName }
                }) { item in
                    suggestedRow(item)
                }
            }
        }
    }

    /// Shown only when neither download tool is installed. Users are
    /// expected to install `hf` or `modelscope` themselves.
    @ViewBuilder
    private var downloadToolHint: some View {
        if downloadToolStatus == .bothMissing {
            VStack(alignment: .leading, spacing: 6) {
                Text(L("Model downloads need the Hugging Face or ModelScope command-line tool. Install one of them, then relaunch Studio:"))
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.orange)
                    .fixedSize(horizontal: false, vertical: true)
                ForEach(DownloadToolStatus.bothMissing.installCommands, id: \.self) { command in
                    Text(verbatim: command)
                        .font(.system(size: 11, design: .monospaced))
                        .textSelection(.enabled)
                        .foregroundStyle(StudioTheme.textSecondary)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioTheme.orange.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        }
    }

    private var downloadToolStatus: DownloadToolStatus {
        DownloadToolStatus.evaluate()
    }

    private func suggestedRow(_ item: SuggestedDownload) -> some View {
        HStack(spacing: 10) {
            Image(systemName: item.kind == .draft ? "bolt.fill" : "cube.fill")
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(item.kind == .draft ? StudioTheme.orange : StudioTheme.blue)
                .frame(width: 22)

            VStack(alignment: .leading, spacing: 2) {
                Text(item.title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(StudioTheme.text)
                Text(item.subtitle)
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            Spacer(minLength: 8)

            Button(L("Download")) {
                startSuggestedDownload(item)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .tint(StudioTheme.blue)
            .disabled(downloadManager.isActive)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(StudioTheme.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(StudioTheme.border, lineWidth: 1)
        }
    }

    private func startSuggestedDownload(_ item: SuggestedDownload) {
        do {
            try downloadManager.start(ModelDownloadRequest(
                source: .huggingFace,
                repositoryID: item.repositoryID,
                folderName: item.folderName,
                kind: item.kind,
                hfToken: ""
            ))
        } catch {
            deleteError = error.localizedDescription
            appState.logStore.append(
                line: "Model download was not started: \(error.localizedDescription)",
                source: "model-download",
                level: .error
            )
        }
    }

    private func modelRow(_ model: LocalModel) -> some View {
        let isSelected = selectedModelID == model.id
        return Button {
            select(model)
        } label: {
            HStack(spacing: 10) {
                Image(systemName: model.kind.symbolName)
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(model.kind == .dflash2 ? StudioTheme.orange : StudioTheme.blue)
                    .frame(width: 22)

                VStack(alignment: .leading, spacing: 2) {
                    Text(model.name)
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(StudioTheme.text)
                        .lineLimit(1)
                    HStack(spacing: 5) {
                        Text(verbatim: rowSubtitle(model))
                            .font(.system(size: 11))
                            .foregroundStyle(StudioTheme.textSecondary)
                        if !model.completeness.isReady {
                            Text(model.completeness.localizedTitle)
                                .font(.system(size: 9, weight: .semibold, design: .rounded))
                                .foregroundStyle(model.completeness.tint)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 2)
                                .background(model.completeness.tint.opacity(0.12), in: Capsule())
                        }
                    }
                    if isSelected, let draft = detectedDraft {
                        Text(verbatim: studioDraftCaption(draft))
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(StudioTheme.orange)
                            .lineLimit(1)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(StudioTheme.orange.opacity(0.10), in: Capsule())
                            .overlay {
                                Capsule().stroke(StudioTheme.orange.opacity(0.25), lineWidth: 1)
                            }
                    }
                }

                Spacer(minLength: 8)

                if isSelected, appState.engineState == .starting {
                    Text(launchingText)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(StudioTheme.blue)
                } else if isSelected {
                    Image(systemName: "checkmark")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(StudioTheme.green)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(
                isSelected ? StudioTheme.green.opacity(0.08) : StudioTheme.card,
                in: RoundedRectangle(cornerRadius: 10, style: .continuous)
            )
            .overlay {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(isSelected ? StudioTheme.green : StudioTheme.border, lineWidth: 1)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!model.isUsableAsMainModel && !model.isUsableAsDFlashDraft)
    }

    private var selectedModelID: URL? {
        let configured = EngineLocator.expandedURL(appState.configuration.modelPath).standardizedFileURL
        guard library.models.contains(where: { $0.id == configured }) else { return nil }
        return configured
    }

    private var launchingText: String {
        if launchStepCount > 0 {
            let current = min(appState.launchCompletedSteps + 1, launchStepCount)
            return String(format: L("%lld of %lld steps"), current, launchStepCount)
        }
        return L("Starting")
    }

    private func rowSubtitle(_ model: LocalModel) -> String {
        [L(model.kind.title), model.quantization, model.formattedSize].joined(separator: " · ")
    }

    private func select(_ model: LocalModel) {
        if model.isUsableAsMainModel {
            appState.useMainModel(model)
            restartIfRunning()
        } else if model.isUsableAsDFlashDraft {
            appState.useDFlashDraft(model)
            restartIfRunning()
        }
    }

    private func restartIfRunning() {
        guard appState.engineState == .running else { return }
        Task { await appState.restartEngine() }
    }

    private var downloadingRow: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Circle()
                    .fill(StudioTheme.blue)
                    .frame(width: 7, height: 7)
                Text(downloadManager.statusMessage)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(StudioTheme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 8)
                if let progress = downloadManager.progress {
                    Text(verbatim: "\(Int((progress * 100).rounded()))%")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(StudioTheme.blue)
                }
                Button(L("Cancel")) {
                    Task { await downloadManager.cancel() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            // Same bar as the engine launch card so both read as "working".
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(StudioTheme.blue.opacity(0.18))
                    Capsule()
                        .fill(
                            LinearGradient(
                                colors: [StudioTheme.blue, StudioTheme.purple],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: proxy.size.width * (downloadManager.progress ?? 0))
                }
            }
            .frame(height: 6)
        }
        .padding(12)
        .background(StudioTheme.card, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(StudioTheme.blue.opacity(0.30), lineWidth: 1)
        }
    }
}

private struct SuggestedDownload: Identifiable {
    let repositoryID: String
    let folderName: String
    let kind: ModelDownloadKind
    let title: String
    let subtitle: String

    var id: String { repositoryID }
}

extension ModelsSection {
    /// Curated starting points shown only when the local library is empty.
    /// The sources the engine README prescribes. Repository ids must match
    /// real Hugging Face repos, otherwise Download fails for every new user.
    static let suggestedDownloads: [SuggestedDownload] = [
        SuggestedDownload(
            repositoryID: "mlx-community/Qwen4-35B-A3B-4bit",
            folderName: "Qwen4-35B-A3B-4bit",
            kind: .main,
            title: "Qwen4-35B-A3B (4-bit)",
            subtitle: "Main model · 4-bit affine g64 · ~18 GB"
        ),
        SuggestedDownload(
            repositoryID: "RadixArk/Qwen4-35B-A3B-Dflash2",
            folderName: "Qwen4-35B-A3B-Dflash2",
            kind: .draft,
            title: "Qwen4-35B-A3B DFlash 2 Draft",
            subtitle: "5-layer drafter · block=8 · ~790 MB"
        ),
    ]
}

// MARK: - Engine options

private struct EngineOptionsSection: View {
    @EnvironmentObject private var appState: AppState

    /// Every picker and text field in the control column is exactly this
    /// wide, so their right edges line up as one column.
    private static let controlWidth: CGFloat = 200

    @Binding var showAdvanced: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L("Engine Options"))
                .font(.system(size: 15, weight: .semibold, design: .rounded))
                .foregroundStyle(StudioTheme.text)

            VStack(spacing: 0) {
                // Main rows: the few settings worth reaching for. Everything
                // else lives behind Advanced, as in Splash.
                optionRow(L("Context length"), hint: L("KV grows lazily from 4096 tokens")) {
                    Picker(L("Context length"), selection: contextLengthBinding) {
                        Text(L("Auto") + " · " + shortTokenCount(1_048_576)).tag(EngineConfiguration.autoContextLength)
                        Text(shortTokenCount(32_768)).tag(32_768)
                        Text(shortTokenCount(65_536)).tag(65_536)
                        Text(shortTokenCount(131_072)).tag(131_072)
                        Text(shortTokenCount(262_144)).tag(262_144)
                        Text(shortTokenCount(1_048_576)).tag(1_048_576)
                        if !Self.contextLengthOptions.contains(appState.configuration.maxSequenceLength) {
                            Text(shortTokenCount(appState.configuration.maxSequenceLength))
                                .tag(appState.configuration.maxSequenceLength)
                        }
                    }
                    .labelsHidden()
                    .frame(width: Self.controlWidth, alignment: .trailing)
                }

                divider

                optionRow(L("DFlash 2 speculative decoding"), hint: dflashHint) {
                    Toggle("", isOn: dflashBinding)
                        .labelsHidden()
                        .toggleStyle(.switch)
                }

                divider

                optionRow(L("ANE prefill"), hint: L("CoreML input projections · f16 packs")) {
                    Picker(L("ANE prefill"), selection: binding(\.aneMode)) {
                        Text(L("Auto")).tag(ANEMode.auto)
                        Text(L("GPU only")).tag(ANEMode.off)
                        if appState.configuration.aneMode == .custom {
                            Text(L("Custom folder")).tag(ANEMode.custom)
                        }
                    }
                    .labelsHidden()
                    .frame(width: Self.controlWidth, alignment: .trailing)
                }

                divider

                optionRow(L("Keep engine warm"), hint: nil) {
                    Toggle("", isOn: binding(\.keepWarm))
                        .labelsHidden()
                        .toggleStyle(.switch)
                }

                divider

                advancedToggleRow

                if showAdvanced {
                    advancedRows
                }
            }
            .background(StudioTheme.card, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(StudioTheme.border, lineWidth: 1)
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
    }

    private var divider: some View {
        Divider()
            .overlay(StudioTheme.border)
            .padding(.leading, 14)
    }

    private var advancedToggleRow: some View {
        Button {
            withAnimation(.easeInOut(duration: 0.15)) {
                showAdvanced.toggle()
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: showAdvanced ? "chevron.down" : "chevron.right")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(StudioTheme.textSecondary)
                Text(L("Advanced"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(StudioTheme.textSecondary)
                Spacer()
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    @ViewBuilder
    private var advancedRows: some View {
        // Rarely changed knobs: KV precision, strict math, port, loop adapter,
        // suffix cache.
        optionRow(L("KV cache precision"), hint: nil) {
            Picker(L("KV cache precision"), selection: binding(\.kvBits)) {
                Text("8-bit " + L("(default)")).tag(8)
                Text("16-bit").tag(16)
                Text("4-bit").tag(4)
            }
            .labelsHidden()
            .frame(width: Self.controlWidth, alignment: .trailing)
        }

        divider
        optionRow(L("Strict math"), hint: L("MTLMathModeSafe · lossless DFlash 2 on M1–M4")) {
            Toggle("", isOn: binding(\.strictMath))
                .labelsHidden()
                .toggleStyle(.switch)
        }

        divider
        optionRow(L("Port"), hint: nil) {
            TextField(
                value: binding(\.port),
                format: .number.grouping(.never),
                prompt: Text(L("Port"))
            ) {
                EmptyView()
            }
            .textFieldStyle(.roundedBorder)
            .multilineTextAlignment(.trailing)
            .frame(width: Self.controlWidth, alignment: .trailing)
        }

        divider
        optionRow(L("Loop adapter"), hint: nil) {
            Picker(L("Loop adapter"), selection: binding(\.loopMode)) {
                // "Custom folder" is left out: this page has no folder picker
                // for a loop adapter, so the choice could only fail to launch.
                Text(L("Auto")).tag(SpeculationMode.auto)
                Text(L("Off")).tag(SpeculationMode.off)
                if appState.configuration.loopMode == .custom {
                    Text(L("Custom folder")).tag(SpeculationMode.custom)
                }
            }
            .labelsHidden()
            .frame(width: Self.controlWidth, alignment: .trailing)
        }

        divider
        optionRow(L("Models folder"), hint: L("Scanned for local models; new downloads are saved here.")) {
            modelsFolderControl
        }

        divider
        optionRow(L("Suffix cache folder"), hint: L("Leave empty to keep the prefix cache memory-only.")) {
            TextField(
                text: Binding(
                    get: { EngineLocator.abbreviatingHome(appState.configuration.cacheDir) },
                    set: { newValue in
                        let expanded = newValue.hasPrefix("~") ? EngineLocator.expandedPath(newValue) : newValue
                        appState.updateConfiguration { $0.cacheDir = expanded }
                    }
                ),
                prompt: Text(L("Optional"))
            ) {
                EmptyView()
            }
            .textFieldStyle(.roundedBorder)
            // Same point size as the other controls: a smaller font shrinks
            // the field itself and makes the row heights uneven.
            .font(.system(.body, design: .monospaced))
            .frame(width: Self.controlWidth, alignment: .trailing)
        }
    }

    /// Shows the current models folder and opens a folder picker to change it.
    private var modelsFolderControl: some View {
        HStack(spacing: 6) {
            Button {
                changeModelsFolder()
            } label: {
                Text(verbatim: EngineLocator.abbreviatingHome(appState.modelLibrary.modelsDirectory.path))
                    .font(.system(size: 11))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(width: Self.controlWidth - 92, alignment: .leading)
            }
            .help(appState.modelLibrary.modelsDirectory.path)

            Button(L("Change…")) {
                changeModelsFolder()
            }
            .controlSize(.small)
            .frame(width: 86)
        }
        .frame(width: Self.controlWidth, alignment: .trailing)
    }

    private func changeModelsFolder() {
        let panel = NSOpenPanel()
        panel.title = L("Choose a Models Folder")
        panel.prompt = L("Change…")
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = appState.modelLibrary.modelsDirectory
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task { await appState.setModelsFolder(url) }
    }

    private func optionRow(
        _ label: String,
        hint: String?,
        @ViewBuilder control: () -> some View
    ) -> some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(.system(size: 13))
                    .foregroundStyle(StudioTheme.text)
                if let hint {
                    Text(hint)
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            // The label stretches and the control hugs, so every control
            // (dropdown, toggle, field) lands flush on the trailing edge in
            // one neat column.
            .frame(maxWidth: .infinity, alignment: .leading)

            control()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private var contextLengthBinding: Binding<Int> {
        binding(\.maxSequenceLength)
    }

    private var dflashBinding: Binding<Bool> {
        Binding(
            get: { appState.configuration.dflashMode != .off },
            set: { enabled in
                appState.updateConfiguration { configuration in
                    if enabled {
                        if configuration.dflashMode == .off {
                            configuration.dflashMode = .auto
                        }
                    } else {
                        configuration.dflashMode = .off
                    }
                }
            }
        )
    }

    /// Hint under the DFlash 2 toggle: the detected draft model with its size
    /// when one is available, otherwise the static drafter description.
    private var dflashHint: String {
        if let draft = studioDetectedDraft(library: appState.modelLibrary, configuration: appState.configuration) {
            return studioDraftCaption(draft)
        }
        return L("5-layer drafter · block=8 · top-k 16")
    }

    private func binding<Value>(_ keyPath: WritableKeyPath<EngineConfiguration, Value>) -> Binding<Value> {
        Binding(
            get: { appState.configuration[keyPath: keyPath] },
            set: { newValue in
                appState.updateConfiguration { $0[keyPath: keyPath] = newValue }
            }
        )
    }

    private static let groupingFormatter: NumberFormatter = {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.usesGroupingSeparator = true
        formatter.groupingSize = 3
        return formatter
    }()

    private func grouped(_ value: Int) -> String {
        Self.groupingFormatter.string(from: NSNumber(value: value)) ?? String(value)
    }

    /// Compact token-count label for the context dropdown: 32,768 → "32K",
    /// 262,144 → "256K", 1,048,576 → "1M". Falls back to the grouped decimal
    /// form for values that are not a whole multiple of 1K/1M.
    private func shortTokenCount(_ value: Int) -> String {
        if value >= 1_048_576, value % 1_048_576 == 0 {
            return "\(value / 1_048_576)M"
        }
        if value >= 1_024, value % 1_024 == 0 {
            return "\(value / 1_024)K"
        }
        return grouped(value)
    }

    static let contextLengthOptions = [
        EngineConfiguration.autoContextLength, 32_768, 65_536, 131_072, 262_144, 1_048_576,
    ]
}

// MARK: - Logs section

private struct LogsSection: View {
    @EnvironmentObject private var appState: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                appState.isLogsExpanded.toggle()
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "text.rectangle")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(StudioTheme.textSecondary)
                    Text(L("Logs"))
                        .font(.system(size: 15, weight: .semibold, design: .rounded))
                        .foregroundStyle(StudioTheme.text)
                    if attentionCount > 0 {
                        Text(verbatim: String(attentionCount))
                            .font(.system(size: 10, weight: .bold, design: .rounded))
                            .foregroundStyle(StudioTheme.orange)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(StudioTheme.orange.opacity(0.14), in: Capsule())
                    }
                    Spacer()
                    Image(systemName: appState.isLogsExpanded ? "chevron.down" : "chevron.right")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(StudioTheme.textSecondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if appState.isLogsExpanded {
                LogPanel()
            }
        }
    }

    private var attentionCount: Int {
        appState.logStore.entries.filter { $0.level == .warning || $0.level == .error }.count
    }
}

private struct LogPanel: View {
    @EnvironmentObject private var appState: AppState
    @State private var followsTail = true
    @State private var exportError: String?

    private var entries: [LogEntry] { appState.logStore.entries }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            logList

            HStack(spacing: 14) {
                Toggle(L("Follow tail"), isOn: $followsTail)
                    .toggleStyle(.switch)
                    .controlSize(.mini)

                Button(L("Export")) {
                    export()
                }
                .buttonStyle(.link)

                Spacer()

                Text(verbatim: String(format: L("%lld lines"), entries.count))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(StudioTheme.textSecondary)
            }

            if let exportError {
                Text(exportError)
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.red)
            }
        }
    }

    private var logList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    if entries.isEmpty {
                        Text(L("Engine and Studio events will appear here."))
                            .font(.system(size: 11))
                            .foregroundStyle(StudioTheme.textSecondary)
                            .padding(14)
                    }

                    ForEach(Array(entries.enumerated()), id: \.element.id) { index, entry in
                        HStack(alignment: .top, spacing: 10) {
                            Text(entry.timeText)
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(StudioTheme.textSecondary.opacity(0.75))
                                .frame(width: 64, alignment: .leading)

                            Text(entry.level.title.uppercased())
                                .font(.system(size: 8, weight: .bold, design: .rounded))
                                .foregroundStyle(color(for: entry.level))
                                .frame(width: 50, alignment: .leading)

                            Text(entry.message)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(StudioTheme.text.opacity(0.9))
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)

                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(index % 2 == 0 ? StudioTheme.stripe : Color.clear)
                        .id(entry.id)
                    }
                }
                .padding(8)
            }
            .frame(height: 240)
            .background(StudioTheme.logBackground, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(StudioTheme.border, lineWidth: 1)
            }
            .onChange(of: entries.last?.id) { _, id in
                guard followsTail, let id else { return }
                proxy.scrollTo(id, anchor: .bottom)
            }
            .onChange(of: followsTail) { _, follows in
                if follows, let id = entries.last?.id {
                    proxy.scrollTo(id, anchor: .bottom)
                }
            }
        }
    }

    private func export() {
        let panel = NSSavePanel()
        panel.title = L("Export Studio Logs")
        panel.nameFieldStringValue = "qwen4-metal-studio-\(Self.fileTimestamp()).log"
        panel.allowedContentTypes = [.plainText]
        panel.canCreateDirectories = true

        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let text = appState.logStore.exportText()
            try text.write(to: url, atomically: true, encoding: .utf8)
            appState.logStore.append(
                line: "Exported logs to \(EngineLocator.abbreviatingHome(url.path)).",
                source: "studio",
                level: .success
            )
        } catch {
            exportError = error.localizedDescription
        }
    }

    private func color(for level: LogEntry.Level) -> Color {
        switch level {
        case .debug: StudioTheme.textSecondary
        case .info: StudioTheme.blue
        case .success: StudioTheme.green
        case .warning: StudioTheme.orange
        case .error: StudioTheme.red
        }
    }

    private static func fileTimestamp() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd-HHmmss"
        return formatter.string(from: Date())
    }
}

// MARK: - Bottom control bar

private struct BottomControlBar: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings

    @State private var didCopyBaseURL = false
    @State private var guideFor: CodingAgentKind?

    private var downloadManager: ModelDownloadManager { appState.modelDownloadManager }
    private var launchStepCount: Int { appState.launchStepCount }

    var body: some View {
        HStack(spacing: 16) {
            // Compact product logo, matching the top bar style.
            ZStack {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [StudioTheme.blue, StudioTheme.purple],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                Text("Q4")
                    .font(.system(size: 9, weight: .black, design: .rounded))
                    .foregroundStyle(.white)
            }
            .frame(width: 24, height: 24)

            VStack(alignment: .leading, spacing: 2) {
                Text(appState.configuration.displayModelName.isEmpty ? L("No model selected") : appState.configuration.displayModelName)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(StudioTheme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                TimelineView(.periodic(from: .now, by: 1)) { _ in
                    Text(stateLine)
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.textSecondary)
                        .lineLimit(1)
                }
            }

            copyBaseURLButton

            Spacer(minLength: 12)

            codingAgentsMenu

            settingsGearMenu

            if appState.engineState.isActive {
                Button {
                    Task { await appState.stopEngine() }
                } label: {
                    Label(L("Stop"), systemImage: "stop.fill")
                }
                // Pinned-color custom style (~16pt horizontal padding keeps
                // the button compact) that also stays readable when the
                // window is unfocused.
                .buttonStyle(
                    StudioSolidButtonStyle(
                        tint: StudioTheme.red,
                        font: .system(size: 13, weight: .semibold),
                        verticalPadding: 7,
                        minWidth: 80
                    )
                )
                .disabled(appState.engineState == .stopping)
            } else {
                Button {
                    Task { await appState.startEngine() }
                } label: {
                    Label(L("Start"), systemImage: "play.fill")
                }
                .buttonStyle(
                    StudioSolidButtonStyle(
                        tint: StudioTheme.blue,
                        font: .system(size: 13, weight: .semibold),
                        verticalPadding: 7,
                        minWidth: 80
                    )
                )
                .disabled(isStartDisabled)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(StudioTheme.card)
        .sheet(item: $guideFor) { kind in
            CodingAgentGuideView(kind: kind)
                .environmentObject(appSettings)
        }
    }

    /// Installed agents start on the local model; the rest get install steps.
    private var codingAgentsMenu: some View {
        let installed = CodingAgentKind.allCases.filter { CodingAgentLocator.isInstalled($0) }
        let missing = CodingAgentKind.allCases.filter { !CodingAgentLocator.isInstalled($0) }

        return Menu {
            Section(L("Launch with the local model")) {
                ForEach(installed) { kind in
                    Button(kind.title) {
                        appState.launchCodingAgent(kind)
                    }
                    .disabled(!appState.engineState.isActive)
                }
                if installed.isEmpty {
                    Text(L("Not installed"))
                } else if !appState.engineState.isActive {
                    // Greyed entries look like a detection failure without this.
                    Text(L("Start the engine first."))
                }
            }
            Section(L("Install guide")) {
                ForEach(missing) { kind in
                    Button(String(format: L("Install %@"), kind.title)) {
                        guideFor = kind
                    }
                }
                // Pi is installed but cannot be launched from here yet.
                ForEach(installed.filter { !$0.canLaunch }) { kind in
                    Button(String(format: L("Install %@"), kind.title)) {
                        guideFor = kind
                    }
                }
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "terminal")
                    .font(.system(size: 12, weight: .medium))
                Text(L("Coding Agents"))
                    .font(.system(size: 12))
                Image(systemName: "chevron.down")
                    .font(.system(size: 9, weight: .semibold))
            }
            .foregroundStyle(StudioTheme.textSecondary)
            .contentShape(Rectangle())
        }
        .menuStyle(.borderedButton)
        .fixedSize()
    }

    /// Combined settings gear (appearance + language) in the bottom control bar.
    private var settingsGearMenu: some View {
        Menu {
            Section(L("Appearance")) {
                ForEach(StudioAppearance.allCases) { appearance in
                    Button {
                        appSettings.setAppearance(appearance)
                    } label: {
                        if appSettings.appearance == appearance {
                            Label(appearance.title, systemImage: "checkmark")
                        } else {
                            Text(appearance.title)
                        }
                    }
                }
            }
            Section(L("Language")) {
                ForEach(StudioLanguage.allCases) { language in
                    Button {
                        appSettings.setLanguage(language)
                    } label: {
                        if appSettings.language == language {
                            Label(language.title, systemImage: "checkmark")
                        } else {
                            Text(language.title)
                        }
                    }
                }
            }
        } label: {
            Image(systemName: "gearshape")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(StudioTheme.textSecondary)
                .frame(width: 28, height: 28)
                .contentShape(Rectangle())
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help(L("Settings"))
    }

    /// Copies the OpenAI-compatible base URL (http://127.0.0.1:{port}/v1) and
    /// flashes checkmark feedback.
    private var copyBaseURLButton: some View {
        Button {
            copyBaseURL()
        } label: {
            Group {
                if didCopyBaseURL {
                    Label(L("Copied"), systemImage: "checkmark")
                } else {
                    Image(systemName: "doc.on.doc")
                }
            }
            .font(.system(size: 11, weight: .medium))
        }
        .buttonStyle(.borderless)
        .controlSize(.small)
        .foregroundStyle(didCopyBaseURL ? StudioTheme.green : StudioTheme.textSecondary)
        .help(L("Copy Base URL"))
    }

    private func copyBaseURL() {
        let baseURL = "http://127.0.0.1:\(appState.configuration.port)/v1"
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(baseURL, forType: .string)
        appState.logStore.append(
            line: "Copied base URL \(baseURL).",
            source: "studio",
            level: .info
        )
        didCopyBaseURL = true
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            didCopyBaseURL = false
        }
    }

    private var isStartDisabled: Bool {
        appState.engineState == .starting
            || appState.engineState == .stopping
            || appState.configuration.expandedModelPath.isEmpty
    }

    private var stateLine: String {
        if downloadManager.isActive {
            if let progress = downloadManager.progress {
                return String(format: L("Downloading… %lld%%"), Int((progress * 100).rounded()))
            }
            return L("Downloading")
        }

        switch appState.engineState {
        case .running:
            var parts = [String(format: L("Port %lld"), appState.configuration.port)]
            if let uptime = appState.status?.uptimeSeconds ?? appState.health?.uptimeSeconds {
                parts.append(String(format: L("Uptime %@"), Self.duration(uptime)))
            }
            return [L("Running"), parts.joined(separator: " · ")].joined(separator: " · ")
        case .starting: return launchingLine
        case .stopping: return L("Stopping")
        case .failed: return L("Needs attention")
        case .stopped: return L("Not running")
        }
    }

    private var launchingLine: String {
        var parts = [L("Starting")]
        if launchStepCount > 0 {
            let current = min(appState.launchCompletedSteps + 1, launchStepCount)
            parts.append(String(format: L("%lld of %lld steps"), current, launchStepCount))
        }
        if let startedAt = appState.engine.launchStartedAt {
            parts.append(Self.duration(Date().timeIntervalSince(startedAt)))
        }
        return parts.joined(separator: " · ")
    }

    private static func duration(_ seconds: Double) -> String {
        let total = Int(max(seconds, 0))
        let hours = total / 3_600
        let minutes = (total % 3_600) / 60
        let secs = total % 60
        if hours > 0 { return String(format: "%dh %02dm", hours, minutes) }
        if minutes > 0 { return String(format: "%dm %02ds", minutes, secs) }
        return String(format: "%ds", secs)
    }
}
