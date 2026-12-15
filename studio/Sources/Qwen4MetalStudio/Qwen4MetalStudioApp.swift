import AppKit
import Combine
import SwiftUI

@main
struct Qwen4MetalStudioApp: App {
    @StateObject private var appState = AppState()
    @StateObject private var appSettings = AppSettings()

    var body: some Scene {
        WindowGroup("Qwen4 Metal Studio") {
            RootView()
                .environmentObject(appState)
                .environmentObject(appSettings)
                .frame(minWidth: 1_020, minHeight: 680)
        }
        .defaultSize(width: 1_180, height: 780)
        .windowResizability(.contentMinSize)
        .windowToolbarStyle(.unifiedCompact)
        .commands {
            CommandGroup(after: .newItem) {
                Button(L("New Chat")) {
                    appState.clearChat()
                }
                .keyboardShortcut("n", modifiers: [.command])
                .disabled(appState.isStreaming)
            }
            CommandGroup(after: .appSettings) {
                Button(L("Engine Settings")) {
                    NotificationCenter.default.post(name: .studioOpenSettings, object: nil)
                }
                .keyboardShortcut(",", modifiers: [.command])
            }
        }
    }
}

@MainActor
extension AppSettings {
    /// Identity for the root view subtree; forces a full rebuild whenever the
    /// selected language changes so deeply nested Form/picker content refreshes.
    var refreshKey: String {
        language.rawValue + "-" + String(StudioLocalization.shared.isChinese)
    }
}

extension Notification.Name {
    static let studioOpenSettings = Notification.Name("StudioOpenSettings")
}

enum StudioSection: String, CaseIterable, Identifiable {
    case engine
    case models
    case chat
    case logs
    case settings

    var id: Self { self }

    var title: String {
        switch self {
        case .engine: "Engine"
        case .models: "Models"
        case .chat: "Chat"
        case .logs: "Logs"
        case .settings: "Settings"
        }
    }

    var subtitle: String {
        switch self {
        case .engine: "Control local inference"
        case .models: "Manage weights and drafts"
        case .chat: "Talk to Qwen4"
        case .logs: "Inspect runtime output"
        case .settings: "Tune the launch profile"
        }
    }

    var systemImage: String {
        switch self {
        case .engine: "gauge.with.dots.needle.67percent"
        case .models: "square.stack.3d.up"
        case .chat: "bubble.left.and.bubble.right"
        case .logs: "terminal"
        case .settings: "slider.horizontal.3"
        }
    }

    /// Command-<digit> shortcut that selects this section (Engine=1 … Settings=5).
    var shortcutKey: KeyEquivalent {
        switch self {
        case .engine: "1"
        case .models: "2"
        case .chat: "3"
        case .logs: "4"
        case .settings: "5"
        }
    }
}

struct RootView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    // Debug/testing hook: launch with STUDIO_SECTION=<engine|models|chat|logs|settings>
    // to open that page directly.
    @State private var selection: StudioSection? = StudioSection(
        rawValue: ProcessInfo.processInfo.environment["STUDIO_SECTION"] ?? ""
    ) ?? .engine

    var body: some View {
        HStack(spacing: 0) {
            sidebar
                .frame(width: 252)

            Rectangle()
                .fill(StudioTheme.border)
                .frame(width: 1)
                .ignoresSafeArea(edges: .vertical)

            ZStack {
                StudioCanvas()
                detail
                    .padding(28)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .id(appSettings.refreshKey)
        .preferredColorScheme(appSettings.appearance.resolvedColorScheme)
        .navigationTitle(selection.map { L($0.title) } ?? "Qwen4 Metal Studio")
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            appState.shutdown()
        }
        .onReceive(NotificationCenter.default.publisher(for: .studioOpenSettings)) { _ in
            selection = .settings
        }
    }

    private var sidebar: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                ZStack {
                    RoundedRectangle(cornerRadius: 13, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [StudioTheme.accent, StudioTheme.info],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                    Text("Q4")
                        .font(.system(size: 15, weight: .black, design: .rounded))
                        .foregroundStyle(StudioTheme.canvas)
                }
                .frame(width: 42, height: 42)

                VStack(alignment: .leading, spacing: 3) {
                    Text("Qwen4 Metal")
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .foregroundStyle(StudioTheme.primaryText)
                    Text("STUDIO")
                        .font(.system(size: 9, weight: .bold, design: .rounded))
                        .tracking(2)
                        .foregroundStyle(StudioTheme.accent)
                }
                Spacer()
            }
            .padding(.horizontal, 18)
            .padding(.top, 22)
            .padding(.bottom, 18)

            Text(L("Workspace"))
                .font(.system(size: 10, weight: .bold, design: .rounded))
                .tracking(1.2)
                .foregroundStyle(StudioTheme.secondaryText)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 28)
                .padding(.bottom, 8)

            VStack(spacing: 2) {
                ForEach(StudioSection.allCases) { section in
                    sidebarRow(section)
                }
            }
            .padding(.horizontal, 16)

            Spacer(minLength: 12)

            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 9) {
                    Circle()
                        .fill(appState.engineState.tint)
                        .frame(width: 8, height: 8)
                        .shadow(color: appState.engineState.tint.opacity(0.65), radius: 6)
                    Text(L(appState.engineState.title))
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                    Spacer()
                    if let pid = appState.enginePID {
                        Text(verbatim: "PID \(pid)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(StudioTheme.secondaryText)
                    }
                }
                Text(verbatim: "127.0.0.1:\(appState.configuration.port)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(StudioTheme.secondaryText)

                Button {
                    Task { await appState.toggleEngine() }
                } label: {
                    Label(
                        appState.engineState.isActive ? L("Stop Engine") : L("Start Engine"),
                        systemImage: appState.engineState.isActive ? "stop.fill" : "play.fill"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(appState.engineState.isActive ? StudioTheme.danger : StudioTheme.accent)
                .disabled(appState.engineState == .starting || appState.engineState == .stopping)
            }
            .padding(16)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 16, style: .continuous)
                    .stroke(StudioTheme.border, lineWidth: 1)
            }
            .padding(14)
        }
        .background(StudioTheme.canvas.ignoresSafeArea())
    }

    private func sidebarRow(_ section: StudioSection) -> some View {
        let isSelected = selection == section
        return Button {
            selection = section
        } label: {
            HStack(spacing: 11) {
                Image(systemName: section.systemImage)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(isSelected ? StudioTheme.accent : StudioTheme.secondaryText)
                    .frame(width: 20)

                VStack(alignment: .leading, spacing: 2) {
                    Text(L(section.title))
                        .font(.system(size: 13, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(StudioTheme.primaryText)
                    Text(L(section.subtitle))
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.secondaryText)
                }

                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(
                isSelected ? StudioTheme.accent.opacity(0.10) : Color.clear,
                in: RoundedRectangle(cornerRadius: 9, style: .continuous)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .keyboardShortcut(section.shortcutKey, modifiers: .command)
    }

    @ViewBuilder
    private var detail: some View {
        switch selection ?? .engine {
        case .engine:
            DashboardView(onOpenModels: { selection = .models }, onOpenLogs: { selection = .logs })
        case .models:
            ModelsView(onOpenEngine: { selection = .engine })
        case .chat:
            ChatView()
        case .logs:
            LogsView()
        case .settings:
            SettingsView()
        }
    }
}
