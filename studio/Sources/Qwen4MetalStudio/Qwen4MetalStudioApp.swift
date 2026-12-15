import AppKit
import Combine
import SwiftUI

@main
struct Qwen4MetalStudioApp: App {
    @StateObject private var appState = AppState()

    var body: some Scene {
        WindowGroup("Qwen4 Metal Studio") {
            RootView()
                .environmentObject(appState)
                .frame(minWidth: 1_020, minHeight: 680)
        }
        .defaultSize(width: 1_180, height: 780)
        .windowResizability(.contentMinSize)
        .windowToolbarStyle(.unifiedCompact)
        .commands {
            CommandGroup(after: .newItem) {
                Button("New Chat") {
                    appState.clearChat()
                }
                .keyboardShortcut("n", modifiers: [.command])
                .disabled(appState.isStreaming)
            }
            CommandGroup(after: .appSettings) {
                Button("Engine Settings") {
                    NotificationCenter.default.post(name: .studioOpenSettings, object: nil)
                }
                .keyboardShortcut(",", modifiers: [.command])
            }
        }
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
}

struct RootView: View {
    @EnvironmentObject private var appState: AppState
    @State private var selection: StudioSection? = .engine

    var body: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 230, ideal: 252, max: 290)
        } detail: {
            ZStack {
                StudioCanvas()
                detail
                    .padding(28)
            }
            .navigationTitle(selection?.title ?? "Qwen4 Metal Studio")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button {
                        Task { await appState.refresh() }
                    } label: {
                        Label("Refresh", systemImage: "arrow.clockwise")
                    }
                    .disabled(appState.isRefreshing)
                }
            }
        }
        .preferredColorScheme(.dark)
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
            .padding(.bottom, 24)

            List(selection: $selection) {
                Section("Workspace") {
                    ForEach(StudioSection.allCases) { section in
                        Label {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(section.title)
                                Text(section.subtitle)
                                    .font(.caption2)
                                    .foregroundStyle(StudioTheme.secondaryText)
                            }
                        } icon: {
                            Image(systemName: section.systemImage)
                                .foregroundStyle(selection == section ? StudioTheme.accent : StudioTheme.secondaryText)
                        }
                        .tag(section)
                        .listRowBackground(selection == section ? StudioTheme.accent.opacity(0.10) : Color.clear)
                    }
                }
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)

            VStack(alignment: .leading, spacing: 12) {
                HStack(spacing: 9) {
                    Circle()
                        .fill(appState.engineState.tint)
                        .frame(width: 8, height: 8)
                        .shadow(color: appState.engineState.tint.opacity(0.65), radius: 6)
                    Text(appState.engineState.title)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                    Spacer()
                    if let pid = appState.enginePID {
                        Text("PID \(pid)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(StudioTheme.secondaryText)
                    }
                }
                Text("127.0.0.1:\(appState.configuration.port)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(StudioTheme.secondaryText)

                Button {
                    Task { await appState.toggleEngine() }
                } label: {
                    Label(
                        appState.engineState.isActive ? "Stop Engine" : "Start Engine",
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
        .background(StudioTheme.canvas.opacity(0.92))
    }

    @ViewBuilder
    private var detail: some View {
        switch selection ?? .engine {
        case .engine:
            DashboardView(onOpenModels: { selection = .models }, onOpenLogs: { selection = .logs })
        case .models:
            ModelsView()
        case .chat:
            ChatView()
        case .logs:
            LogsView()
        case .settings:
            SettingsView()
        }
    }
}
