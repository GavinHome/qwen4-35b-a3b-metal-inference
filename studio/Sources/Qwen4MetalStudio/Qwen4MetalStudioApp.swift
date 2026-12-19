import AppKit
import Combine
import SwiftUI

@main
struct Qwen4MetalStudioApp: App {
    @StateObject private var appState = AppState()
    @StateObject private var appSettings = AppSettings()
    @MainActor private var refreshKey: String {
        appSettings.language.rawValue + "-" + String(StudioLocalization.shared.isChinese)
    }

    var body: some Scene {
        WindowGroup("Qwen4 Metal Studio") {
            ServerView()
                .environmentObject(appState)
                .environmentObject(appSettings)
                .id(refreshKey)
                .preferredColorScheme(appSettings.appearance.resolvedColorScheme)
                // Narrow enough for the left half of a macOS split screen.
                .frame(minWidth: 440, minHeight: 520)
        }
        .defaultSize(width: 1_080, height: 760)
        .windowResizability(.contentMinSize)
        .commands {
            StudioCommands()
        }

        Window(L("Chat"), id: "chat") {
            ChatWindowRoot()
                .environmentObject(appState)
                .environmentObject(appSettings)
                .id(refreshKey)
                .preferredColorScheme(appSettings.appearance.resolvedColorScheme)
                .frame(minWidth: 640, minHeight: 480)
        }
        .defaultSize(width: 780, height: 620)
        .windowResizability(.contentMinSize)
    }
}

/// Menu commands. `openWindow` is available as an environment action inside
/// `Commands`, so the chat window can be opened from the menu bar too.
struct StudioCommands: Commands {
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(after: .newItem) {
            Button(L("New Chat")) {
                NotificationCenter.default.post(name: .studioNewChat, object: nil)
                openWindow(id: "chat")
            }
            .keyboardShortcut("n", modifiers: [.command])
        }
    }
}

extension Notification.Name {
    /// Requests that the chat window clears its transcript.
    static let studioNewChat = Notification.Name("StudioNewChat")
}

/// Root of the standalone Chat window. Keeps the terminate handler alive even
/// when the main studio window is closed.
struct ChatWindowRoot: View {
    @EnvironmentObject private var appState: AppState

    var body: some View {
        ChatView()
            .padding(18)
            .background(StudioTheme.background)
            .onReceive(NotificationCenter.default.publisher(for: .studioNewChat)) { _ in
                appState.clearChat()
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                appState.shutdown()
            }
    }
}
