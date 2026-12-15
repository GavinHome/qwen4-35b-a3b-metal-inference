import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct LogsView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    @State private var query = ""
    @State private var level: LogLevelFilter = .all
    @State private var followsTail = true
    @State private var exportError: String?

    private var filtered: [LogEntry] {
        appState.logStore.filteredEntries(query: query, level: level)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            StudioPageHeader(
                eyebrow: L("Runtime output"),
                title: L("Logs"),
                subtitle: L("Incrementally captured stdout and stderr, bounded to the most recent 10,000 lines."),
                trailing: {
                    AnyView(
                        HStack(spacing: 10) {
                            Button(L("Clear")) {
                                appState.logStore.clear()
                            }
                            .buttonStyle(.bordered)
                            .disabled(appState.logStore.entries.isEmpty)
                            Button(L("Export…")) {
                                export()
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(StudioTheme.accent)
                            .disabled(filtered.isEmpty)
                        }
                    )
                }
            )

            HStack(spacing: 10) {
                HStack(spacing: 7) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(StudioTheme.secondaryText)
                    TextField(L("Filter messages"), text: $query)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .background(StudioTheme.surface.opacity(0.78), in: RoundedRectangle(cornerRadius: 10))
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(StudioTheme.border, lineWidth: 1)
                }

                Picker(L("Level"), selection: $level) {
                    ForEach(LogLevelFilter.allCases) { filter in
                        Text(L(filter.title)).tag(filter)
                    }
                }
                .pickerStyle(.menu)
                .frame(width: 130)

                Toggle(L("Follow"), isOn: $followsTail)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .frame(width: 92)

                Spacer()

                Text(verbatim: "\(filtered.count) / \(appState.logStore.entries.count)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(StudioTheme.secondaryText)
            }

            if let error = exportError {
                Text(error)
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.danger)
            }

            logList
        }
    }

    private var logList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 1) {
                    if filtered.isEmpty {
                        StudioEmptyState(
                            systemImage: "terminal",
                            title: L("No matching log lines"),
                            message: appState.logStore.entries.isEmpty
                                ? L("Engine and Studio events will appear here.")
                                : L("Try a different search term or log level.")
                        )
                    }

                    ForEach(Array(filtered.enumerated()), id: \.element.id) { index, entry in
                        HStack(alignment: .top, spacing: 10) {
                            Text(entry.timeText)
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(StudioTheme.secondaryText.opacity(0.72))
                                .frame(width: 92, alignment: .leading)

                            Text(entry.level.title.uppercased())
                                .font(.system(size: 8, weight: .bold, design: .rounded))
                                .foregroundStyle(color(for: entry.level))
                                .frame(width: 54, alignment: .leading)

                            Text(entry.source)
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(StudioTheme.secondaryText.opacity(0.72))
                                .frame(width: 48, alignment: .leading)

                            Text(entry.message)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(StudioTheme.primaryText.opacity(0.9))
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
            .background(StudioTheme.insetBackground, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .stroke(StudioTheme.border, lineWidth: 1)
            }
            .onChange(of: filtered.last?.id) { _, id in
                guard followsTail, let id else { return }
                proxy.scrollTo(id, anchor: .bottom)
            }
            .onChange(of: followsTail) { _, follows in
                if follows, let id = filtered.last?.id {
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
            let text = appState.logStore.exportText(query: query, level: level)
            try text.write(to: url, atomically: true, encoding: .utf8)
            appState.logStore.append(line: "Exported logs to \(EngineLocator.abbreviatingHome(url.path)).", source: "studio", level: .success)
        } catch {
            exportError = error.localizedDescription
        }
    }

    private func color(for level: LogEntry.Level) -> Color {
        switch level {
        case .debug: StudioTheme.secondaryText
        case .info: StudioTheme.info
        case .success: StudioTheme.success
        case .warning: StudioTheme.warning
        case .error: StudioTheme.danger
        }
    }

    private static func fileTimestamp() -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd-HHmmss"
        return formatter.string(from: Date())
    }
}
