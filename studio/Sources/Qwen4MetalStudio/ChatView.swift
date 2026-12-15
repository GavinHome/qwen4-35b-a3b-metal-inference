import SwiftUI

struct ChatView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    @State private var draft = ""
    @State private var selectedModel = ""

    private var availableModels: [String] {
        let remoteIDs = appState.remoteModels.map(\.id)
        return remoteIDs.isEmpty ? [appState.configuration.displayModelName] : remoteIDs
    }

    private var effectiveModel: String {
        availableModels.contains(selectedModel) ? selectedModel : (availableModels.first ?? "qwen4")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            StudioPageHeader(
                eyebrow: L("OpenAI compatible"),
                title: L("Chat"),
                subtitle: L("A native streaming workspace for the local Qwen4 server."),
                trailing: {
                    AnyView(
                        HStack(spacing: 10) {
                            Picker(L("Model"), selection: $selectedModel) {
                                ForEach(availableModels, id: \.self) { model in
                                    Text(model).tag(model)
                                }
                            }
                            .labelsHidden()
                            .frame(maxWidth: 240)

                            Button {
                                appState.clearChat()
                            } label: {
                                Label(L("New Chat"), systemImage: "square.and.pencil")
                            }
                            .buttonStyle(.bordered)
                            .disabled(appState.isStreaming)
                        }
                    )
                }
            )

            if appState.health == nil {
                HStack(spacing: 10) {
                    Image(systemName: "power.plug")
                        .foregroundStyle(StudioTheme.warning)
                    Text(L("The local API is not reachable. Start the engine or check the configured port."))
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.secondaryText)
                    Spacer()
                    if !appState.engineState.isActive {
                        Button(L("Start Engine")) {
                            Task { await appState.startEngine() }
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioTheme.accent)
                        .controlSize(.small)
                    }
                }
                .padding(12)
                .background(StudioTheme.warning.opacity(0.08), in: RoundedRectangle(cornerRadius: 11))
                .overlay {
                    RoundedRectangle(cornerRadius: 11)
                        .stroke(StudioTheme.warning.opacity(0.18), lineWidth: 1)
                }
            }

            if let error = appState.chatError {
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: "exclamationmark.bubble.fill")
                        .foregroundStyle(StudioTheme.danger)
                    Text(error)
                        .font(.system(size: 12))
                        .foregroundStyle(StudioTheme.primaryText.opacity(0.9))
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                }
                .padding(12)
                .background(StudioTheme.danger.opacity(0.08), in: RoundedRectangle(cornerRadius: 11))
            }

            transcript

            composer
        }
        .onAppear { selectedModel = effectiveModel }
        .onChange(of: appState.remoteModels.map(\.id)) { _, _ in
            if !availableModels.contains(selectedModel) {
                selectedModel = availableModels.first ?? ""
            }
        }
    }

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if appState.chatItems.isEmpty {
                        StudioEmptyState(
                            systemImage: "bubble.left.and.bubble.right",
                            title: L("Start a local conversation"),
                            message: L("Messages stream directly from qwen4-metal4. No cloud service or third-party client is involved."),
                            action: {
                                AnyView(
                                    HStack(spacing: 8) {
                                        StudioTag(title: L("SSE streaming"), systemImage: "waveform.path")
                                        StudioTag(title: L("Loopback only"), tint: StudioTheme.info, systemImage: "lock")
                                    }
                                )
                            }
                        )
                    }

                    ForEach(appState.chatItems) { item in
                        messageBubble(item)
                            .id(item.id)
                    }
                }
                .padding(4)
                .frame(maxWidth: .infinity)
            }
            .onAppear { scrollToLatest(using: proxy) }
            .onChange(of: appState.chatItems.count) { _, _ in
                scrollToLatest(using: proxy)
            }
            .onChange(of: appState.chatItems.last?.content) { _, _ in
                scrollToLatest(using: proxy)
            }
            .onChange(of: appState.chatItems.last?.reasoning) { _, _ in
                scrollToLatest(using: proxy)
            }
        }
    }

    private func messageBubble(_ item: ChatItem) -> some View {
        HStack(alignment: .top, spacing: 12) {
            if item.role == .user { Spacer(minLength: 70) }

            VStack(alignment: item.role == .user ? .trailing : .leading, spacing: 8) {
                if !item.reasoning.isEmpty {
                    DisclosureGroup {
                        Text(item.reasoning)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(StudioTheme.secondaryText)
                            .textSelection(.enabled)
                            .frame(maxWidth: 640, alignment: .leading)
                            .padding(.top, 6)
                    } label: {
                        Label(L("Reasoning"), systemImage: "brain")
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(StudioTheme.secondaryText)
                    }
                    .padding(10)
                    .frame(maxWidth: 720, alignment: .leading)
                    .background(StudioTheme.surface.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
                }

                HStack(alignment: .bottom, spacing: 8) {
                    Text(item.content.isEmpty && item.isStreaming ? L("Waiting for the first token…") : item.content)
                        .font(.system(size: 13))
                        .foregroundStyle(StudioTheme.primaryText)
                        .textSelection(.enabled)
                        .frame(maxWidth: 640, alignment: item.role == .user ? .trailing : .leading)
                        .fixedSize(horizontal: false, vertical: true)

                    if item.isStreaming {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(StudioTheme.accent)
                    }
                }
                .padding(.horizontal, 15)
                .padding(.vertical, 12)
                .background(
                    item.role == .user
                        ? StudioTheme.accent.opacity(0.16)
                        : StudioTheme.surfaceRaised.opacity(0.88),
                    in: RoundedRectangle(cornerRadius: 16, style: .continuous)
                )
                .overlay {
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .stroke(
                            item.role == .user
                                ? StudioTheme.accent.opacity(0.22)
                                : StudioTheme.border,
                            lineWidth: 1
                        )
                }
            }

            if item.role == .assistant { Spacer(minLength: 70) }
        }
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 12) {
            TextField(L("Message Qwen4…"), text: $draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 13))
                .foregroundStyle(StudioTheme.primaryText)
                .padding(.horizontal, 14)
                .padding(.vertical, 11)
                .frame(minHeight: 44, maxHeight: 110)
                .background(StudioTheme.surface.opacity(0.82), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(StudioTheme.accent.opacity(0.18), lineWidth: 1)
                }
                .disabled(appState.isStreaming)
                .onKeyPress(.return, phases: .down) { press in
                    if press.modifiers.contains(.shift) {
                        return .ignored
                    }
                    send()
                    return .handled
                }

            if appState.isStreaming {
                Button {
                    appState.cancelChat()
                } label: {
                    Image(systemName: "stop.circle.fill")
                        .font(.system(size: 29))
                        .foregroundStyle(StudioTheme.danger)
                }
                .buttonStyle(.plain)
                .help(L("Stop streaming"))
            } else {
                Button {
                    send()
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 29))
                        .foregroundStyle(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? StudioTheme.secondaryText : StudioTheme.accent)
                }
                .buttonStyle(.plain)
                .keyboardShortcut(.return, modifiers: .command)
                .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help(L("Send (Command-Return)"))
            }
        }
        .padding(12)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(StudioTheme.border, lineWidth: 1)
        }
    }

    private func send() {
        let prompt = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !appState.isStreaming else { return }
        let model = effectiveModel
        draft = ""
        Task {
            await appState.sendChat(prompt, model: model)
        }
    }

    private func scrollToLatest(using proxy: ScrollViewProxy) {
        guard let last = appState.chatItems.last else { return }
        withAnimation(.easeOut(duration: 0.12)) {
            proxy.scrollTo(last.id, anchor: .bottom)
        }
    }
}
