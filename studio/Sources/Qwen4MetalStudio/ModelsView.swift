import AppKit
import SwiftUI

struct ModelsView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    @State private var pendingDeletion: LocalModel?
    @State private var deleteError: String?
    @State private var showingDownloadSheet = false

    private let onOpenEngine: () -> Void

    init(onOpenEngine: @escaping () -> Void = { }) {
        self.onOpenEngine = onOpenEngine
    }

    private var library: ModelLibrary { appState.modelLibrary }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                StudioPageHeader(
                    eyebrow: L("Local library"),
                    title: L("Models"),
                    subtitle: L("Scan ~/models for Qwen4 checkpoints, DFlash 2 drafts, and MTP adapters."),
                    trailing: {
                        AnyView(
                            HStack(spacing: 10) {
                                Button {
                                    showingDownloadSheet = true
                                } label: {
                                    Label(L("Download"), systemImage: "arrow.down.circle")
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(StudioTheme.accent)

                                Button {
                                    Task { await library.scan() }
                                } label: {
                                    if library.isScanning {
                                        ProgressView().controlSize(.small)
                                    } else {
                                        Label(L("Rescan"), systemImage: "arrow.clockwise")
                                    }
                                }
                                .buttonStyle(.bordered)
                                .disabled(library.isScanning)
                            }
                        )
                    }
                )

                HStack(spacing: 10) {
                    StudioTag(title: String(format: L("%lld discovered"), library.models.count), systemImage: "square.stack.3d.up")
                    StudioTag(
                        title: String(format: L("%lld ready"), library.models.filter(\.completeness.isReady).count),
                        tint: StudioTheme.success,
                        systemImage: "checkmark.seal"
                    )
                    StudioTag(
                        title: Self.formattedSize(library.models.reduce(0) { $0 + $1.weightBytes }),
                        tint: StudioTheme.info,
                        systemImage: "internaldrive"
                    )
                    Spacer()
                    Text(EngineLocator.abbreviatingHome(library.modelsDirectory.path))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .textSelection(.enabled)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }

                if let error = deleteError ?? library.scanError {
                    Text(error)
                        .font(.system(size: 12))
                        .foregroundStyle(StudioTheme.danger)
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(StudioTheme.danger.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
                }

                if let selectedName = appState.lastSelectedModelName {
                    selectedModelBanner(selectedName)
                }

                if library.isScanning && library.models.isEmpty {
                    StudioEmptyState(
                        systemImage: "arrow.triangle.2.circlepath",
                        title: L("Scanning local models"),
                        message: L("Reading config.json files and validating safetensors shards.")
                    )
                } else if library.models.isEmpty {
                    StudioEmptyState(
                        systemImage: "square.stack.3d.up.slash",
                        title: L("No models found"),
                        message: L("Download a Qwen4 checkpoint or DFlash 2 draft into ~/models, then rescan."),
                        action: {
                            AnyView(
                                Button(L("Choose Folder in Finder"), systemImage: "folder") {
                                    NSWorkspace.shared.open(library.modelsDirectory)
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(StudioTheme.accent)
                            )
                        }
                    )
                } else {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 275))], spacing: 14) {
                        ForEach(library.models) { model in
                            modelCard(model)
                        }
                    }
                }
            }
            .padding(.bottom, 12)
        }
        .task {
            if library.models.isEmpty {
                await library.scan()
            }
        }
        .sheet(isPresented: $showingDownloadSheet) {
            ModelDownloadSheet(manager: appState.modelDownloadManager)
                .environmentObject(appState)
        }
        .confirmationDialog(
            L("Permanently delete local model files?"),
            isPresented: Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } }
            ),
            titleVisibility: .visible,
            presenting: pendingDeletion
        ) { model in
            Button(String(format: L("Delete %@"), model.name), role: .destructive) {
                pendingDeletion = nil
                Task {
                    do {
                        try await library.delete(model)
                        appState.logStore.append(
                            line: "Deleted local model \(model.name).",
                            source: "studio",
                            level: .warning
                        )
                    } catch {
                        deleteError = error.localizedDescription
                    }
                }
            }
            Button(L("Cancel"), role: .cancel) { pendingDeletion = nil }
        } message: { model in
            Text(String(
                format: L("This permanently removes %@ of local model files from %@. This cannot be undone."),
                model.formattedSize,
                EngineLocator.abbreviatingHome(model.path.path)
            ))
        }
    }

    private func selectedModelBanner(_ name: String) -> some View {
        HStack(alignment: .top, spacing: 11) {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(StudioTheme.success)
                .padding(.top, 1)
            Text(String(format: L("%@ is now the main model. Its remembered settings were applied."), name))
                .font(.system(size: 12))
                .foregroundStyle(StudioTheme.primaryText.opacity(0.9))
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 12)
            Button(L("Open Engine")) {
                onOpenEngine()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .tint(StudioTheme.accent)
            Button {
                appState.clearLastSelectedModel()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(StudioTheme.secondaryText)
            }
            .buttonStyle(.plain)
        }
        .padding(14)
        .background(StudioTheme.success.opacity(0.09), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(StudioTheme.success.opacity(0.22), lineWidth: 1)
        }
    }

    private func modelCard(_ model: LocalModel) -> some View {
        StudioCard(padding: 18) {
            VStack(alignment: .leading, spacing: 15) {
                HStack(alignment: .top, spacing: 12) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(model.kind == .dflash2 ? StudioTheme.accentSecondary.opacity(0.12) : StudioTheme.accent.opacity(0.12))
                        Image(systemName: model.kind.symbolName)
                            .font(.system(size: 20, weight: .medium))
                            .foregroundStyle(model.kind == .dflash2 ? StudioTheme.accentSecondary : StudioTheme.accent)
                    }
                    .frame(width: 44, height: 44)

                    VStack(alignment: .leading, spacing: 5) {
                        Text(model.name)
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                            .foregroundStyle(StudioTheme.primaryText)
                            .lineLimit(2)
                        HStack(spacing: 6) {
                            StudioTag(title: L(model.kind.title), tint: model.kind == .dflash2 ? StudioTheme.accentSecondary : StudioTheme.accent)
                            StudioTag(
                                title: model.completeness.localizedTitle,
                                tint: model.completeness.tint,
                                systemImage: model.completeness.isReady ? "checkmark" : "exclamationmark"
                            )
                        }
                    }
                    Spacer(minLength: 0)
                    Menu {
                        Button(L("Reveal in Finder"), systemImage: "folder") {
                            NSWorkspace.shared.activateFileViewerSelecting([model.path])
                        }
                        Button(L("Copy Path")) {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(model.path.path, forType: .string)
                        }
                        Divider()
                        Button(L("Delete Model Files…"), systemImage: "trash", role: .destructive) {
                            pendingDeletion = library.makeDeletionRequest(for: model).model
                        }
                    } label: {
                        Image(systemName: "ellipsis.circle")
                            .font(.system(size: 17))
                            .foregroundStyle(StudioTheme.secondaryText)
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }

                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(model.formattedSize)
                            .font(.system(size: 19, weight: .semibold, design: .rounded))
                            .foregroundStyle(StudioTheme.primaryText)
                        Text(model.quantization)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(StudioTheme.secondaryText)
                        Spacer()
                    }
                    Text(model.weightFileNames.count == 1
                        ? String(format: L("%lld safetensors shard"), model.weightFileNames.count)
                        : String(format: L("%lld safetensors shards"), model.weightFileNames.count))
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.secondaryText)
                    Text(model.completeness.localizedDetail)
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(EngineLocator.abbreviatingHome(model.path.path))
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(StudioTheme.secondaryText.opacity(0.72))
                        .lineLimit(1)
                        .truncationMode(.middle)
                }

                Spacer(minLength: 0)

                HStack {
                    if model.isUsableAsMainModel {
                        Button {
                            appState.useMainModel(model)
                        } label: {
                            Label(L("Use Model"), systemImage: "checkmark.circle")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioTheme.accent)
                    } else if model.isUsableAsDFlashDraft {
                        Button {
                            appState.useDFlashDraft(model)
                        } label: {
                            Label(L("Use Draft"), systemImage: "bolt")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioTheme.accentSecondary)
                    } else {
                        Text(model.kind == .mtp ? L("Selected through Settings") : L("Repair the files to use this model"))
                            .font(.system(size: 10))
                            .foregroundStyle(StudioTheme.secondaryText)
                            .frame(maxWidth: .infinity)
                    }
                }
            }
        }
    }

    private static func formattedSize(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
    }
}
