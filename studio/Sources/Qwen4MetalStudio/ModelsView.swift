import AppKit
import SwiftUI

struct ModelsView: View {
    @EnvironmentObject private var appState: AppState
    @State private var pendingDeletion: LocalModel?
    @State private var deleteError: String?
    @State private var showingDownloadSheet = false

    private var library: ModelLibrary { appState.modelLibrary }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                StudioPageHeader(
                    eyebrow: "Local library",
                    title: "Models",
                    subtitle: "Scan ~/models for Qwen4 checkpoints, DFlash 2 drafts, and MTP adapters.",
                    trailing: {
                        AnyView(
                            HStack(spacing: 10) {
                                Button {
                                    showingDownloadSheet = true
                                } label: {
                                    Label("Download", systemImage: "arrow.down.circle")
                                }
                                .buttonStyle(.borderedProminent)
                                .tint(StudioTheme.accent)

                                Button {
                                    Task { await library.scan() }
                                } label: {
                                    if library.isScanning {
                                        ProgressView().controlSize(.small)
                                    } else {
                                        Label("Rescan", systemImage: "arrow.clockwise")
                                    }
                                }
                                .buttonStyle(.bordered)
                                .disabled(library.isScanning)
                            }
                        )
                    }
                )

                HStack(spacing: 10) {
                    StudioTag(title: "\(library.models.count) discovered", systemImage: "square.stack.3d.up")
                    StudioTag(
                        title: "\(library.models.filter(\.completeness.isReady).count) ready",
                        tint: StudioTheme.success,
                        systemImage: "checkmark.seal"
                    )
                    StudioTag(
                        title: Self.formattedSize(library.models.reduce(0) { $0 + $1.weightBytes }),
                        tint: StudioTheme.info,
                        systemImage: "internaldrive"
                    )
                    Spacer()
                    Text(library.modelsDirectory.path)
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

                if library.isScanning && library.models.isEmpty {
                    StudioEmptyState(
                        systemImage: "arrow.triangle.2.circlepath",
                        title: "Scanning local models",
                        message: "Reading config.json files and validating safetensors shards."
                    )
                } else if library.models.isEmpty {
                    StudioEmptyState(
                        systemImage: "square.stack.3d.up.slash",
                        title: "No models found",
                        message: "Download a Qwen4 checkpoint or DFlash 2 draft into ~/models, then rescan.",
                        action: {
                            AnyView(
                                Button("Choose Folder in Finder", systemImage: "folder") {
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
            "Permanently delete local model files?",
            isPresented: Binding(
                get: { pendingDeletion != nil },
                set: { if !$0 { pendingDeletion = nil } }
            ),
            titleVisibility: .visible,
            presenting: pendingDeletion
        ) { model in
            Button("Delete \(model.name)", role: .destructive) {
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
            Button("Cancel", role: .cancel) { pendingDeletion = nil }
        } message: { model in
            Text(library.makeDeletionRequest(for: model).message)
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
                            StudioTag(title: model.kind.title, tint: model.kind == .dflash2 ? StudioTheme.accentSecondary : StudioTheme.accent)
                            StudioTag(
                                title: model.completeness.title,
                                tint: model.completeness.tint,
                                systemImage: model.completeness.isReady ? "checkmark" : "exclamationmark"
                            )
                        }
                    }
                    Spacer(minLength: 0)
                    Menu {
                        Button("Reveal in Finder", systemImage: "folder") {
                            NSWorkspace.shared.activateFileViewerSelecting([model.path])
                        }
                        Button("Copy Path") {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(model.path.path, forType: .string)
                        }
                        Divider()
                        Button("Delete Model Files…", systemImage: "trash", role: .destructive) {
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
                    Text("\(model.weightFileNames.count) safetensors shard\(model.weightFileNames.count == 1 ? "" : "s")")
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.secondaryText)
                    Text(model.completeness.detail)
                        .font(.system(size: 11))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(model.path.path)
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
                            Label("Use Model", systemImage: "checkmark.circle")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioTheme.accent)
                    } else if model.isUsableAsDFlashDraft {
                        Button {
                            appState.useDFlashDraft(model)
                        } label: {
                            Label("Use Draft", systemImage: "bolt")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(StudioTheme.accentSecondary)
                    } else {
                        Text(model.kind == .mtp ? "Selected through Settings" : "Repair the files to use this model")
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
