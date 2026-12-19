import AppKit
import SwiftUI

struct ModelDownloadSheet: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings
    @ObservedObject private var manager: ModelDownloadManager

    @State private var source: ModelDownloadSource = .huggingFace
    @State private var repositoryID = ""
    @State private var folderName = ""
    @State private var kind: ModelDownloadKind = .main
    @State private var hfToken = ""
    @State private var formError: String?

    private var library: ModelLibrary { appState.modelLibrary }

    init(manager: ModelDownloadManager) {
        self.manager = manager
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            header

            ScrollView {
                Form {
                    Section {
                        Picker(L("Download from"), selection: $source) {
                            ForEach(ModelDownloadSource.allCases) { source in
                                Text(source.title).tag(source)
                            }
                        }
                        .pickerStyle(.segmented)

                        TextField(L("namespace/model"), text: $repositoryID)
                            .textFieldStyle(.roundedBorder)
                            .autocorrectionDisabled()

                        TextField(L("Local folder name"), text: $folderName)
                            .textFieldStyle(.roundedBorder)
                            .autocorrectionDisabled()

                        Picker(L("Kind"), selection: $kind) {
                            ForEach(ModelDownloadKind.allCases) { kind in
                                Text(L(kind.title)).tag(kind)
                            }
                        }
                        .pickerStyle(.segmented)

                        Text(previewPath)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(StudioTheme.secondaryText)
                            .textSelection(.enabled)
                            .lineLimit(2)
                            .truncationMode(.middle)
                    } header: {
                        Text(L("Source"))
                    }

                    if source == .huggingFace {
                        Section {
                            SecureField(L("Hugging Face token (optional)"), text: $hfToken)
                                .textFieldStyle(.roundedBorder)
                            Text(L("The token is passed only through HF_TOKEN for this download and is never saved or logged."))
                                .font(.system(size: 10))
                                .foregroundStyle(StudioTheme.secondaryText)
                        } header: {
                            Text(L("Authentication"))
                        }
                    }

                    Section {
                        Text(L("Hugging Face uses `hf download`; ModelScope uses `modelscope download`. Studio searches PATH, explicit CLI path environment variables, ~/.local/bin, ~/bin, Homebrew, and conda locations. Install with: python3 -m pip install --user -U 'huggingface_hub[cli]'  or  python3 -m pip install --user -U modelscope"))
                            .font(.system(size: 11))
                            .foregroundStyle(StudioTheme.secondaryText)
                    } header: {
                        Text(L("Command line tools"))
                    }
                }
                .formStyle(.grouped)
                .disabled(manager.isActive)
            }

            if manager.state != .idle {
                statusPanel
            }

            if let error = formError {
                Text(error)
                    .font(.system(size: 11))
                    .foregroundStyle(StudioTheme.danger)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HStack(spacing: 10) {
                Spacer()

                Button(manager.isActive ? L("Cancel") : L("Done")) {
                    if manager.isActive {
                        Task { await manager.cancel() }
                    } else {
                        closeSheet()
                    }
                }
                .keyboardShortcut(.cancelAction)

                if !manager.isActive {
                    Button(L("Start Download")) {
                        startDownload()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(StudioTheme.accent)
                    .disabled(repositoryID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || folderName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
        .padding(24)
        .frame(width: 640, height: 700)
        .background(StudioTheme.canvas)
        .interactiveDismissDisabled(manager.isActive)
        .onAppear {
            if !manager.isActive {
                manager.reset()
            }
        }
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(StudioTheme.accent.opacity(0.12))
                Image(systemName: "arrow.down.circle.fill")
                    .font(.system(size: 24, weight: .medium))
                    .foregroundStyle(StudioTheme.accent)
            }
            .frame(width: 50, height: 50)

            VStack(alignment: .leading, spacing: 5) {
                Text(L("DOWNLOAD MODEL"))
                    .font(.system(size: 10, weight: .bold, design: .rounded))
                    .tracking(1.5)
                    .foregroundStyle(StudioTheme.accent)
                Text(L("Add to your local library"))
                    .font(.system(size: 23, weight: .semibold, design: .rounded))
                    .foregroundStyle(StudioTheme.primaryText)
                Text(L("Download directly into the resolved models directory used by Studio."))
                    .font(.system(size: 12))
                    .foregroundStyle(StudioTheme.secondaryText)
            }
            Spacer(minLength: 0)
        }
    }

    private var previewPath: String {
        let name = folderName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return library.modelsDirectory.path }
        return library.modelsDirectory.appendingPathComponent(name, isDirectory: true).path
    }

    private var statusPanel: some View {
        VStack(alignment: .leading, spacing: 11) {
            HStack(spacing: 8) {
                Circle()
                    .fill(statusTint)
                    .frame(width: 7, height: 7)
                Text(manager.statusMessage)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(StudioTheme.primaryText)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                if let progress = manager.progress {
                    Text(verbatim: "\(Int((progress * 100).rounded()))%")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .foregroundStyle(statusTint)
                }
            }

            if manager.isActive {
                ProgressView(value: manager.progress ?? 0)
                    .progressViewStyle(.linear)
                    .tint(statusTint)
            }

            if manager.state == .completed, let target = manager.targetDirectory {
                Divider().overlay(StudioTheme.border)
                HStack(spacing: 10) {
                    Button(L("Open Folder"), systemImage: "folder") {
                        NSWorkspace.shared.open(target)
                    }
                    .buttonStyle(.bordered)

                    Spacer()

                    Button(L("Use Model"), systemImage: "checkmark.circle") {
                        useCompletedModel()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(StudioTheme.accent)
                    .disabled(!canUseCompletedModel)
                }
                if !canUseCompletedModel {
                    Text(L("Use Model becomes available after the downloaded files are recognized as a ready model of the selected kind."))
                        .font(.system(size: 10))
                        .foregroundStyle(StudioTheme.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioTheme.surface.opacity(0.72), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(statusTint.opacity(0.22), lineWidth: 1)
        }
    }

    private var statusTint: Color {
        switch manager.state {
        case .completed: StudioTheme.success
        case .failed: StudioTheme.danger
        case .cancelled: StudioTheme.warning
        case .cancelling, .scanning: StudioTheme.info
        case .downloading: StudioTheme.accent
        case .idle: StudioTheme.secondaryText
        }
    }

    private var canUseCompletedModel: Bool {
        guard let model = manager.completedModel else { return false }
        switch manager.completedKind {
        case .main:
            return model.isUsableAsMainModel
        case .draft:
            return model.isUsableAsDFlashDraft
        case .mtp:
            return model.kind == .mtp && model.completeness.isReady
        case nil:
            return false
        }
    }

    private func startDownload() {
        formError = nil
        do {
            try manager.start(ModelDownloadRequest(
                source: source,
                repositoryID: repositoryID,
                folderName: folderName,
                kind: kind,
                hfToken: hfToken
            ))
        } catch {
            formError = error.localizedDescription
            appState.logStore.append(
                line: "Model download was not started: \(error.localizedDescription)",
                source: "model-download",
                level: .error
            )
        }
    }

    private func useCompletedModel() {
        guard let model = manager.completedModel, canUseCompletedModel else { return }
        switch manager.completedKind {
        case .main:
            appState.useMainModel(model)
        case .draft:
            appState.useDFlashDraft(model)
        case .mtp:
            appState.useMTPModel(model)
        case nil:
            break
        }
    }

    private func closeSheet() {
        manager.reset()
        dismiss()
    }
}
