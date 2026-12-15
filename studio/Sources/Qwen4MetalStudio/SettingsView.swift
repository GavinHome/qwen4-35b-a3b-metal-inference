import AppKit
import Security
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings

    var body: some View {
        VStack(alignment: .leading, spacing: 22) {
            StudioPageHeader(
                eyebrow: L("App preferences"),
                title: L("Settings"),
                subtitle: L("Appearance, language, and the engine launch profile."),
                trailing: { AnyView(EmptyView()) }
            )

            Form {
                Section {
                    Picker(L("Appearance"), selection: Binding(
                        get: { appSettings.appearance },
                        set: { appSettings.setAppearance($0) }
                    )) {
                        ForEach(StudioAppearance.allCases) { appearance in
                            Text(appearance.title).tag(appearance)
                        }
                    }
                    Picker(L("Language"), selection: Binding(
                        get: { appSettings.language },
                        set: { appSettings.setLanguage($0) }
                    )) {
                        ForEach(StudioLanguage.allCases) { language in
                            Text(language.title).tag(language)
                        }
                    }
                } header: {
                    Text(L("General"))
                } footer: {
                    Text(L("Appearance and language apply immediately."))
                }

                Section {
                    if appState.restartRequired {
                        Label(L("Restart the engine to apply the updated launch profile."), systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(StudioTheme.warning)
                            .font(.system(size: 12))
                    }

                    engineExecutableRow
                    HStack {
                        Text(L("API port"))
                        Spacer(minLength: 12)
                        TextField(
                            value: binding(\.port),
                            format: .number.grouping(.never),
                            prompt: Text(L("Port"))
                        ) {
                            EmptyView()
                        }
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 110, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        Text(L("API key"))
                        StudioInfoBadge(
                            text: L("The server binds to 127.0.0.1 only. The API key is stored in Keychain and excluded from the launch profile.")
                        )
                        Spacer(minLength: 12)
                        SecureField(text: binding(\.apiKey), prompt: Text(L("Optional"))) {
                            EmptyView()
                        }
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280, alignment: .trailing)
                        Button {
                            generateAPIKey()
                        } label: {
                            Image(systemName: "die.face.5")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .help(L("Generate a random API key"))
                    }
                    HStack {
                        Text(L("CORS origin"))
                        Spacer(minLength: 12)
                        TextField(text: binding(\.corsOrigin), prompt: Text(L("Optional, e.g. *"))) {
                            EmptyView()
                        }
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280, alignment: .trailing)
                    }
                    Toggle(L("Keep engine warm"), isOn: binding(\.keepWarm))
                    Toggle(L("Strict math") + " (MOMETAL_STRICT_MATH=1)", isOn: binding(\.strictMath))
                } header: {
                    Text(L("Engine system"))
                }

                Section {
                    pathRow(
                        L("Model folder"),
                        keyPath: \.modelPath,
                        directory: true,
                        info: L("These model settings are remembered per model folder and reapplied automatically when you select it in Models.")
                    )
                    HStack {
                        Text(L("Model name"))
                        Spacer(minLength: 12)
                        TextField(text: binding(\.modelName), prompt: Text(L("Defaults to folder name"))) {
                            EmptyView()
                        }
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280, alignment: .trailing)
                    }
                    HStack {
                        Text(L("Preset"))
                        Spacer(minLength: 12)
                        Menu {
                            ForEach(EnginePreset.allCases) { preset in
                                Button {
                                    appState.apply(preset)
                                } label: {
                                    VStack(alignment: .leading) {
                                        Text(L(preset.title))
                                        Text(L(preset.subtitle))
                                            .font(.caption)
                                    }
                                }
                            }
                        } label: {
                            Label(L("Apply Preset"), systemImage: "wand.and.stars")
                        }
                        .menuStyle(.borderlessButton)
                        .fixedSize()
                    }
                    HStack {
                        Text(L("Context length"))
                        Spacer(minLength: 12)
                        Picker(L("Context length"), selection: binding(\.maxSequenceLength)) {
                            ForEach(Self.contextLengths, id: \.self) { length in
                                Text(Self.formattedTokenCount(length)).tag(length)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    HStack {
                        Text(L("KV precision"))
                        Spacer(minLength: 12)
                        Picker(L("KV precision"), selection: binding(\.kvBits)) {
                            Text("4-bit").tag(4)
                            Text("8-bit").tag(8)
                            Text("16-bit").tag(16)
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    HStack {
                        Text(L("Sparse KV budget"))
                        Spacer(minLength: 12)
                        Picker(L("Sparse KV budget"), selection: binding(\.sparseKVBudget)) {
                            Text(L("Exact dense")).tag(0)
                            ForEach(Self.sparseKVBudgetOptions, id: \.self) { budget in
                                Text(Self.formattedTokenCount(budget)).tag(budget)
                            }
                            if !Self.sparseKVBudgetOptions.contains(appState.configuration.sparseKVBudget),
                               appState.configuration.sparseKVBudget != 0 {
                                Text(Self.formattedTokenCount(appState.configuration.sparseKVBudget))
                                    .tag(appState.configuration.sparseKVBudget)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                } header: {
                    Text(L("Model"))
                }

                Section {
                    HStack {
                        Text("DFlash 2")
                        Spacer(minLength: 12)
                        Picker("DFlash 2", selection: binding(\.dflashMode)) {
                            ForEach(SpeculationMode.allCases) { mode in
                                Text(L(mode.title)).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    if appState.configuration.dflashMode == .custom {
                        pathRow(L("Draft folder"), keyPath: \.dflashPath, directory: true)
                    }

                    HStack {
                        Text("MTP")
                        Spacer(minLength: 12)
                        Picker("MTP", selection: binding(\.mtpMode)) {
                            ForEach(SpeculationMode.allCases) { mode in
                                Text(L(mode.title)).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    if appState.configuration.mtpMode == .custom {
                        pathRow(L("MTP folder"), keyPath: \.mtpPath, directory: true)
                    }

                    HStack {
                        Text(L("MTP depth"))
                        Spacer(minLength: 12)
                        Picker(L("MTP depth"), selection: binding(\.mtpDepth)) {
                            Text(L("Auto")).tag(0)
                            ForEach(Self.depthOptions, id: \.self) { depth in
                                Text(verbatim: String(depth)).tag(depth)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }

                    HStack {
                        Text(L("Loop adapter"))
                        Spacer(minLength: 12)
                        Picker(L("Loop adapter"), selection: binding(\.loopMode)) {
                            ForEach(SpeculationMode.allCases) { mode in
                                Text(L(mode.title)).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    if appState.configuration.loopMode == .custom {
                        pathRow(L("Loop adapter folder"), keyPath: \.loopPath, directory: true)
                    }
                    HStack {
                        Text(L("Loop depth"))
                        Spacer(minLength: 12)
                        Picker(L("Loop depth"), selection: binding(\.loopDepth)) {
                            Text(L("Adapter default")).tag(0)
                            ForEach(Self.depthOptions, id: \.self) { depth in
                                Text(verbatim: String(depth)).tag(depth)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }

                    Toggle(L("Prompt-lookup drafting (PLD)"), isOn: binding(\.pldEnabled))
                } header: {
                    Text(L("Speculative decoding"))
                }

                Section {
                    HStack {
                        Text(L("ANE prefill"))
                        Spacer(minLength: 12)
                        Picker(L("ANE prefill"), selection: binding(\.aneMode)) {
                            ForEach(ANEMode.allCases) { mode in
                                Text(L(mode.title)).tag(mode)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    if appState.configuration.aneMode == .custom {
                        pathRow(L("ANE models folder"), keyPath: \.anePath, directory: true)
                    }
                    HStack {
                        Text(L("ANE tag"))
                        Spacer(minLength: 12)
                        TextField(text: binding(\.aneTag), prompt: Text(verbatim: "auto")) {
                            EmptyView()
                        }
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 160, alignment: .trailing)
                    }
                    Toggle(L("ANE single-copy share"), isOn: binding(\.aneShare))
                } header: {
                    Text(L("Neural Engine"))
                }

                Section {
                    pathRow(
                        L("Cache folder"),
                        keyPath: \.cacheDir,
                        directory: true,
                        info: L("Leave the cache folder empty to keep the prefix cache memory-only.")
                    )
                    HStack {
                        Text(L("Max disk cache"))
                        Spacer(minLength: 12)
                        Picker(L("Max disk cache"), selection: binding(\.maxDiskCacheGB)) {
                            Text(L("Unlimited")).tag(0)
                            ForEach(Self.diskCacheSizeOptions, id: \.self) { size in
                                Text(verbatim: "\(size) GiB").tag(size)
                            }
                            if !Self.diskCacheSizeOptions.contains(appState.configuration.maxDiskCacheGB),
                               appState.configuration.maxDiskCacheGB != 0 {
                                Text(verbatim: "\(appState.configuration.maxDiskCacheGB) GiB")
                                    .tag(appState.configuration.maxDiskCacheGB)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    .disabled(cacheDisabled)
                    HStack {
                        Text(L("Min cache tokens"))
                        Spacer(minLength: 12)
                        Picker(L("Min cache tokens"), selection: binding(\.minCacheTokens)) {
                            ForEach(Self.minCacheTokenOptions, id: \.self) { tokens in
                                Text(verbatim: String(tokens)).tag(tokens)
                            }
                            if !Self.minCacheTokenOptions.contains(appState.configuration.minCacheTokens) {
                                Text(verbatim: String(appState.configuration.minCacheTokens))
                                    .tag(appState.configuration.minCacheTokens)
                            }
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                    }
                    .disabled(cacheDisabled)
                } header: {
                    Text(L("Disk prefix cache"))
                }

                Section {
                    LabeledContent(L("Defaults suite"), value: ConfigurationStore.suiteName)
                    LabeledContent(L("Models directory"), value: EngineLocator.abbreviatingHome(appState.modelLibrary.modelsDirectory.path))
                    LabeledContent(L("Log capacity"), value: "10000 " + L("lines"))
                    Button(L("Restore Defaults"), role: .destructive) {
                        appState.resetConfiguration()
                    }
                } header: {
                    Text(L("Storage"))
                }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)
            .background(StudioTheme.canvas.opacity(0.25))
        }
    }

    private var cacheDisabled: Bool {
        appState.configuration.cacheDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Read-only summary of the engine executable the supervisor discovered.
    private var engineExecutableRow: some View {
        LabeledContent {
            Text(verbatim: EngineLocator.abbreviatingHome(EngineLocator.expandedPath(appState.configuration.enginePath)))
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(StudioTheme.primaryText.opacity(0.88))
                .lineLimit(2)
                .truncationMode(.middle)
                .multilineTextAlignment(.trailing)
                .textSelection(.enabled)
                .frame(maxWidth: 390, alignment: .trailing)
        } label: {
            HStack(spacing: 6) {
                Text(L("Engine executable"))
                StudioInfoBadge(
                    text: L("Discovered automatically. Set the QWEN4_METAL_ENGINE environment variable to override the search order.")
                )
            }
        }
    }

    private func binding<Value>(_ keyPath: WritableKeyPath<EngineConfiguration, Value>) -> Binding<Value> {
        Binding(
            get: { appState.configuration[keyPath: keyPath] },
            set: { newValue in
                appState.updateConfiguration { $0[keyPath: keyPath] = newValue }
            }
        )
    }

    private func pathRow(
        _ title: String,
        keyPath: WritableKeyPath<EngineConfiguration, String>,
        directory: Bool,
        info: String? = nil
    ) -> some View {
        HStack(spacing: 10) {
            Text(title)
            if let info {
                StudioInfoBadge(text: info)
            }
            Spacer(minLength: 12)
            TextField(
                text: Binding(
                    get: { EngineLocator.abbreviatingHome(appState.configuration[keyPath: keyPath]) },
                    set: { newValue in
                        let expanded = newValue.hasPrefix("~") ? EngineLocator.expandedPath(newValue) : newValue
                        appState.updateConfiguration { $0[keyPath: keyPath] = expanded }
                    }
                ),
                prompt: Text(title)
            ) {
                EmptyView()
            }
            .textFieldStyle(.roundedBorder)
            .font(.system(size: 11, design: .monospaced))
            .frame(maxWidth: 390, alignment: .trailing)
            Button(L("Choose…")) {
                guard let url = selectURL(directory: directory, currentValue: appState.configuration[keyPath: keyPath]) else { return }
                appState.updateConfiguration { $0[keyPath: keyPath] = url.path }
            }
        }
    }

    private func selectURL(directory: Bool, currentValue: String) -> URL? {
        let panel = NSOpenPanel()
        panel.title = directory ? L("Choose a Model Folder") : L("Choose qwen4-metal4")
        panel.canChooseFiles = !directory
        panel.canChooseDirectories = directory
        panel.allowsMultipleSelection = false
        panel.resolvesAliases = true
        let current = EngineLocator.expandedURL(currentValue)
        panel.directoryURL = directory ? current : current.deletingLastPathComponent()
        return panel.runModal() == .OK ? panel.url : nil
    }

    /// Generates a 32-character base62 API key from cryptographically secure
    /// random bytes and stores it through the normal configuration pipeline.
    private func generateAPIKey() {
        var bytes = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else { return }
        let alphabet = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
        let key = String(bytes.map { alphabet[Int($0) % alphabet.count] })
        appState.updateConfiguration { $0.apiKey = key }
    }

    private static let contextLengths = [4_096, 8_192, 32_768, 65_536, 131_072, 262_144, 1_048_576]
    private static let sparseKVBudgetOptions = [4_096, 8_192, 12_288, 16_384, 24_576, 32_768, 65_536]
    private static let depthOptions = Array(1...16)
    private static let diskCacheSizeOptions = [2, 4, 6, 8, 12, 16, 24, 32, 64, 128]
    private static let minCacheTokenOptions = [256, 512, 1_024, 2_048, 4_096, 8_192]

    private static func formattedTokenCount(_ value: Int) -> String {
        if value >= 1_000_000 { return "\(Double(value) / 1_000_000)M" }
        if value >= 1_000 { return "\(value / 1_000)K" }
        return String(value)
    }
}
