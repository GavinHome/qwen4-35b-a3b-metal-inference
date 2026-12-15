import AppKit
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var appSettings: AppSettings

    var body: some View {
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

                pathRow(L("Engine executable"), keyPath: \.enginePath, directory: false)
                HStack {
                    Text(L("API port"))
                    Spacer()
                    TextField(L("Port"), value: binding(\.port), format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 110)
                }
                HStack {
                    Text(L("API key"))
                    Spacer()
                    SecureField(L("Optional"), text: binding(\.apiKey))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280)
                }
                HStack {
                    Text(L("CORS origin"))
                    Spacer()
                    TextField(L("Optional, e.g. *"), text: binding(\.corsOrigin))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280)
                }
                Toggle(L("Keep engine warm"), isOn: binding(\.keepWarm))
                Toggle(L("Strict math") + " (MOMETAL_STRICT_MATH=1)", isOn: binding(\.strictMath))
            } header: {
                Text(L("Engine system"))
            } footer: {
                Text(L("The server binds to 127.0.0.1 only. The API key is stored in Keychain and excluded from the launch profile."))
            }

            Section {
                pathRow(L("Model folder"), keyPath: \.modelPath, directory: true)
                HStack {
                    Text(L("Model name"))
                    Spacer()
                    TextField(L("Defaults to folder name"), text: binding(\.modelName))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280)
                }
                HStack {
                    Text(L("Preset"))
                    Spacer()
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
                    Spacer()
                    Picker(L("Context length"), selection: binding(\.maxSequenceLength)) {
                        ForEach(Self.contextLengths, id: \.self) { length in
                            Text(Self.formattedTokenCount(length)).tag(length)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                HStack {
                    Text(L("KV precision"))
                    Spacer()
                    Picker(L("KV precision"), selection: binding(\.kvBits)) {
                        Text("4-bit").tag(4)
                        Text("8-bit").tag(8)
                        Text("16-bit").tag(16)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 190)
                }
                Stepper(
                    L("Sparse KV budget") + ": \(appState.configuration.sparseKVBudget == 0 ? L("Exact dense") : Self.formattedTokenCount(appState.configuration.sparseKVBudget))",
                    value: binding(\.sparseKVBudget),
                    in: 0...262_144,
                    step: 4_096
                )
            } header: {
                Text(L("Model"))
            }

            Section {
                HStack {
                    Text("DFlash 2")
                    Spacer()
                    Picker("DFlash 2", selection: binding(\.dflashMode)) {
                        ForEach(SpeculationMode.allCases) { mode in
                            Text(L(mode.title)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.dflashMode == .custom {
                    pathRow(L("Draft folder"), keyPath: \.dflashPath, directory: true)
                }

                HStack {
                    Text("MTP")
                    Spacer()
                    Picker("MTP", selection: binding(\.mtpMode)) {
                        ForEach(SpeculationMode.allCases) { mode in
                            Text(L(mode.title)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.mtpMode == .custom {
                    pathRow(L("MTP folder"), keyPath: \.mtpPath, directory: true)
                }

                Stepper(
                    L("MTP depth") + ": \(appState.configuration.mtpDepth == 0 ? L("Auto") : String(appState.configuration.mtpDepth))",
                    value: binding(\.mtpDepth),
                    in: 0...16
                )

                HStack {
                    Text(L("Loop adapter"))
                    Spacer()
                    Picker(L("Loop adapter"), selection: binding(\.loopMode)) {
                        ForEach(SpeculationMode.allCases) { mode in
                            Text(L(mode.title)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.loopMode == .custom {
                    pathRow(L("Loop adapter folder"), keyPath: \.loopPath, directory: true)
                }
                Stepper(
                    L("Loop depth") + ": \(appState.configuration.loopDepth == 0 ? L("Adapter default") : String(appState.configuration.loopDepth))",
                    value: binding(\.loopDepth),
                    in: 0...16
                )

                Toggle(L("Prompt-lookup drafting (PLD)"), isOn: binding(\.pldEnabled))
            } header: {
                Text(L("Speculative decoding"))
            }

            Section {
                HStack {
                    Text(L("ANE prefill"))
                    Spacer()
                    Picker(L("ANE prefill"), selection: binding(\.aneMode)) {
                        ForEach(ANEMode.allCases) { mode in
                            Text(L(mode.title)).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.aneMode == .custom {
                    pathRow(L("ANE models folder"), keyPath: \.anePath, directory: true)
                }
                HStack {
                    Text(L("ANE tag"))
                    Spacer()
                    TextField("auto", text: binding(\.aneTag))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 160)
                }
                Toggle(L("ANE single-copy share"), isOn: binding(\.aneShare))
            } header: {
                Text(L("Neural Engine"))
            }

            Section {
                pathRow(L("Cache folder"), keyPath: \.cacheDir, directory: true)
                Stepper(
                    L("Max disk cache") + ": \(appState.configuration.maxDiskCacheGB == 0 ? L("Unlimited") : "\(appState.configuration.maxDiskCacheGB) GiB")",
                    value: binding(\.maxDiskCacheGB),
                    in: 0...512
                )
                .disabled(cacheDisabled)
                Stepper(
                    L("Min cache tokens") + ": \(appState.configuration.minCacheTokens)",
                    value: binding(\.minCacheTokens),
                    in: 0...65_536,
                    step: 256
                )
                .disabled(cacheDisabled)
            } header: {
                Text(L("Disk prefix cache"))
            } footer: {
                Text(L("Leave the cache folder empty to keep the prefix cache memory-only."))
            }

            Section {
                LabeledContent(L("Defaults suite"), value: ConfigurationStore.suiteName)
                LabeledContent(L("Models directory"), value: appState.modelLibrary.modelsDirectory.path)
                LabeledContent(L("Log capacity"), value: L("10,000 lines"))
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

    private var cacheDisabled: Bool {
        appState.configuration.cacheDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func binding<Value>(_ keyPath: WritableKeyPath<EngineConfiguration, Value>) -> Binding<Value> {
        Binding(
            get: { appState.configuration[keyPath: keyPath] },
            set: { newValue in
                appState.updateConfiguration { $0[keyPath: keyPath] = newValue }
            }
        )
    }

    private func pathRow(_ title: String, keyPath: WritableKeyPath<EngineConfiguration, String>, directory: Bool) -> some View {
        HStack(spacing: 10) {
            Text(title)
            Spacer(minLength: 8)
            TextField(title, text: binding(keyPath))
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 11, design: .monospaced))
                .frame(maxWidth: 390)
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

    private static let contextLengths = [4_096, 8_192, 32_768, 65_536, 131_072, 262_144, 1_048_576]

    private static func formattedTokenCount(_ value: Int) -> String {
        if value >= 1_000_000 { return "\(Double(value) / 1_000_000)M" }
        if value >= 1_000 { return "\(value / 1_000)K" }
        return String(value)
    }
}
