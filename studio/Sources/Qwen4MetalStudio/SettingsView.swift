import AppKit
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var appState: AppState

    var body: some View {
        Form {
            Section {
                if appState.restartRequired {
                    Label("Restart the engine to apply the updated launch profile.", systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(StudioTheme.warning)
                        .font(.system(size: 12))
                }

                pathRow("Engine executable", keyPath: \.enginePath, directory: false)
                pathRow("Model folder", keyPath: \.modelPath, directory: true)
                HStack {
                    Text("API port")
                    Spacer()
                    TextField("Port", value: binding(\.port), format: .number)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 110)
                }
                HStack {
                    Text("API key")
                    Spacer()
                    SecureField("Optional", text: binding(\.apiKey))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280)
                }
            } header: {
                Text("Engine")
            } footer: {
                Text("The server binds to 127.0.0.1 only. The API key is stored in Keychain and excluded from the launch profile.")
            }

            Section("Performance profile") {
                HStack {
                    Text("Preset")
                    Spacer()
                    Menu {
                        ForEach(EnginePreset.allCases) { preset in
                            Button {
                                appState.apply(preset)
                            } label: {
                                VStack(alignment: .leading) {
                                    Text(preset.title)
                                    Text(preset.subtitle)
                                        .font(.caption)
                                }
                            }
                        }
                    } label: {
                        Label("Apply Preset", systemImage: "wand.and.stars")
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                }

                HStack {
                    Text("Context length")
                    Spacer()
                    Picker("Context length", selection: binding(\.maxSequenceLength)) {
                        ForEach(Self.contextLengths, id: \.self) { length in
                            Text(Self.formattedTokenCount(length)).tag(length)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }

                HStack {
                    Text("KV precision")
                    Spacer()
                    Picker("KV precision", selection: binding(\.kvBits)) {
                        Text("4-bit").tag(4)
                        Text("8-bit").tag(8)
                        Text("16-bit").tag(16)
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 190)
                }

                Toggle("Strict math (MOMETAL_STRICT_MATH=1)", isOn: binding(\.strictMath))
            }

            Section("DFlash 2 and MTP") {
                HStack {
                    Text("DFlash 2")
                    Spacer()
                    Picker("DFlash 2", selection: binding(\.dflashMode)) {
                        ForEach(SpeculationMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.dflashMode == .custom {
                    pathRow("Draft folder", keyPath: \.dflashPath, directory: true)
                }

                HStack {
                    Text("MTP")
                    Spacer()
                    Picker("MTP", selection: binding(\.mtpMode)) {
                        ForEach(SpeculationMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.mtpMode == .custom {
                    pathRow("MTP folder", keyPath: \.mtpPath, directory: true)
                }

                Stepper(
                    "MTP depth: \(appState.configuration.mtpDepth == 0 ? "Auto" : "\(appState.configuration.mtpDepth)")",
                    value: binding(\.mtpDepth),
                    in: 0...16
                )
            }

            Section("Neural Engine") {
                HStack {
                    Text("ANE prefill")
                    Spacer()
                    Picker("ANE prefill", selection: binding(\.aneMode)) {
                        ForEach(ANEMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 160)
                }
                if appState.configuration.aneMode == .custom {
                    pathRow("ANE models folder", keyPath: \.anePath, directory: true)
                }
            }

            Section("Model identity") {
                HStack {
                    Text("Model name")
                    Spacer()
                    TextField("Defaults to folder name", text: binding(\.modelName))
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 280)
                }
            }

            Section("Storage") {
                LabeledContent("Defaults suite", value: ConfigurationStore.suiteName)
                LabeledContent("Models directory", value: appState.modelLibrary.modelsDirectory.path)
                LabeledContent("Log capacity", value: "10,000 lines")
                Button("Restore Defaults", role: .destructive) {
                    appState.resetConfiguration()
                }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
        .background(StudioTheme.canvas.opacity(0.25))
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
            Button("Choose…") {
                guard let url = selectURL(directory: directory, currentValue: appState.configuration[keyPath: keyPath]) else { return }
                appState.updateConfiguration { $0[keyPath: keyPath] = url.path }
            }
        }
    }

    private func selectURL(directory: Bool, currentValue: String) -> URL? {
        let panel = NSOpenPanel()
        panel.title = directory ? "Choose a Model Folder" : "Choose qwen4-metal4"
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
