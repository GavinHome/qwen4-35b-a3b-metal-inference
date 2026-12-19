import AppKit
import Foundation

/// Coding agents that can be pointed at the running engine, the way
/// Splash's "Coding Agents" menu does it:
///
/// - DSH means the **DeepSeek Harness desktop app**. It boots a profile the
///   CLI refuses to launch, so Studio registers a provider in that profile's
///   patch file (a backup is kept) and opens the app.
/// - OpenCode reads a provider from the `OPENCODE_CONFIG_CONTENT` variable,
///   so the user's own configuration is not touched.
///
/// Pi is listed for installation guidance only; wiring it up writes into
/// its own config directory, which is left to the user.
enum CodingAgentKind: String, CaseIterable, Identifiable, Hashable {
    case dsh
    case opencode
    case pi

    var id: String { rawValue }

    var title: String {
        switch self {
        case .dsh: "DSH"
        case .opencode: "OpenCode"
        case .pi: "Pi"
        }
    }

    var executableName: String {
        switch self {
        case .dsh: "dsh"
        case .opencode: "opencode"
        case .pi: "pi"
        }
    }

    /// The desktop app bundle identifier, when the agent has one.
    var bundleIdentifier: String? {
        switch self {
        case .dsh: "com.deepseek.dsh"
        case .opencode, .pi: nil
        }
    }

    /// Whether Studio can launch this agent against the local model.
    var canLaunch: Bool { self != .pi }

    var website: URL {
        switch self {
        case .dsh: URL(string: "https://www.npmjs.com/package/@deepseek-ai/dsh")!
        case .opencode: URL(string: "https://opencode.ai/docs/")!
        case .pi: URL(string: "https://pi.dev/")!
        }
    }

    /// Ways to install the agent, most relevant first.
    var installCommands: [String] {
        switch self {
        // The desktop app's installer is not distributed through a package
        // manager Studio can verify; the guide links to the project instead.
        case .dsh: []
        case .opencode: ["curl -fsSL https://opencode.ai/install | bash", "npm install -g opencode-ai"]
        case .pi: []
        }
    }
}

enum CodingAgentLocator {
    /// Directories GUI apps cannot rely on `PATH` for. Terminal login shells
    /// add them, so a script may still find the tool by name afterwards.
    static func commonDirectories(home: URL) -> [URL] {
        [
            home.appendingPathComponent(".bun/bin"),
            home.appendingPathComponent(".opencode/bin"),
            home.appendingPathComponent(".local/bin"),
            home.appendingPathComponent("bin"),
            URL(fileURLWithPath: "/opt/homebrew/bin"),
            URL(fileURLWithPath: "/usr/local/bin"),
        ]
    }

    /// The desktop app for agents that have one, wherever it is installed.
    @MainActor
    static func desktopApp(
        _ kind: CodingAgentKind,
        workspace: NSWorkspace = .shared,
        fileManager: FileManager = .default
    ) -> URL? {
        guard let identifier = kind.bundleIdentifier else { return nil }
        if let url = workspace.urlForApplication(withBundleIdentifier: identifier) {
            return url
        }
        // NSWorkspace may not know an app that was installed moments ago.
        let byName = URL(fileURLWithPath: "/Applications/DeepSeek Harness.app", isDirectory: true)
        return fileManager.fileExists(atPath: byName.path) ? byName : nil
    }

    static func locate(
        _ kind: CodingAgentKind,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = FileManager.default.homeDirectoryForCurrentUser,
        fileManager: FileManager = .default
    ) -> URL? {
        var candidates: [URL] = []
        for directory in environment["PATH"]?.split(separator: ":", omittingEmptySubsequences: true) ?? [] {
            candidates.append(URL(fileURLWithPath: String(directory)).appendingPathComponent(kind.executableName))
        }
        candidates.append(contentsOf: commonDirectories(home: home).map { $0.appendingPathComponent(kind.executableName) })
        return candidates.first { fileManager.isExecutableFile(atPath: $0.path) }
    }

    @MainActor
    static func isInstalled(_ kind: CodingAgentKind) -> Bool {
        desktopApp(kind) != nil || locate(kind) != nil
    }
}

/// Everything an agent needs to reach the engine, taken from the running
/// instance.
struct CodingAgentTarget: Equatable {
    var baseURL: URL
    /// Portion of `baseURL` with `/v1`, as both agents expect it.
    var endpoint: URL { baseURL.appendingPathComponent("v1") }
    var port: Int
    /// The model the agent starts with.
    var model: String
    /// Every model the engine serves, so the agent can switch between them.
    var models: [EngineModel]
    /// Context window in tokens; `nil` when the engine did not report it.
    var contextLength: Int?
}

@MainActor
enum CodingAgentLauncher {
    static let providerID = "qwen4-metal-studio"
    /// DSH refuses a provider without a key. The engine ignores it unless
    /// it was started with an API key of its own.
    static let placeholderAPIKey = "local"

    static var directory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("com.qwen4metal.studio/agents", isDirectory: true)
    }

    static func makeTarget(configuration: EngineConfiguration, models: [EngineModel]) -> CodingAgentTarget? {
        let model = configuration.displayModelName
        let primary = models.first { $0.id == model } ?? models.first
        guard let primary else { return nil }
        let configuredContext = configuration.maxSequenceLength
        return CodingAgentTarget(
            baseURL: configuration.baseURL,
            port: configuration.port,
            model: primary.id,
            models: models,
            contextLength: primary.contextLength ?? (configuredContext > 0 ? configuredContext : nil)
        )
    }

    // MARK: - OpenCode

    /// The `OPENCODE_CONFIG_CONTENT` object: one provider for the engine.
    static func opencodeConfig(target: CodingAgentTarget) throws -> String {
        let context = target.contextLength ?? 1_048_576
        // Same split Splash uses: the output allowance is capped, and a small
        // window keeps room for the conversation.
        let output = min(32_768, max(1, context / 4))
        var models: [String: Any] = [:]
        for model in target.models {
            let limit = model.contextLength ?? context
            let modelOutput = min(32_768, max(1, limit / 4))
            models[model.id] = [
                "name": model.id,
                "limit": ["context": limit, "input": max(1, limit - modelOutput), "output": modelOutput],
            ]
        }
        let provider: [String: Any] = [
            "npm": "@ai-sdk/openai-compatible",
            "name": "Qwen4 Metal Studio",
            "options": ["baseURL": target.endpoint.absoluteString, "apiKey": placeholderAPIKey],
            "models": models,
        ]
        let config: [String: Any] = [
            "model": "\(providerID)/\(target.model)",
            "small_model": "\(providerID)/\(target.model)",
            "provider": [providerID: provider],
        ]
        let data = try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        return String(decoding: data, as: UTF8.self)
    }

    // MARK: - Launching

    /// Writes the agent's configuration and a `.command` script and returns
    /// the script. Split from `launch` so the files can be checked in tests.
    static func prepare(
        _ kind: CodingAgentKind,
        target: CodingAgentTarget,
        executable: URL?,
        directory outputDirectory: URL = directory,
        fileManager: FileManager = .default
    ) throws -> URL {
        guard kind.canLaunch else {
            throw CodingAgentError.launchNotSupported(kind)
        }
        try fileManager.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let commandURL: URL
        switch kind {
        case .dsh:
            throw CodingAgentError.launchNotSupported(kind)
        case .opencode:
            let configURL = outputDirectory.appendingPathComponent("opencode.json")
            try opencodeConfig(target: target).write(to: configURL, atomically: true, encoding: .utf8)
            commandURL = outputDirectory.appendingPathComponent("launch-opencode.command")
            try Self.opencodeScript(executable: executable, configPath: configURL.path)
                .write(to: commandURL, atomically: true, encoding: .utf8)
        case .pi:
            throw CodingAgentError.launchNotSupported(kind)
        }
        try fileManager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: commandURL.path)
        return commandURL
    }

    /// Opens the agent on the engine and returns a line describing what was
    /// done, for the log.
    static func launch(
        _ kind: CodingAgentKind,
        target: CodingAgentTarget,
        executable: URL?,
        workspace: NSWorkspace = .shared
    ) throws -> String {
        switch kind {
        case .dsh:
            guard let app = CodingAgentLocator.desktopApp(kind, workspace: workspace) else {
                throw CodingAgentError.appNotFound(kind)
            }
            let changed = try DSHDesktopConfig.registerProvider(target: target)
            let file = EngineLocator.abbreviatingHome(DSHDesktopConfig.patchURL().path)
            let configuration = NSWorkspace.OpenConfiguration()
            configuration.activates = true
            workspace.openApplication(at: app, configuration: configuration)
            return changed
                ? "Added provider \(DSHDesktopConfig.providerID) to \(file). Pick it in the DSH model picker."
                : "Provider \(DSHDesktopConfig.providerID) in \(file) is already up to date."
        case .opencode:
            let commandURL = try prepare(kind, target: target, executable: executable)
            _ = workspace.open(commandURL)
            return "Started \(kind.title) on \(target.model)."
        case .pi:
            throw CodingAgentError.launchNotSupported(kind)
        }
    }

    /// Paths here are chosen by Studio and contain no quotes, but they are
    /// quoted anyway.
    private static func shellPath(_ path: String) -> String {
        "'" + path.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    static func opencodeScript(executable: URL?, configPath: String) -> String {
        let tool = executable.map { Self.shellPath($0.path) } ?? CodingAgentKind.opencode.executableName
        return """
        #!/bin/bash
        # Generated by Qwen4 Metal Studio: start OpenCode on the local model.
        TOOL=\(tool)
        [ -x "$TOOL" ] || TOOL="$(command -v \(CodingAgentKind.opencode.executableName))"
        export OPENCODE_CONFIG_CONTENT="$(cat \(Self.shellPath(configPath)))"
        if [ -n "$http_proxy$https_proxy$all_proxy$HTTP_PROXY$HTTPS_PROXY$ALL_PROXY" ]; then
          export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
          export no_proxy="$NO_PROXY"
        fi
        exec "$TOOL"

        """
    }
}

enum CodingAgentError: LocalizedError {
    case launchNotSupported(CodingAgentKind)
    case engineNotRunning
    case appNotFound(CodingAgentKind)
    case configUnreadable(String)

    var errorDescription: String? {
        switch self {
        case .launchNotSupported(let kind): "Studio cannot launch \(kind.title) yet."
        case .engineNotRunning: "Start the engine first."
        case .appNotFound(let kind): "\(kind.title) was not found. Use Install guide in the Coding Agents menu."
        case .configUnreadable(let path): "The DSH configuration could not be updated: \(path)"
        }
    }
}

/// Edits the DSH desktop profile's `cordis.patch.yml` so the app lists the
/// engine as a provider. The file is a YAML list of patch entries, and the
/// one that matters has `id: llm-pi-ai` with a `providers` mapping. It is
/// edited line by line: everything outside our provider block is kept byte
/// for byte, and a dated backup is written before each change.
enum DSHDesktopConfig {
    static let providerID = "qwen4-metal-studio"
    static let profileDirectory = "profiles/desktop"
    static let patchFile = "cordis.patch.yml"

    static func patchURL(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> URL {
        let root = environment["DSH_HOME"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
            ?? home.appendingPathComponent(".dsh", isDirectory: true)
        return root.appendingPathComponent(profileDirectory).appendingPathComponent(patchFile)
    }

    static func yamlString(_ value: String) -> String {
        "\"" + value.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
    }

    /// Our provider block, indented to sit under `providers:`.
    @MainActor
    static func providerLines(target: CodingAgentTarget) -> [String] {
        let fallbackContext = target.contextLength ?? 1_048_576
        var lines = [
            "      \(providerID):",
            "        displayName: Qwen4 Metal Studio",
            "        api: openai-completions",
            "        baseURL: \(DSHDesktopConfig.yamlString(target.endpoint.absoluteString))",
            "        # The engine checks no key; DSH still needs one to be present.",
            "        headers:",
            "          Authorization: Bearer \(CodingAgentLauncher.placeholderAPIKey)",
            "        models:",
        ]
        for model in target.models {
            lines.append("          - id: \(DSHDesktopConfig.yamlString(model.id))")
            lines.append("            name: \(DSHDesktopConfig.yamlString(model.id))")
            lines.append("            contextWindow: \(model.contextLength ?? fallbackContext)")
        }
        return lines
    }

    /// Returns the file with our provider added or refreshed.
    ///
    /// Only a provider with Studio's own id is ever replaced. Anything else
    /// in the file, including a provider written by hand for the same
    /// server, is left exactly as it is.
    @MainActor
    static func upsert(in yaml: String, target: CodingAgentTarget) -> String {
        var lines = yaml.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if yaml.isEmpty { lines = [] }
        let block = providerLines(target: target)
        let entryID = "- id: llm-pi-ai"

        func indent(_ line: String) -> Int { line.prefix { $0 == " " }.count }
        func startsEntry(_ index: Int) -> Bool {
            let line = lines[index]
            return indent(line) == 0 && (line.hasPrefix("- ") || line.hasPrefix("-\t"))
        }

        guard let entry = lines.firstIndex(where: { $0 == entryID }) else {
            // No provider section yet: append a new entry at the end of the list.
            if !yaml.isEmpty, yaml.hasSuffix("\n") == false { lines.append("") }
            lines.append(contentsOf: [
                "- id: llm-pi-ai",
                "  name: \"@deepseek-ai/dsh-llm-pi-ai\"",
                "  config:",
                "    providers:",
            ] + block)
            return lines.joined(separator: "\n") + "\n"
        }

        var entryEnd = lines.index(after: entry)
        while entryEnd < lines.count, !startsEntry(entryEnd) { entryEnd += 1 }

        if let providers = lines[entry..<entryEnd].firstIndex(where: { $0 == "    providers:" }) {
            // Providers region: lines indented six or more, until it dedents.
            var regionEnd = lines.index(after: providers)
            while regionEnd < entryEnd {
                let line = lines[regionEnd]
                if !line.trimmingCharacters(in: .whitespaces).isEmpty, indent(line) < 6 { break }
                regionEnd += 1
            }
            let starts = lines[providers..<regionEnd].indices.filter { indent(lines[$0]) == 6 && !lines[$0].dropFirst(6).hasPrefix(" ") }
            if let start = starts.first(where: { lines[$0] == "      \(providerID):" }) {
                // Studio's own provider from an earlier launch: refresh it.
                let position = starts.firstIndex(of: start)!
                let end = position + 1 < starts.count ? starts[position + 1] : regionEnd
                lines.replaceSubrange(start..<end, with: block)
            } else {
                lines.insert(contentsOf: block, at: regionEnd)
            }
        } else {
            // The entry has no providers mapping: add one under its config.
            if let config = lines[entry..<entryEnd].firstIndex(where: { $0 == "  config:" }) {
                lines.insert(contentsOf: ["    providers:"] + block, at: lines.index(after: config))
            } else {
                lines.insert(contentsOf: ["  config:", "    providers:"] + block, at: lines.index(after: entry))
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Backs up the patch file, then adds or refreshes the provider. Returns
    /// whether the file was changed.
    @MainActor
    static func registerProvider(
        target: CodingAgentTarget,
        fileManager: FileManager = .default,
        url: URL? = nil
    ) throws -> Bool {
        let fileURL = url ?? patchURL()
        let existing = (try? String(contentsOf: fileURL, encoding: .utf8)) ?? ""
        let updated = upsert(in: existing, target: target)
        guard updated != existing else { return false }
        try fileManager.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fileManager.fileExists(atPath: fileURL.path) {
            let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
            let backup = fileURL.appendingPathExtension("studio-backup-\(stamp)")
            try? fileManager.copyItem(at: fileURL, to: backup)
        }
        try updated.write(to: fileURL, atomically: true, encoding: .utf8)
        return true
    }
}
