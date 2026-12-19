import AppKit
import Foundation

/// Command-line coding agents that can be pointed at the running engine,
/// the way Splash's "Coding Agents" menu does it. Each agent gets its own
/// configuration channel, so nothing in the user's own config files is
/// touched:
///
/// - DSH reads an extra patch layer from `--patch <file>`.
/// - OpenCode reads a provider from the `OPENCODE_CONFIG_CONTENT` variable.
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
        case .dsh: ["bun install -g @deepseek-ai/dsh", "npm install -g @deepseek-ai/dsh"]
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

    static func isInstalled(_ kind: CodingAgentKind) -> Bool {
        locate(kind) != nil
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

    // MARK: - DSH

    /// A DSH patch layer that adds one provider pointing at the engine and
    /// makes its model the default. Applied with `--patch`, so the profile's
    /// own configuration stays as it is.
    static func dshPatch(target: CodingAgentTarget) -> String {
        let context = target.contextLength ?? 1_048_576
        var lines: [String] = [
            "# Generated by Qwen4 Metal Studio. Passed to dsh with --patch.",
            "- id: llm-pi-ai",
            "  name: \"@deepseek-ai/dsh-llm-pi-ai\"",
            "  config:",
            "    providers:",
            "      \(providerID):",
            "        displayName: Qwen4 Metal Studio",
            "        apiKeyEnv: QWEN4_METAL_STUDIO_API_KEY",
            "        api: openai-completions",
            "        baseURL: \(Self.yamlString(target.endpoint.absoluteString))",
            "        models:",
        ]
        for model in target.models {
            lines.append("          - id: \(Self.yamlString(model.id))")
            lines.append("            name: \(Self.yamlString(model.id))")
            lines.append("            contextWindow: \(model.contextLength ?? context)")
        }
        lines += [
            "- id: agent-default-model",
            "  name: \"@deepseek-ai/dsh-agent-default-model\"",
            "  config:",
            "    provider: \(providerID)",
            "    model: \(Self.yamlString(target.model))",
            "",
        ]
        return lines.joined(separator: "\n")
    }

    private static func yamlString(_ value: String) -> String {
        "\"" + value.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\""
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
            let patchURL = outputDirectory.appendingPathComponent("dsh-studio.yml")
            try dshPatch(target: target).write(to: patchURL, atomically: true, encoding: .utf8)
            commandURL = outputDirectory.appendingPathComponent("launch-dsh.command")
            try Self.dshScript(executable: executable, patchPath: patchURL.path)
                .write(to: commandURL, atomically: true, encoding: .utf8)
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

    /// Prepares the files and opens the script, which Terminal runs with the
    /// user's login shell.
    static func launch(
        _ kind: CodingAgentKind,
        target: CodingAgentTarget,
        executable: URL?,
        workspace: NSWorkspace = .shared
    ) throws {
        let commandURL = try prepare(kind, target: target, executable: executable)
        _ = workspace.open(commandURL)
    }

    /// Paths here are chosen by Studio and contain no quotes, but they are
    /// quoted anyway.
    private static func shellPath(_ path: String) -> String {
        "'" + path.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    static func dshScript(executable: URL?, patchPath: String) -> String {
        let tool = executable.map { Self.shellPath($0.path) } ?? "dsh"
        return """
        #!/bin/bash
        # Generated by Qwen4 Metal Studio: start DSH on the local model.
        # Falls back to a PATH lookup in case the tool moved.
        TOOL=\(tool)
        [ -x "$TOOL" ] || TOOL="$(command -v \(CodingAgentKind.dsh.executableName))"
        export QWEN4_METAL_STUDIO_API_KEY="\(placeholderAPIKey)"
        # A configured proxy must not receive loopback traffic.
        if [ -n "$http_proxy$https_proxy$all_proxy$HTTP_PROXY$HTTPS_PROXY$ALL_PROXY" ]; then
          export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
          export no_proxy="$NO_PROXY"
        fi
        exec "$TOOL" --profile web --patch \(Self.shellPath(patchPath))

        """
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

    var errorDescription: String? {
        switch self {
        case .launchNotSupported(let kind): "Studio cannot launch \(kind.title) yet."
        case .engineNotRunning: "Start the engine first."
        }
    }
}
