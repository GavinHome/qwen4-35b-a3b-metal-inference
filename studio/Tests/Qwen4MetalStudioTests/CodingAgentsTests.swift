import XCTest
@testable import Qwen4MetalStudio

@MainActor
final class CodingAgentsTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("agents-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private var target: CodingAgentTarget {
        CodingAgentTarget(
            baseURL: URL(string: "http://127.0.0.1:8089")!,
            port: 8089,
            model: "Qwen4-35B-A3B-4bit",
            models: [
                EngineModel(id: "Qwen4-35B-A3B-4bit", object: "model", ownedBy: nil, created: nil, contextLength: 32768),
                EngineModel(id: "Qwen4-35B-A3B-Mixed-Q3MoE", object: "model", ownedBy: nil, created: nil, contextLength: nil),
            ],
            contextLength: 32768
        )
    }

    /// A stand-in for the real tool: records its environment and arguments.
    private func stubTool(named name: String, recordingTo log: URL) throws -> URL {
        let url = root.appendingPathComponent(name)
        try """
        #!/bin/bash
        printf '%s\\n' "ARGS:$*" >> \(log.path)
        env | grep -E '^(QWEN4_METAL_STUDIO_API_KEY|OPENCODE_CONFIG_CONTENT|NO_PROXY)=' >> \(log.path)
        """.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    private func run(_ script: URL, environment: [String: String]) throws -> (status: Int32, output: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [script.path]
        var environment = environment
        environment["PATH"] = "/usr/bin:/bin"
        process.environment = environment
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(decoding: data, as: UTF8.self))
    }



    func testOpenCodeScriptExportsAValidProviderConfig() throws {
        let log = root.appendingPathComponent("opencode.log")
        let tool = try stubTool(named: "opencode", recordingTo: log)
        let script = try CodingAgentLauncher.prepare(.opencode, target: target, executable: tool, directory: root.appendingPathComponent("out"))
        XCTAssertEqual(try run(script, environment: [:]).status, 0)

        let recorded = try String(contentsOf: log, encoding: .utf8)
        let jsonLine = try XCTUnwrap(recorded.split(separator: "\n").first { $0.hasPrefix("OPENCODE_CONFIG_CONTENT=") })
        let json = String(jsonLine.dropFirst("OPENCODE_CONFIG_CONTENT=".count))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        XCTAssertEqual(object["model"] as? String, "qwen4-metal-studio/Qwen4-35B-A3B-4bit")
        let provider = try XCTUnwrap((object["provider"] as? [String: Any])?["qwen4-metal-studio"] as? [String: Any])
        XCTAssertEqual((provider["options"] as? [String: Any])?["baseURL"] as? String, "http://127.0.0.1:8089/v1")
        XCTAssertEqual((provider["models"] as? [String: Any])?.count, 2)
    }

    func testProxyEnvironmentGetsLoopbackExempted() throws {
        let log = root.appendingPathComponent("proxy.log")
        let tool = try stubTool(named: "opencode", recordingTo: log)
        let script = try CodingAgentLauncher.prepare(.opencode, target: target, executable: tool, directory: root.appendingPathComponent("out"))
        _ = try run(script, environment: ["https_proxy": "http://proxy.local:8080", "NO_PROXY": "example.com"])

        let recorded = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(recorded.contains("NO_PROXY=127.0.0.1,localhost,::1,example.com"))
    }

    func testMissingToolFallsBackToPathLookup() throws {
        let script = CodingAgentLauncher.opencodeScript(executable: nil, configPath: "/tmp/opencode.json")
        XCTAssertTrue(script.contains(#"[ -x "$TOOL" ] || TOOL="$(command -v opencode)""#))
    }

    func testPiCannotBeLaunched() {
        XCTAssertFalse(CodingAgentKind.pi.canLaunch)
        XCTAssertThrowsError(try CodingAgentLauncher.prepare(.pi, target: target, executable: nil, directory: root))
        // DSH is the desktop app; there is no script to prepare for it.
        XCTAssertThrowsError(try CodingAgentLauncher.prepare(.dsh, target: target, executable: nil, directory: root))
        XCTAssertTrue(CodingAgentKind.pi.installCommands.isEmpty)
    }

    func testLocatorSearchesCommonDirectories() throws {
        let home = root.appendingPathComponent("home", isDirectory: true)
        let bin = home.appendingPathComponent(".bun/bin", isDirectory: true)
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let tool = try stubTool(named: "dsh", recordingTo: root.appendingPathComponent("locate.log"))
        try FileManager.default.copyItem(at: tool, to: bin.appendingPathComponent("dsh"))

        XCTAssertEqual(
            CodingAgentLocator.locate(.dsh, environment: [:], home: home),
            bin.appendingPathComponent("dsh")
        )
        XCTAssertNil(CodingAgentLocator.locate(.opencode, environment: [:], home: home))
    }

    func testTargetPrefersTheSelectedModel() {
        var configuration = EngineConfiguration(modelPath: "/x", modelName: "Qwen4-35B-A3B-Mixed-Q3MoE")
        let made = CodingAgentLauncher.makeTarget(configuration: configuration, models: target.models)
        XCTAssertEqual(made?.model, "Qwen4-35B-A3B-Mixed-Q3MoE")
        // No window reported for this model and context is Auto: unknown.
        XCTAssertNil(made?.contextLength)
        configuration.maxSequenceLength = 65_536
        XCTAssertEqual(CodingAgentLauncher.makeTarget(configuration: configuration, models: target.models)?.contextLength, 65_536)

        configuration.modelName = "unknown"
        XCTAssertEqual(CodingAgentLauncher.makeTarget(configuration: configuration, models: target.models)?.model, "Qwen4-35B-A3B-4bit")
        XCTAssertNil(CodingAgentLauncher.makeTarget(configuration: configuration, models: []))
    }

    // MARK: - DSH desktop profile

    private let desktopPatch = """
    # Your patch layer for this dsh profile, applied after every bundle layer:
    - id: ui-chat
      name: "@deepseek-ai/dsh-client-ui-chat"
      config:
        transcriptView: standard
    - id: llm-pi-ai
      name: "@deepseek-ai/dsh-llm-pi-ai"
      config:
        providers:
          omlx:
            displayName: oMLX
            apiKeyEnv: OMLX_API_KEY
            api: openai-completions
            baseURL: http://127.0.0.1:18000/v1
            models:
              - id: Qwen4-35B-A3B-oQ3e-mtp
                name: Qwen4-35B-A3B-oQ3e-mtp
                contextWindow: 64000
    - id: agent-default-model
      name: "@deepseek-ai/dsh-agent-default-model"
      config:
        provider: omlx
        model: Qwen4-35B-A3B-oQ3e-mtp
    """

    func testDesktopProviderIsAddedToAnEmptyFile() {
        let result = DSHDesktopConfig.upsert(in: "", target: target)
        XCTAssertTrue(result.hasPrefix("- id: llm-pi-ai\n"))
        XCTAssertTrue(result.contains("      \(DSHDesktopConfig.providerID):"))
        XCTAssertTrue(result.contains("        baseURL: \"http://127.0.0.1:8089/v1\""))
        // No credential store entry is needed: the header carries a placeholder.
        XCTAssertTrue(result.contains("          Authorization: Bearer local"))
        XCTAssertFalse(result.contains("apiKeyEnv: QWEN4_METAL_STUDIO"))
        XCTAssertTrue(result.hasSuffix("\n"))
    }

    func testDesktopProviderLeavesEverythingElseUntouched() throws {
        let result = DSHDesktopConfig.upsert(in: desktopPatch, target: target)
        let before = desktopPatch.split(separator: "\n").map(String.init)
        let after = result.split(separator: "\n").map(String.init)
        // Every original line is still there, in order.
        var remaining = after[...]
        for line in before {
            guard let found = remaining.firstIndex(of: line) else {
                XCTFail("original line was changed or removed: \(line)")
                return
            }
            remaining = remaining[(found + 1)...]
        }
        XCTAssertEqual(remaining.count, 0)
        // Placed inside the providers mapping, before the next entry.
        let providerStart = try XCTUnwrap(after.firstIndex { $0 == "      \(DSHDesktopConfig.providerID):" })
        XCTAssertEqual(after[providerStart - 1].trimmingCharacters(in: .whitespaces), "contextWindow: 64000")
        let nextEntry = try XCTUnwrap(after.firstIndex { $0 == "- id: agent-default-model" })
        XCTAssertEqual(after[nextEntry - 1].trimmingCharacters(in: .whitespaces), "contextWindow: 32768")
    }

    func testDesktopProviderIsRefreshedWhenAlreadyPresent() throws {
        let once = DSHDesktopConfig.upsert(in: desktopPatch, target: target)
        var changed = target
        changed.models = [EngineModel(id: "Other", object: nil, ownedBy: nil, created: nil, contextLength: nil)]
        let twice = DSHDesktopConfig.upsert(in: once, target: changed)

        XCTAssertEqual(twice.components(separatedBy: "\(DSHDesktopConfig.providerID):").count - 1, 1)
        XCTAssertTrue(twice.contains("            name: \"Other\""))
        XCTAssertFalse(twice.contains("\"Qwen4-35B-A3B-Mixed-Q3MoE\""))
        // One model fewer: three lines fewer (id, name, context window).
        XCTAssertEqual(once.split(separator: "\n").count - twice.split(separator: "\n").count, 3)
    }

    func testHandWrittenProviderForTheSameServerIsLeftAloneAndOursIsAdded() throws {
        let handWritten = """
        - id: llm-pi-ai
          name: "@deepseek-ai/dsh-llm-pi-ai"
          config:
            providers:
              qwen4-metal:
                displayName: My local Qwen
                apiKeyEnv: QWEN4_METAL_API_KEY
                api: openai-completions
                baseURL: http://127.0.0.1:8089/v1
                models:
                  - id: Old-model
                    name: Old-model
                    reasoningEfforts:
                      low: low
              another:
                displayName: Another
                api: openai-completions
                baseURL: http://example.invalid/v1
                models:
                  - id: X
                    name: X
        """
        let result = DSHDesktopConfig.upsert(in: handWritten, target: target)

        // Everything the user wrote is still there, line for line.
        for line in handWritten.split(separator: "\n").map(String.init) where !line.isEmpty {
            XCTAssertTrue(result.components(separatedBy: "\n").contains(line), line)
        }
        // Our own provider is added next to theirs, at the end of the list.
        let lines = result.split(separator: "\n").map(String.init)
        let ours = try XCTUnwrap(lines.firstIndex { $0 == "      \(DSHDesktopConfig.providerID):" })
        XCTAssertEqual(lines[ours - 1].trimmingCharacters(in: .whitespaces), "name: X")
        XCTAssertEqual(lines[ours + 1], "        displayName: Qwen4 Metal Studio")
        XCTAssertTrue(result.contains("          Authorization: Bearer local"))
    }

    func testProviderSectionIsCreatedWhenTheEntryHasNone() {
        let bare = """
        - id: llm-pi-ai
          name: "@deepseek-ai/dsh-llm-pi-ai"
        - id: other
          name: "@deepseek-ai/other"
        """
        let result = DSHDesktopConfig.upsert(in: bare, target: target)
        let lines = result.split(separator: "\n").map(String.init)
        // Key order inside a mapping does not matter to YAML.
        XCTAssertEqual(Array(lines.prefix(7)), [
            "- id: llm-pi-ai",
            "  config:",
            "    providers:",
            "      \(DSHDesktopConfig.providerID):",
            "        displayName: Qwen4 Metal Studio",
            "        api: openai-completions",
            "        baseURL: \"http://127.0.0.1:8089/v1\"",
        ])
        XCTAssertTrue(result.hasSuffix("\n- id: other\n  name: \"@deepseek-ai/other\""))
    }

    func testRegisterProviderWritesABackupNextToTheFile() throws {
        let url = root.appendingPathComponent("profiles/desktop/cordis.patch.yml")
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try desktopPatch.write(to: url, atomically: true, encoding: .utf8)

        try DSHDesktopConfig.registerProvider(target: target, url: url)

        let written = try String(contentsOf: url, encoding: .utf8)
        XCTAssertTrue(written.contains(DSHDesktopConfig.providerID))
        let backups = try FileManager.default.contentsOfDirectory(at: url.deletingLastPathComponent(), includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.contains("studio-backup-") }
        XCTAssertEqual(backups.count, 1)
        XCTAssertEqual(try String(contentsOf: backups[0], encoding: .utf8), desktopPatch)

        // A second registration with the same target changes nothing and
        // does not pile up backups.
        try DSHDesktopConfig.registerProvider(target: target, url: url)
        let again = try FileManager.default.contentsOfDirectory(at: url.deletingLastPathComponent(), includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.contains("studio-backup-") }
        XCTAssertEqual(again.count, 1)
    }

    func testPatchFileFollowsDSHHome() {
        let home = URL(fileURLWithPath: "/Users/example")
        XCTAssertEqual(
            DSHDesktopConfig.patchURL(environment: [:], home: home).path,
            "/Users/example/.dsh/profiles/desktop/cordis.patch.yml"
        )
        XCTAssertEqual(
            DSHDesktopConfig.patchURL(environment: ["DSH_HOME": "/Volumes/SSD/dsh"], home: home).path,
            "/Volumes/SSD/dsh/profiles/desktop/cordis.patch.yml"
        )
    }
}
