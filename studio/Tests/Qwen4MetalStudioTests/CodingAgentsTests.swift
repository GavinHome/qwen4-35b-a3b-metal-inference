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

    func testDSHScriptPassesThePatchAndPlaceholderKey() throws {
        let log = root.appendingPathComponent("dsh.log")
        let tool = try stubTool(named: "dsh", recordingTo: log)
        let script = try CodingAgentLauncher.prepare(.dsh, target: target, executable: tool, directory: root.appendingPathComponent("out"))
        XCTAssertEqual(try run(script, environment: [:]).status, 0)

        let recorded = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(recorded.contains("ARGS:--profile web --patch "))
        XCTAssertTrue(recorded.contains("QWEN4_METAL_STUDIO_API_KEY=local"))
    }

    func testDSHPatchAddsOneProviderAndTheDefaultModel() throws {
        let patch = CodingAgentLauncher.dshPatch(target: target)
        XCTAssertTrue(patch.contains("baseURL: \"http://127.0.0.1:8089/v1\""))
        XCTAssertTrue(patch.contains("apiKeyEnv: QWEN4_METAL_STUDIO_API_KEY"))
        XCTAssertTrue(patch.contains("id: \"Qwen4-35B-A3B-4bit\""))
        // A model without a reported window falls back to the engine's.
        XCTAssertTrue(patch.contains("contextWindow: 32768"))
        XCTAssertTrue(patch.contains("model: \"Qwen4-35B-A3B-4bit\""))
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
        let tool = try stubTool(named: "dsh", recordingTo: log)
        let script = try CodingAgentLauncher.prepare(.dsh, target: target, executable: tool, directory: root.appendingPathComponent("out"))
        _ = try run(script, environment: ["https_proxy": "http://proxy.local:8080", "NO_PROXY": "example.com"])

        let recorded = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(recorded.contains("NO_PROXY=127.0.0.1,localhost,::1,example.com"))
    }

    func testMissingToolFallsBackToPathLookup() throws {
        let script = CodingAgentLauncher.dshScript(executable: nil, patchPath: "/tmp/patch.yml")
        XCTAssertTrue(script.contains(#"[ -x "$TOOL" ] || TOOL="$(command -v dsh)""#))
    }

    func testPiCannotBeLaunched() {
        XCTAssertFalse(CodingAgentKind.pi.canLaunch)
        XCTAssertThrowsError(try CodingAgentLauncher.prepare(.pi, target: target, executable: nil, directory: root))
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
}
