import XCTest
@testable import Qwen4MetalStudio

final class EngineCommandTests: XCTestCase {
    func testDefaultCommandIncludesRequiredFlagsAndStrictMathEnvironment() throws {
        let configuration = EngineConfiguration(
            enginePath: "/tmp/qwen4-metal4",
            modelPath: "~/models/Qwen4-35B-A3B-4bit",
            strictMath: true
        )

        let command = try EngineCommandBuilder.build(
            configuration: configuration,
            environment: ["PATH": "/usr/bin/bin"]
        )

        XCTAssertEqual(command.executableURL.path, "/tmp/qwen4-metal4")
        XCTAssertEqual(Array(command.arguments.prefix(2)), ["serve", "--model"])
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        XCTAssertEqual(try value(after: "--model", in: command.arguments), "\(home)/models/Qwen4-35B-A3B-4bit")
        XCTAssertEqual(try value(after: "--host", in: command.arguments), "127.0.0.1")
        XCTAssertEqual(try value(after: "--port", in: command.arguments), "8089")
        // The default context is Auto: the engine picks the model default.
        XCTAssertFalse(command.arguments.contains("--max-seq"))
        XCTAssertEqual(try value(after: "--kv-bits", in: command.arguments), "8")
        XCTAssertEqual(try value(after: "--dflash", in: command.arguments), "auto")
        XCTAssertEqual(try value(after: "--mtp", in: command.arguments), "auto")
        XCTAssertEqual(try value(after: "--ane-models", in: command.arguments), "auto")
        XCTAssertEqual(command.environment["PATH"], "/usr/bin/bin")
        XCTAssertEqual(command.environment["MOMETAL_STRICT_MATH"], "1")
    }

    func testCustomPathsAreExpandedAndPassedAsSeparateArguments() throws {
        var configuration = EngineConfiguration(
            enginePath: "/tmp/qwen4-metal4",
            modelPath: "~/models/Qwen4 Model",
            dflashMode: .custom,
            dflashPath: "~/models/DFlash Draft",
            mtpMode: .custom,
            mtpPath: "~/models/MTP Adapter",
            mtpDepth: 3,
            aneMode: .custom,
            anePath: "~/models/ANE Models",
            apiKey: "local-secret",
            modelName: "studio-model"
        )

        let command = try EngineCommandBuilder.build(configuration: configuration, environment: [:])

        let home = FileManager.default.homeDirectoryForCurrentUser.path
        XCTAssertEqual(try value(after: "--dflash", in: command.arguments), "\(home)/models/DFlash Draft")
        XCTAssertEqual(try value(after: "--mtp", in: command.arguments), "\(home)/models/MTP Adapter")
        XCTAssertEqual(try value(after: "--mtp-depth", in: command.arguments), "3")
        XCTAssertEqual(try value(after: "--ane-models", in: command.arguments), "\(home)/models/ANE Models")
        XCTAssertFalse(command.arguments.contains("--api-key"))
        XCTAssertEqual(command.environment["MOMETAL_API_KEY"], "local-secret")
        XCTAssertEqual(try value(after: "--model-name", in: command.arguments), "studio-model")
        XCTAssertFalse(command.arguments.contains("--dflash auto"))
        XCTAssertFalse(command.arguments.contains("local-secret extra"))

        configuration.dflashMode = .off
        configuration.mtpMode = .off
        configuration.aneMode = .off
        configuration.strictMath = false
        let disabled = try EngineCommandBuilder.build(configuration: configuration, environment: ["PATH": "/usr/bin", "MOMETAL_STRICT_MATH": "1"])
        XCTAssertTrue(disabled.arguments.contains("--no-dflash"))
        XCTAssertEqual(try value(after: "--mtp", in: disabled.arguments), "off")
        XCTAssertEqual(try value(after: "--ane-models", in: disabled.arguments), "off")
        // The engine enables strict math whenever the variable is present, so a disabled
        // toggle must remove it from the launch environment entirely.
        XCTAssertNil(disabled.environment["MOMETAL_STRICT_MATH"])
        XCTAssertFalse(disabled.commandLine.contains("MOMETAL_STRICT_MATH"))
    }

    func testExtendedServeFlagsArePassedToTheEngine() throws {
        var configuration = EngineConfiguration(
            enginePath: "/tmp/qwen4-metal4",
            loopMode: .auto,
            loopDepth: 4,
            pldEnabled: false,
            aneTag: "lut4",
            aneShare: false,
            sparseKVBudget: 8_192,
            cacheDir: "~/studio-cache",
            maxDiskCacheGB: 12,
            minCacheTokens: 2_048,
            corsOrigin: "*",
            keepWarm: false
        )

        let command = try EngineCommandBuilder.build(configuration: configuration, environment: [:])

        XCTAssertTrue(command.arguments.contains("--loop"))
        XCTAssertEqual(try value(after: "--loop-depth", in: command.arguments), "4")
        XCTAssertTrue(command.arguments.contains("--no-pld"))
        XCTAssertEqual(try value(after: "--ane-tag", in: command.arguments), "lut4")
        XCTAssertTrue(command.arguments.contains("--no-ane-share"))
        // Qwen4 ignores --sparse-kv-budget, so it is never passed.
        XCTAssertFalse(command.arguments.contains("--sparse-kv-budget"))
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        XCTAssertEqual(try value(after: "--cache-dir", in: command.arguments), "\(home)/studio-cache")
        XCTAssertEqual(try value(after: "--max-disk-cache-gb", in: command.arguments), "12")
        XCTAssertEqual(try value(after: "--min-cache-tokens", in: command.arguments), "2048")
        XCTAssertEqual(try value(after: "--cors-origin", in: command.arguments), "*")
        XCTAssertTrue(command.arguments.contains("--no-keep-warm"))

        // Off/default values must not inject flags the engine already treats as defaults.
        configuration.loopMode = .off
        configuration.pldEnabled = true
        configuration.aneTag = "auto"
        configuration.aneShare = true
        configuration.sparseKVBudget = 0
        configuration.keepWarm = true
        configuration.corsOrigin = ""
        configuration.maxDiskCacheGB = 6
        configuration.minCacheTokens = 1_024
        configuration.cacheDir = ""
        let minimal = try EngineCommandBuilder.build(configuration: configuration, environment: [:])
        XCTAssertFalse(minimal.arguments.contains("--loop"))
        XCTAssertFalse(minimal.arguments.contains("--loop-depth"))
        XCTAssertFalse(minimal.arguments.contains("--no-pld"))
        XCTAssertFalse(minimal.arguments.contains("--ane-tag"))
        XCTAssertFalse(minimal.arguments.contains("--no-ane-share"))
        XCTAssertFalse(minimal.arguments.contains("--sparse-kv-budget"))
        XCTAssertFalse(minimal.arguments.contains("--cache-dir"))
        XCTAssertFalse(minimal.arguments.contains("--cors-origin"))
        XCTAssertFalse(minimal.arguments.contains("--no-keep-warm"))
    }

    func testLoopCustomPathIsExpandedAndValidated() throws {
        var configuration = EngineConfiguration(
            enginePath: "/tmp/qwen4-metal4",
            loopMode: .custom,
            loopPath: "~/models/Loop Adapter"
        )
        let command = try EngineCommandBuilder.build(configuration: configuration, environment: [:])
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        XCTAssertEqual(try value(after: "--loop", in: command.arguments), "\(home)/models/Loop Adapter")

        configuration.loopPath = ""
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))
    }

    func testDecodingLegacyConfigurationAppliesNewFieldDefaults() throws {
        let legacyJSON = """
        {
          "enginePath": "/tmp/qwen4-metal4",
          "modelPath": "~/models/Qwen4-35B-A3B-4bit",
          "maxSequenceLength": 32768,
          "kvBits": 8,
          "dflashMode": "auto",
          "dflashPath": "",
          "mtpMode": "auto",
          "mtpPath": "",
          "mtpDepth": 0,
          "aneMode": "auto",
          "anePath": "",
          "strictMath": true,
          "port": 8089,
          "modelName": ""
        }
        """
        let data = try XCTUnwrap(legacyJSON.data(using: .utf8))
        let decoded = try JSONDecoder().decode(EngineConfiguration.self, from: data)
        XCTAssertEqual(decoded.loopMode, .off)
        XCTAssertTrue(decoded.pldEnabled)
        XCTAssertEqual(decoded.aneTag, "auto")
        XCTAssertTrue(decoded.aneShare)
        XCTAssertEqual(decoded.sparseKVBudget, 0)
        XCTAssertEqual(decoded.cacheDir, "")
        XCTAssertEqual(decoded.maxDiskCacheGB, 6)
        XCTAssertEqual(decoded.minCacheTokens, 1_024)
        XCTAssertEqual(decoded.corsOrigin, "")
        XCTAssertTrue(decoded.keepWarm)
    }

    func testCommandLineQuotesPathsWithSpacesAndQuotes() throws {
        let configuration = EngineConfiguration(
            enginePath: "/tmp/Engine Binaries/qwen4-metal4",
            modelPath: "~/models/Qwen's Model"
        )
        let command = try EngineCommandBuilder.build(configuration: configuration, environment: [:])
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        XCTAssertTrue(command.commandLine.contains("'/tmp/Engine Binaries/qwen4-metal4'"))
        XCTAssertTrue(command.commandLine.contains("'\(home)/models/Qwen'\\''s Model'"))
    }

    func testAPIKeyIsExcludedFromPersistedConfiguration() throws {
        var configuration = EngineConfiguration(enginePath: "/tmp/qwen4-metal4", apiKey: "local-secret")
        configuration.strictMath = true
        let data = try JSONEncoder().encode(configuration)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNil(json["apiKey"])
        XCTAssertNil(json["api_key"])
        let decoded = try JSONDecoder().decode(EngineConfiguration.self, from: data)
        XCTAssertEqual(decoded.apiKey, "")
        XCTAssertTrue(decoded.strictMath)
    }

    func testInvalidConfigurationThrows() {
        var configuration = EngineConfiguration(enginePath: "/tmp/qwen4-metal4")
        configuration.port = 0
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))

        configuration.port = 8089
        configuration.maxSequenceLength = -1
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))

        // Auto context leaves the window to the engine.
        configuration.maxSequenceLength = EngineConfiguration.autoContextLength
        XCTAssertNoThrow(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))
        XCTAssertEqual(
            try? EngineCommandBuilder.build(configuration: configuration, environment: [:]).arguments.contains("--max-seq"),
            false
        )

        configuration.maxSequenceLength = 32_768
        configuration.kvBits = 3
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))

        configuration.kvBits = 8
        configuration.dflashMode = .custom
        configuration.dflashPath = ""
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))
    }

    private func value(after flag: String, in arguments: [String]) throws -> String {
        let index = try XCTUnwrap(arguments.firstIndex(of: flag))
        return try XCTUnwrap(arguments.dropFirst(index + 1).first)
    }
}
