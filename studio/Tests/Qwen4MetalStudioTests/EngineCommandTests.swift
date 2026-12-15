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
        XCTAssertEqual(try value(after: "--max-seq", in: command.arguments), "32768")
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
        let disabled = try EngineCommandBuilder.build(configuration: configuration, environment: [:])
        XCTAssertTrue(disabled.arguments.contains("--no-dflash"))
        XCTAssertEqual(try value(after: "--mtp", in: disabled.arguments), "off")
        XCTAssertEqual(try value(after: "--ane-models", in: disabled.arguments), "off")
        XCTAssertEqual(disabled.environment["MOMETAL_STRICT_MATH"], "0")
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
        configuration.maxSequenceLength = 0
        XCTAssertThrowsError(try EngineCommandBuilder.build(configuration: configuration, environment: [:]))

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
