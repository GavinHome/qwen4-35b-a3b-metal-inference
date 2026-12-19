import XCTest
@testable import Qwen4MetalStudio

final class EngineLocatorTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("locator-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    /// Builds a minimal `.app` whose bundle contains an executable at
    /// `Contents/Resources/engine/qwen4-metal4`.
    private func makeApp(name: String, withEngine: Bool = true) throws -> Bundle {
        let app = root.appendingPathComponent(name, isDirectory: true)
        let contents = app.appendingPathComponent("Contents", isDirectory: true)
        try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
        let info: [String: Any] = ["CFBundleIdentifier": "com.example.\(name)", "CFBundleExecutable": name]
        try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            .write(to: contents.appendingPathComponent("Info.plist"))
        if withEngine {
            let engine = contents.appendingPathComponent("Resources/engine/qwen4-metal4")
            try FileManager.default.createDirectory(at: engine.deletingLastPathComponent(), withIntermediateDirectories: true)
            try "#!/bin/sh\n".write(to: engine, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)
        }
        return try XCTUnwrap(Bundle(url: app))
    }

    func testPackagedEngineInsideTheBundleIsFound() throws {
        let app = try makeApp(name: "Packaged")
        let found = EngineLocator.discoveredPath(environment: [:], bundle: app)
        XCTAssertEqual(found, app.bundleURL.appendingPathComponent("Contents/Resources/engine/qwen4-metal4"))
    }

    func testEnvironmentOverrideWinsOverTheBundledEngine() throws {
        let app = try makeApp(name: "Override")
        let custom = root.appendingPathComponent("custom-engine")
        try "#!/bin/sh\n".write(to: custom, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: custom.path)
        let found = EngineLocator.discoveredPath(environment: ["QWEN4_METAL_ENGINE": custom.path], bundle: app)
        XCTAssertEqual(found, custom.standardizedFileURL)
    }

    func testBundleWithoutEngineFallsThroughToLaterCandidates() throws {
        let app = try makeApp(name: "Bare", withEngine: false)
        // No override, nothing in the bundle or beside it: the development
        // checkout is not present in the test process' bundle either.
        let found = EngineLocator.discoveredPath(environment: [:], bundle: app)
        let bundled = app.bundleURL.appendingPathComponent("Contents/Resources/engine/qwen4-metal4")
        XCTAssertNotEqual(found, bundled)
    }
}
