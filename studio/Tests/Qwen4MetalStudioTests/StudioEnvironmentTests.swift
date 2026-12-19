import XCTest
@testable import Qwen4MetalStudio

final class StudioEnvironmentTests: XCTestCase {
    private var root: URL!
    private var engine: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("env-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        engine = root.appendingPathComponent("qwen4-metal4")
        try "#!/bin/sh\n".write(to: engine, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func version(_ major: Int, _ minor: Int = 0) -> OperatingSystemVersion {
        OperatingSystemVersion(majorVersion: major, minorVersion: minor, patchVersion: 0)
    }

    private var enoughMemory: UInt64 { 32 * 1_073_741_824 }

    func testSupportedMacProducesNoIssues() {
        let report = EnvironmentReport.evaluate(
            systemVersion: version(15), isAppleSilicon: true,
            enginePath: engine.path, physicalMemory: enoughMemory
        )
        XCTAssertEqual(report, .healthy)
    }

    func testNewerSystemIsAccepted() {
        let report = EnvironmentReport.evaluate(
            systemVersion: version(26, 4), isAppleSilicon: true,
            enginePath: engine.path, physicalMemory: enoughMemory
        )
        XCTAssertEqual(report.blockingIssues, [])
    }

    func testOldSystemAndIntelAreBlocking() {
        let old = EnvironmentReport.evaluate(
            systemVersion: version(14, 7), isAppleSilicon: true,
            enginePath: engine.path, physicalMemory: enoughMemory
        )
        XCTAssertEqual(old.blockingIssues, [.systemTooOld(current: "14.7")])

        let intel = EnvironmentReport.evaluate(
            systemVersion: version(15), isAppleSilicon: false,
            enginePath: engine.path, physicalMemory: enoughMemory
        )
        XCTAssertEqual(intel.blockingIssues, [.notAppleSilicon])
    }

    func testMissingEngineIsBlocking() {
        let report = EnvironmentReport.evaluate(
            systemVersion: version(15), isAppleSilicon: true,
            enginePath: root.appendingPathComponent("absent").path, physicalMemory: enoughMemory
        )
        XCTAssertEqual(report.blockingIssues, [.engineMissing])

        let none = EnvironmentReport.evaluate(
            systemVersion: version(15), isAppleSilicon: true,
            enginePath: nil, physicalMemory: enoughMemory
        )
        XCTAssertEqual(none.blockingIssues, [.engineMissing])
    }

    func testLowMemoryIsAWarningNotABlock() {
        let report = EnvironmentReport.evaluate(
            systemVersion: version(15), isAppleSilicon: true,
            enginePath: engine.path, physicalMemory: 16 * 1_073_741_824
        )
        XCTAssertEqual(report.blockingIssues, [])
        XCTAssertEqual(report.warnings, [.lowMemory(gigabytes: 16)])
    }

    func testInstallCommandsCoverOnlyWhatIsMissing() {
        XCTAssertEqual(DownloadToolStatus.bothMissing.installCommands.count, 2)
        XCTAssertEqual(DownloadToolStatus.modelScopeMissing.installCommands, ["python3 -m pip install --user -U modelscope"])
        XCTAssertEqual(DownloadToolStatus.huggingFaceMissing.installCommands,
                       ["python3 -m pip install --user -U 'huggingface_hub[cli]'"])
        XCTAssertEqual(DownloadToolStatus.ready.installCommands, [])
    }
}
