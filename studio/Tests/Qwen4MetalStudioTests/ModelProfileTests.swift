import XCTest
@testable import Qwen4MetalStudio

@MainActor
final class ModelProfileTests: XCTestCase {
    func testCaptureAndApplyRoundTrip() {
        let first = EngineConfiguration(
            enginePath: "/tmp/engine-a",
            modelPath: "~/models/Alpha",
            maxSequenceLength: 65_536,
            kvBits: 4,
            dflashMode: .custom,
            dflashPath: "/tmp/dflash-a",
            mtpMode: .custom,
            mtpPath: "/tmp/mtp-a",
            mtpDepth: 3,
            loopMode: .auto,
            loopPath: "/tmp/loop-a",
            loopDepth: 5,
            pldEnabled: false,
            aneMode: .custom,
            anePath: "/tmp/ane-a",
            aneTag: "lut4",
            aneShare: false,
            sparseKVBudget: 8_192,
            cacheDir: "~/cache",
            maxDiskCacheGB: 12,
            minCacheTokens: 2_048,
            corsOrigin: "*",
            keepWarm: false,
            strictMath: false,
            port: 9_001,
            modelName: "Alpha"
        )

        let profile = ModelLaunchProfile(from: first)

        var second = EngineConfiguration(
            enginePath: "/tmp/engine-b",
            modelPath: "/tmp/other-model",
            maxSequenceLength: 32_768,
            kvBits: 16,
            dflashMode: .off,
            dflashPath: "",
            mtpMode: .off,
            mtpPath: "",
            mtpDepth: 0,
            loopMode: .off,
            loopPath: "",
            loopDepth: 0,
            pldEnabled: true,
            aneMode: .off,
            anePath: "",
            aneTag: "auto",
            aneShare: true,
            sparseKVBudget: 0,
            cacheDir: "/var/cache-b",
            maxDiskCacheGB: 3,
            minCacheTokens: 512,
            corsOrigin: "http://localhost:3000",
            keepWarm: true,
            strictMath: true,
            port: 7_000,
            modelName: "Beta"
        )

        profile.applying(to: &second)

        // Every model-level field adopts the remembered profile.
        XCTAssertEqual(second.maxSequenceLength, 65_536)
        XCTAssertEqual(second.kvBits, 4)
        XCTAssertEqual(second.dflashMode, .custom)
        XCTAssertEqual(second.dflashPath, "/tmp/dflash-a")
        XCTAssertEqual(second.mtpMode, .custom)
        XCTAssertEqual(second.mtpPath, "/tmp/mtp-a")
        XCTAssertEqual(second.mtpDepth, 3)
        XCTAssertEqual(second.loopMode, .auto)
        XCTAssertEqual(second.loopPath, "/tmp/loop-a")
        XCTAssertEqual(second.loopDepth, 5)
        XCTAssertFalse(second.pldEnabled)
        XCTAssertEqual(second.aneMode, .custom)
        XCTAssertEqual(second.anePath, "/tmp/ane-a")
        XCTAssertEqual(second.aneTag, "lut4")
        XCTAssertFalse(second.aneShare)
        XCTAssertEqual(second.sparseKVBudget, 8_192)

        // System-level fields and model identity are untouched.
        XCTAssertEqual(second.port, 7_000)
        XCTAssertEqual(second.corsOrigin, "http://localhost:3000")
        XCTAssertTrue(second.keepWarm)
        XCTAssertTrue(second.strictMath)
        XCTAssertEqual(second.cacheDir, "/var/cache-b")
        XCTAssertEqual(second.enginePath, "/tmp/engine-b")
        XCTAssertEqual(second.maxDiskCacheGB, 3)
        XCTAssertEqual(second.minCacheTokens, 512)
        XCTAssertEqual(second.modelPath, "/tmp/other-model")
        XCTAssertEqual(second.modelName, "Beta")
    }

    func testStorePersistsAcrossInstances() {
        let suiteName = "test.modelprofiles"
        UserDefaults().removePersistentDomain(forName: suiteName)
        defer { UserDefaults().removePersistentDomain(forName: suiteName) }

        let store = ModelProfileStore(defaults: UserDefaults(suiteName: suiteName)!)

        let source = EngineConfiguration(
            modelPath: "~/models/X",
            maxSequenceLength: 65_536,
            kvBits: 4,
            dflashMode: .custom,
            dflashPath: "/tmp/dflash-a",
            mtpDepth: 3,
            loopMode: .auto,
            pldEnabled: false,
            aneMode: .custom,
            anePath: "/tmp/ane-a",
            aneTag: "lut4",
            aneShare: false,
            sparseKVBudget: 8_192,
            modelName: "X"
        )

        let profile = ModelLaunchProfile(from: source)
        let key = "~/models/X"
        store.save(profile, for: key)
        XCTAssertEqual(store.knownModelCount, 1)
        XCTAssertNil(store.profile(for: "/tmp/unknown"))

        let reloaded = ModelProfileStore(defaults: UserDefaults(suiteName: suiteName)!)
        let restored = reloaded.profile(for: key)
        XCTAssertNotNil(restored)
        XCTAssertEqual(restored, profile)
        XCTAssertEqual(restored?.maxSequenceLength, 65_536)
        XCTAssertEqual(restored?.kvBits, 4)
        XCTAssertEqual(restored?.dflashMode, .custom)
        XCTAssertEqual(restored?.dflashPath, "/tmp/dflash-a")
        XCTAssertEqual(restored?.mtpMode, .auto)
        XCTAssertEqual(restored?.mtpPath, "")
        XCTAssertEqual(restored?.mtpDepth, 3)
        XCTAssertEqual(restored?.loopMode, .auto)
        XCTAssertFalse(restored?.pldEnabled ?? true)
        XCTAssertEqual(restored?.aneMode, .custom)
        XCTAssertEqual(restored?.anePath, "/tmp/ane-a")
        XCTAssertEqual(restored?.aneTag, "lut4")
        XCTAssertFalse(restored?.aneShare ?? true)
        XCTAssertEqual(restored?.sparseKVBudget, 8_192)

        reloaded.removeProfile(for: key)
        XCTAssertNil(reloaded.profile(for: key))
        XCTAssertEqual(reloaded.knownModelCount, 0)

        let third = ModelProfileStore(defaults: UserDefaults(suiteName: suiteName)!)
        XCTAssertNil(third.profile(for: key))
        XCTAssertEqual(third.knownModelCount, 0)
    }
}
