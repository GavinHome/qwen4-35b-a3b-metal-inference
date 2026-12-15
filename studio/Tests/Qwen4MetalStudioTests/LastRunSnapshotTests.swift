import XCTest
@testable import Qwen4MetalStudio

@MainActor
final class LastRunSnapshotTests: XCTestCase {
    func testRecordPersistsAcrossInstances() throws {
        let suiteName = "test.lastrun"
        UserDefaults().removePersistentDomain(forName: suiteName)
        defer { UserDefaults().removePersistentDomain(forName: suiteName) }

        let store = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        XCTAssertNil(store.snapshot)

        let before = Date()
        let health = HealthResponse(
            status: "ok",
            arch: "qwen4",
            model: "qwen4-35b-a3b",
            position: 12_345,
            loaded: true,
            uptimeSeconds: 42
        )
        var status = EngineStatusResponse()
        status.status = "ok"
        status.uptimeSeconds = 42
        status.cachedPosition = 12_345
        var stats = EngineStatsResponse()
        stats.window = "60s"
        stats.uptimeSeconds = 42

        store.record(health: health, status: status, stats: stats)

        let snapshot = try XCTUnwrap(store.snapshot)
        XCTAssertEqual(snapshot.health, health)
        XCTAssertEqual(snapshot.status, status)
        XCTAssertEqual(snapshot.stats, stats)
        XCTAssertGreaterThanOrEqual(snapshot.capturedAt, before.addingTimeInterval(-1))
        XCTAssertLessThanOrEqual(snapshot.capturedAt.timeIntervalSinceNow, 1)

        let reloaded = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        let restored = try XCTUnwrap(reloaded.snapshot)
        XCTAssertEqual(restored, snapshot)
        XCTAssertLessThan(abs(restored.capturedAt.timeIntervalSince(snapshot.capturedAt)), 1)
        XCTAssertEqual(restored.health?.status, "ok")
        XCTAssertEqual(restored.health?.arch, "qwen4")
        XCTAssertEqual(restored.health?.model, "qwen4-35b-a3b")
        XCTAssertEqual(restored.health?.position, 12_345)
        XCTAssertEqual(restored.status?.cachedPosition, 12_345)
        XCTAssertEqual(restored.stats?.window, "60s")
    }

    func testRecordIgnoresNilHealth() {
        let suiteName = "test.lastrun"
        UserDefaults().removePersistentDomain(forName: suiteName)
        defer { UserDefaults().removePersistentDomain(forName: suiteName) }

        let store = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        store.record(health: nil, status: EngineStatusResponse(), stats: EngineStatsResponse())
        XCTAssertNil(store.snapshot)

        let reloaded = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        XCTAssertNil(reloaded.snapshot)
    }

    func testClearRemovesSnapshot() {
        let suiteName = "test.lastrun"
        UserDefaults().removePersistentDomain(forName: suiteName)
        defer { UserDefaults().removePersistentDomain(forName: suiteName) }

        let store = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        let health = HealthResponse(
            status: "ok",
            arch: nil,
            model: nil,
            position: nil,
            loaded: nil,
            uptimeSeconds: nil
        )
        store.record(health: health, status: nil, stats: nil)
        XCTAssertNotNil(store.snapshot)

        store.clear()
        XCTAssertNil(store.snapshot)

        let reloaded = LastRunSnapshotStore(defaults: UserDefaults(suiteName: suiteName)!)
        XCTAssertNil(reloaded.snapshot)
    }
}
