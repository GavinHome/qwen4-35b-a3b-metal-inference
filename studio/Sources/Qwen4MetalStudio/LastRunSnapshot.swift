import Foundation

/// Point-in-time copy of the engine payloads captured while the engine was
/// running, so the Dashboard can keep showing the last run's values after
/// the engine stops.
/// Equatable (not Hashable) because the engine payload types only conform
/// to Equatable.
struct LastRunSnapshot: Codable, Equatable, Sendable {
    var capturedAt: Date
    var health: HealthResponse?
    var status: EngineStatusResponse?
    var stats: EngineStatsResponse?
}

/// Persists the most recent engine snapshot in UserDefaults under a single
/// storage key. Corrupt or unreadable data is tolerated as "no snapshot".
@MainActor
final class LastRunSnapshotStore {
    static let storageKey = "app.lastrun.snapshot.v1"

    private let defaults: UserDefaults
    private(set) var snapshot: LastRunSnapshot?

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.storageKey),
           let decoded = try? JSONDecoder().decode(LastRunSnapshot.self, from: data) {
            snapshot = decoded
        }
    }

    /// Persists a new snapshot; ignores calls with a nil health (nothing
    /// worth recording).
    func record(health: HealthResponse?, status: EngineStatusResponse?, stats: EngineStatsResponse?) {
        guard let health else { return }
        snapshot = LastRunSnapshot(capturedAt: Date(), health: health, status: status, stats: stats)
        persist()
    }

    func clear() {
        snapshot = nil
        defaults.removeObject(forKey: Self.storageKey)
    }

    private func persist() {
        guard let snapshot, let data = try? JSONEncoder().encode(snapshot) else { return }
        defaults.set(data, forKey: Self.storageKey)
    }
}
