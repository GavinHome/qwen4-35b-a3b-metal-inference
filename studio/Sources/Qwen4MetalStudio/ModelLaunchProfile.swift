import Foundation

/// Model-level launch settings remembered per model folder. System-level
/// fields (engine path, port, cache, API surface) stay global and are
/// never captured here.
struct ModelLaunchProfile: Codable, Hashable, Sendable {
    var maxSequenceLength: Int
    var kvBits: Int
    var dflashMode: SpeculationMode
    var dflashPath: String
    var mtpMode: SpeculationMode
    var mtpPath: String
    var mtpDepth: Int
    var loopMode: SpeculationMode
    var loopPath: String
    var loopDepth: Int
    var pldEnabled: Bool
    var aneMode: ANEMode
    var anePath: String
    var aneTag: String
    var aneShare: Bool
    var sparseKVBudget: Int

    /// Copies the model-level fields from a configuration, ignoring
    /// modelPath/modelName and all system-level fields.
    init(from configuration: EngineConfiguration) {
        self.maxSequenceLength = configuration.maxSequenceLength
        self.kvBits = configuration.kvBits
        self.dflashMode = configuration.dflashMode
        self.dflashPath = configuration.dflashPath
        self.mtpMode = configuration.mtpMode
        self.mtpPath = configuration.mtpPath
        self.mtpDepth = configuration.mtpDepth
        self.loopMode = configuration.loopMode
        self.loopPath = configuration.loopPath
        self.loopDepth = configuration.loopDepth
        self.pldEnabled = configuration.pldEnabled
        self.aneMode = configuration.aneMode
        self.anePath = configuration.anePath
        self.aneTag = configuration.aneTag
        self.aneShare = configuration.aneShare
        self.sparseKVBudget = configuration.sparseKVBudget
    }

    /// Overwrites only the model-level fields of the given configuration;
    /// modelPath, modelName, and system-level fields are never touched.
    func applying(to configuration: inout EngineConfiguration) {
        configuration.maxSequenceLength = maxSequenceLength
        configuration.kvBits = kvBits
        configuration.dflashMode = dflashMode
        configuration.dflashPath = dflashPath
        configuration.mtpMode = mtpMode
        configuration.mtpPath = mtpPath
        configuration.mtpDepth = mtpDepth
        configuration.loopMode = loopMode
        configuration.loopPath = loopPath
        configuration.loopDepth = loopDepth
        configuration.pldEnabled = pldEnabled
        configuration.aneMode = aneMode
        configuration.anePath = anePath
        configuration.aneTag = aneTag
        configuration.aneShare = aneShare
        configuration.sparseKVBudget = sparseKVBudget
    }
}

/// Persists per-model launch profiles keyed by expanded model folder path.
@MainActor
final class ModelProfileStore {
    static let storageKey = "app.modelProfiles.v1"

    private let defaults: UserDefaults
    private var profiles: [String: ModelLaunchProfile] = [:]

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.storageKey),
           let decoded = try? JSONDecoder().decode([String: ModelLaunchProfile].self, from: data) {
            profiles = decoded
        }
    }

    func profile(for expandedModelPath: String) -> ModelLaunchProfile? {
        profiles[expandedModelPath]
    }

    func save(_ profile: ModelLaunchProfile, for expandedModelPath: String) {
        profiles[expandedModelPath] = profile
        persist()
    }

    func removeProfile(for expandedModelPath: String) {
        profiles.removeValue(forKey: expandedModelPath)
        persist()
    }

    var knownModelCount: Int {
        profiles.count
    }

    private func persist() {
        guard let data = try? JSONEncoder().encode(profiles) else { return }
        defaults.set(data, forKey: Self.storageKey)
    }
}
