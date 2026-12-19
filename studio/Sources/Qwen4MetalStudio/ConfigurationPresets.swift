import Foundation

enum SpeculationMode: String, Codable, CaseIterable, Identifiable, Hashable, Sendable {
    case auto
    case off
    case custom

    var id: Self { self }

    var title: String {
        switch self {
        case .auto: "Auto"
        case .off: "Off"
        case .custom: "Custom folder"
        }
    }

    var cliValue: String {
        switch self {
        case .auto: "auto"
        case .off: "off"
        case .custom: "custom"
        }
    }
}

enum ANEMode: String, Codable, CaseIterable, Identifiable, Hashable, Sendable {
    case auto
    case off
    case custom

    var id: Self { self }

    var title: String {
        switch self {
        case .auto: "Auto"
        case .off: "GPU only"
        case .custom: "Custom folder"
        }
    }
}

struct EngineConfiguration: Codable, Hashable, Sendable {
    var enginePath: String
    var modelPath: String
    /// Context window in tokens; `0` is Auto and leaves the choice to the
    /// engine (its model default, 1M for Qwen4 with lazily grown KV).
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
    var cacheDir: String
    var maxDiskCacheGB: Int
    var minCacheTokens: Int
    var corsOrigin: String
    var keepWarm: Bool
    var strictMath: Bool
    var port: Int
    var apiKey: String
    var modelName: String

    /// Sentinel for "let the engine decide".
    static let autoContextLength = 0

    init(
        enginePath: String = EngineLocator.defaultEnginePath(),
        // Follows the default Models folder rather than a typed-in path.
        modelPath: String = EngineLocator.abbreviatingHome(
            ModelLibrary.defaultDirectory.appendingPathComponent("Qwen4-35B-A3B-4bit").path
        ),
        maxSequenceLength: Int = EngineConfiguration.autoContextLength,
        kvBits: Int = 8,
        dflashMode: SpeculationMode = .auto,
        dflashPath: String = "",
        mtpMode: SpeculationMode = .auto,
        mtpPath: String = "",
        mtpDepth: Int = 0,
        loopMode: SpeculationMode = .off,
        loopPath: String = "",
        loopDepth: Int = 0,
        pldEnabled: Bool = true,
        aneMode: ANEMode = .auto,
        anePath: String = "",
        aneTag: String = "auto",
        aneShare: Bool = true,
        sparseKVBudget: Int = 0,
        cacheDir: String = "",
        maxDiskCacheGB: Int = 6,
        minCacheTokens: Int = 1_024,
        corsOrigin: String = "",
        keepWarm: Bool = true,
        strictMath: Bool = true,
        port: Int = 8_089,
        apiKey: String = "",
        modelName: String = ""
    ) {
        self.enginePath = enginePath
        self.modelPath = modelPath
        self.maxSequenceLength = maxSequenceLength
        self.kvBits = kvBits
        self.dflashMode = dflashMode
        self.dflashPath = dflashPath
        self.mtpMode = mtpMode
        self.mtpPath = mtpPath
        self.mtpDepth = mtpDepth
        self.loopMode = loopMode
        self.loopPath = loopPath
        self.loopDepth = loopDepth
        self.pldEnabled = pldEnabled
        self.aneMode = aneMode
        self.anePath = anePath
        self.aneTag = aneTag
        self.aneShare = aneShare
        self.sparseKVBudget = sparseKVBudget
        self.cacheDir = cacheDir
        self.maxDiskCacheGB = maxDiskCacheGB
        self.minCacheTokens = minCacheTokens
        self.corsOrigin = corsOrigin
        self.keepWarm = keepWarm
        self.strictMath = strictMath
        self.port = port
        self.apiKey = apiKey
        self.modelName = modelName
    }

    private enum CodingKeys: String, CodingKey {
        case enginePath, modelPath, maxSequenceLength, kvBits
        case dflashMode, dflashPath, mtpMode, mtpPath, mtpDepth
        case loopMode, loopPath, loopDepth, pldEnabled
        case aneMode, anePath, aneTag, aneShare
        case sparseKVBudget, cacheDir, maxDiskCacheGB, minCacheTokens
        case corsOrigin, keepWarm, strictMath, port, modelName
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = EngineConfiguration()

        enginePath = Self.decode(container, .enginePath, default: defaults.enginePath)
        modelPath = Self.decode(container, .modelPath, default: defaults.modelPath)
        maxSequenceLength = Self.decode(container, .maxSequenceLength, default: defaults.maxSequenceLength)
        kvBits = Self.decode(container, .kvBits, default: defaults.kvBits)
        dflashMode = Self.decode(container, .dflashMode, default: defaults.dflashMode)
        dflashPath = Self.decode(container, .dflashPath, default: defaults.dflashPath)
        mtpMode = Self.decode(container, .mtpMode, default: defaults.mtpMode)
        mtpPath = Self.decode(container, .mtpPath, default: defaults.mtpPath)
        mtpDepth = Self.decode(container, .mtpDepth, default: defaults.mtpDepth)
        loopMode = Self.decode(container, .loopMode, default: defaults.loopMode)
        loopPath = Self.decode(container, .loopPath, default: defaults.loopPath)
        loopDepth = Self.decode(container, .loopDepth, default: defaults.loopDepth)
        pldEnabled = Self.decode(container, .pldEnabled, default: defaults.pldEnabled)
        aneMode = Self.decode(container, .aneMode, default: defaults.aneMode)
        anePath = Self.decode(container, .anePath, default: defaults.anePath)
        aneTag = Self.decode(container, .aneTag, default: defaults.aneTag)
        aneShare = Self.decode(container, .aneShare, default: defaults.aneShare)
        sparseKVBudget = Self.decode(container, .sparseKVBudget, default: defaults.sparseKVBudget)
        cacheDir = Self.decode(container, .cacheDir, default: defaults.cacheDir)
        maxDiskCacheGB = Self.decode(container, .maxDiskCacheGB, default: defaults.maxDiskCacheGB)
        minCacheTokens = Self.decode(container, .minCacheTokens, default: defaults.minCacheTokens)
        corsOrigin = Self.decode(container, .corsOrigin, default: defaults.corsOrigin)
        keepWarm = Self.decode(container, .keepWarm, default: defaults.keepWarm)
        strictMath = Self.decode(container, .strictMath, default: defaults.strictMath)
        port = Self.decode(container, .port, default: defaults.port)
        apiKey = ""
        modelName = Self.decode(container, .modelName, default: defaults.modelName)
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(enginePath, forKey: .enginePath)
        try container.encode(modelPath, forKey: .modelPath)
        try container.encode(maxSequenceLength, forKey: .maxSequenceLength)
        try container.encode(kvBits, forKey: .kvBits)
        try container.encode(dflashMode, forKey: .dflashMode)
        try container.encode(dflashPath, forKey: .dflashPath)
        try container.encode(mtpMode, forKey: .mtpMode)
        try container.encode(mtpPath, forKey: .mtpPath)
        try container.encode(mtpDepth, forKey: .mtpDepth)
        try container.encode(loopMode, forKey: .loopMode)
        try container.encode(loopPath, forKey: .loopPath)
        try container.encode(loopDepth, forKey: .loopDepth)
        try container.encode(pldEnabled, forKey: .pldEnabled)
        try container.encode(aneMode, forKey: .aneMode)
        try container.encode(anePath, forKey: .anePath)
        try container.encode(aneTag, forKey: .aneTag)
        try container.encode(aneShare, forKey: .aneShare)
        try container.encode(sparseKVBudget, forKey: .sparseKVBudget)
        try container.encode(cacheDir, forKey: .cacheDir)
        try container.encode(maxDiskCacheGB, forKey: .maxDiskCacheGB)
        try container.encode(minCacheTokens, forKey: .minCacheTokens)
        try container.encode(corsOrigin, forKey: .corsOrigin)
        try container.encode(keepWarm, forKey: .keepWarm)
        try container.encode(strictMath, forKey: .strictMath)
        try container.encode(port, forKey: .port)
        try container.encode(modelName, forKey: .modelName)
    }

    private static func decode<T: Decodable>(
        _ container: KeyedDecodingContainer<CodingKeys>,
        _ key: CodingKeys,
        default fallback: T
    ) -> T {
        (try? container.decodeIfPresent(T.self, forKey: key)) ?? fallback
    }

    var expandedModelPath: String {
        EngineLocator.expandedPath(modelPath)
    }

    var displayModelName: String {
        if !modelName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return modelName
        }
        guard !modelPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return "" }
        return EngineLocator.expandedURL(modelPath).lastPathComponent
    }

    var baseURL: URL {
        URL(string: "http://127.0.0.1:\(port)")!
    }
}

enum EnginePreset: String, CaseIterable, Identifiable, Hashable, Sendable {
    case balanced
    case longContext
    case gpuOnly
    case precision

    var id: Self { self }

    var title: String {
        switch self {
        case .balanced: "Balanced"
        case .longContext: "Long context"
        case .gpuOnly: "GPU only"
        case .precision: "Precision"
        }
    }

    var subtitle: String {
        switch self {
        case .balanced: "DFlash 2, ANE auto, KV8"
        case .longContext: "128K context with KV4"
        case .gpuOnly: "Disable ANE prefill"
        case .precision: "KV16 and strict math"
        }
    }

    func applying(to configuration: EngineConfiguration) -> EngineConfiguration {
        var result = configuration
        switch self {
        case .balanced:
            result.maxSequenceLength = 32_768
            result.kvBits = 8
            result.dflashMode = .auto
            result.mtpMode = .auto
            result.mtpDepth = 0
            result.aneMode = .auto
            result.strictMath = true
        case .longContext:
            result.maxSequenceLength = 131_072
            result.kvBits = 4
            result.dflashMode = .auto
            result.mtpMode = .auto
            result.mtpDepth = 0
            result.aneMode = .auto
            result.strictMath = true
        case .gpuOnly:
            result.maxSequenceLength = 32_768
            result.kvBits = 8
            result.dflashMode = .auto
            result.mtpMode = .auto
            result.mtpDepth = 0
            result.aneMode = .off
            result.strictMath = true
        case .precision:
            result.maxSequenceLength = 32_768
            result.kvBits = 16
            result.dflashMode = .auto
            result.mtpMode = .auto
            result.mtpDepth = 0
            result.aneMode = .off
            result.strictMath = true
        }
        return result
    }
}

@MainActor
final class ConfigurationStore {
    static let suiteName = "com.qwen4metal.studio"
    private static let configurationKey = "engine.configuration.v1"

    private let defaults: UserDefaults
    private let keychain: APIKeyStore

    init(defaults: UserDefaults? = nil, keychain: APIKeyStore = APIKeyStore()) {
        self.defaults = defaults ?? UserDefaults(suiteName: Self.suiteName) ?? .standard
        self.keychain = keychain
    }

    func load() -> EngineConfiguration {
        guard let data = defaults.data(forKey: Self.configurationKey),
              var configuration = try? JSONDecoder().decode(EngineConfiguration.self, from: data) else {
            var configuration = EngineConfiguration()
            configuration.apiKey = keychain.read()
            return configuration
        }
        configuration.apiKey = keychain.read()
        return configuration
    }

    func save(_ configuration: EngineConfiguration) {
        guard let data = try? JSONEncoder().encode(configuration) else { return }
        defaults.set(data, forKey: Self.configurationKey)
        try? keychain.write(configuration.apiKey)
    }

    func reset() {
        defaults.removeObject(forKey: Self.configurationKey)
        try? keychain.clear()
    }
}

enum EngineLocator {
    static func defaultEnginePath() -> String {
        discoveredPath()?.path ?? "~/qwen4-metal4"
    }

    static func discoveredPath(
        fileManager: FileManager = .default,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        bundle: Bundle = .main
    ) -> URL? {
        var candidates: [URL] = []

        if let override = environment["QWEN4_METAL_ENGINE"], !override.isEmpty {
            candidates.append(expandedURL(override))
        }

        // The packaged app ships the engine inside its own bundle.
        let contents = bundle.bundleURL.appendingPathComponent("Contents", isDirectory: true)
        candidates.append(contents.appendingPathComponent("Resources/engine/qwen4-metal4"))
        candidates.append(contents.appendingPathComponent("MacOS/qwen4-metal4"))

        // Ad-hoc builds can place the engine beside the .app.
        candidates.append(bundle.bundleURL.deletingLastPathComponent().appendingPathComponent("qwen4-metal4"))

        // Development checkout: studio/Sources/Qwen4MetalStudio -> repository root.
        let sourceFile = URL(fileURLWithPath: #filePath)
        let repositoryRoot = sourceFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        candidates.append(repositoryRoot.appendingPathComponent("metal4_engine/build/qwen4-metal4"))
        candidates.append(repositoryRoot.appendingPathComponent("metal4_engine/build/mometal"))

        let home = fileManager.homeDirectoryForCurrentUser
        candidates.append(home.appendingPathComponent("qwen4-metal4"))
        candidates.append(URL(fileURLWithPath: "/usr/local/bin/qwen4-metal4"))

        return candidates.first { fileManager.isExecutableFile(atPath: $0.path) }
    }

    static func expandedPath(_ path: String) -> String {
        expandedURL(path).path
    }

    /// Replaces the current user's home prefix with "~" for display, so the
    /// user name never appears in the interface.
    static func abbreviatingHome(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        if path == home { return "~" }
        if path.hasPrefix(home + "/") { return "~" + path.dropFirst(home.count) }
        return path
    }

    static func expandedURL(_ path: String, homeDirectory: URL? = nil) -> URL {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return URL(fileURLWithPath: "") }
        if trimmed == "~" {
            return homeDirectory ?? FileManager.default.homeDirectoryForCurrentUser
        }
        if trimmed.hasPrefix("~/") {
            let home = homeDirectory ?? FileManager.default.homeDirectoryForCurrentUser
            return home.appendingPathComponent(String(trimmed.dropFirst(2))).standardizedFileURL
        }
        return URL(fileURLWithPath: trimmed).standardizedFileURL
    }
}
