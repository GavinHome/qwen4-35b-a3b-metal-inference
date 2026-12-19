import Combine
import Foundation

enum LocalModelKind: String, Codable, CaseIterable, Identifiable, Hashable, Sendable {
    case qwen4
    case dflash2
    case mtp
    case other

    var id: Self { self }

    var title: String {
        switch self {
        case .qwen4: "Qwen4"
        case .dflash2: "DFlash 2"
        case .mtp: "MTP"
        case .other: "Other"
        }
    }

    var symbolName: String {
        switch self {
        case .qwen4: "cube.fill"
        case .dflash2: "bolt.fill"
        case .mtp: "arrow.triangle.branch"
        case .other: "folder"
        }
    }
}

enum ModelCompleteness: Equatable, Hashable, Sendable {
    case ready
    case missingWeights
    case emptyWeights
    case missingShards([String])
    case invalidConfig
    case invalidIndex
    case incompleteDownload

    var title: String {
        switch self {
        case .ready: "Ready"
        case .missingWeights: "Missing weights"
        case .emptyWeights: "Empty weights"
        case .missingShards: "Missing shards"
        case .invalidConfig: "Invalid config"
        case .invalidIndex: "Invalid index"
        case .incompleteDownload: "Incomplete download"
        }
    }

    var isReady: Bool { self == .ready }

    var detail: String {
        switch self {
        case .ready:
            "Config and safetensors weights are present."
        case .missingWeights:
            "No .safetensors files were found in this folder."
        case .emptyWeights:
            "At least one safetensors file has zero bytes."
        case .missingShards(let names):
            "Missing \(names.count) indexed shard\(names.count == 1 ? "" : "s")."
        case .invalidConfig:
            "config.json could not be parsed."
        case .invalidIndex:
            "model.safetensors.index.json could not be parsed."
        case .incompleteDownload:
            "Hugging Face left an .incomplete marker in this folder."
        }
    }
}

struct LocalModel: Identifiable, Hashable, Sendable {
    let id: URL
    let name: String
    let kind: LocalModelKind
    let weightBytes: UInt64
    let weightFileNames: [String]
    let quantization: String
    let completeness: ModelCompleteness
    let modifiedDate: Date?

    var path: URL { id }

    var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: weightBytes), countStyle: .file)
    }

    var isUsableAsMainModel: Bool {
        kind == .qwen4 && completeness.isReady
    }

    var isUsableAsDFlashDraft: Bool {
        kind == .dflash2 && completeness.isReady
    }
}

struct ModelDeletionRequest: Identifiable {
    let id: URL
    let model: LocalModel

    var title: String { "Delete \(model.name)?" }
    var message: String {
        "This permanently removes \(model.formattedSize) of local model files from \(model.path.path). This cannot be undone."
    }
}

@MainActor
final class ModelLibrary: ObservableObject {
    @Published private(set) var models: [LocalModel] = []
    @Published private(set) var isScanning = false
    @Published private(set) var lastScanDate: Date?
    @Published var scanError: String?

    /// Where local models are looked up and where new downloads are saved.
    /// Changing it persists the choice and rescans.
    @Published private(set) var modelsDirectory: URL

    private let defaults: UserDefaults?

    /// `modelsDirectory` forces a folder (used by tests); otherwise the
    /// folder saved in Settings is used, falling back to `~/models` as the
    /// engine README prescribes.
    init(modelsDirectory: URL? = nil, defaults: UserDefaults? = .standard) {
        self.defaults = modelsDirectory == nil ? defaults : nil
        let saved = defaults?.string(forKey: Self.folderKey).flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
        self.modelsDirectory = Self.normalized(modelsDirectory ?? saved ?? ModelLibrary.defaultDirectory)
    }

    static let folderKey = "app.modelsFolder"

    nonisolated static var defaultDirectory: URL {
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("models", isDirectory: true)
    }

    private static func normalized(_ url: URL) -> URL {
        url.resolvingSymlinksInPath()
    }

    /// Points the library at another folder, remembers it and rescans.
    func setModelsDirectory(_ url: URL) async {
        let normalized = Self.normalized(url)
        modelsDirectory = normalized
        // Always write, even for the same folder: the choice must be on disk
        // before the next launch, whatever this instance read at startup.
        defaults?.set(normalized.path, forKey: Self.folderKey)
        models = []
        await scan()
    }

    /// Goes back to the default `~/models`.
    func resetModelsDirectory() async {
        await setModelsDirectory(Self.defaultDirectory)
    }

    func scan() async {
        guard !isScanning else { return }
        isScanning = true
        scanError = nil
        let root = modelsDirectory

        do {
            let result = try await Task.detached(priority: .userInitiated) {
                try ModelScanner.scan(root: root)
            }.value
            models = result.sorted { lhs, rhs in
                if lhs.kind != rhs.kind {
                    return kindOrder(lhs.kind) < kindOrder(rhs.kind)
                }
                return lhs.name.localizedStandardCompare(rhs.name) == .orderedAscending
            }
            lastScanDate = Date()
        } catch {
            scanError = error.localizedDescription
        }
        isScanning = false
    }

    func delete(_ model: LocalModel) async throws {
        let root = modelsDirectory
        try await Task.detached(priority: .userInitiated) {
            try ModelDeleter.delete(model, under: root)
        }.value
        models.removeAll { $0.id == model.id }
    }

    func makeDeletionRequest(for model: LocalModel) -> ModelDeletionRequest {
        ModelDeletionRequest(id: model.id, model: model)
    }

    private func kindOrder(_ kind: LocalModelKind) -> Int {
        switch kind {
        case .qwen4: 0
        case .dflash2: 1
        case .mtp: 2
        case .other: 3
        }
    }
}

enum ModelScanner {
    static func scan(root: URL) throws -> [LocalModel] {
        let fileManager = FileManager.default
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: root.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return []
        }

        let children = try fileManager.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        )

        var models: [LocalModel] = []
        for folder in children {
            guard let values = try? folder.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
                  values.isDirectory == true,
                  values.isSymbolicLink != true else {
                continue
            }

            let configURL = folder.appendingPathComponent("config.json")
            guard let configValues = try? configURL.resourceValues(forKeys: [.isRegularFileKey]),
                  configValues.isRegularFile == true else {
                continue
            }

            let files = (try? fileManager.contentsOfDirectory(
                at: folder,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
            )) ?? []
            let weights = files
                .filter { $0.pathExtension.lowercased() == "safetensors" }
                .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
            let weightNames = weights.map(\.lastPathComponent)
            let configData = (try? Data(contentsOf: configURL)) ?? Data()

            let metadata: ModelMetadata?
            do {
                metadata = try ModelMetadataParser.parse(configData: configData)
            } catch {
                metadata = nil
            }

            let inferredKind = ModelMetadataParser.inferKind(fromFolderName: folder.lastPathComponent)
            let kind = metadata?.kind ?? inferredKind
            guard kind != .other else { continue }

            let weightBytes = weights.reduce(UInt64(0)) { total, file in
                let size = (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                return total + UInt64(max(0, size))
            }

            let completeness: ModelCompleteness
            if metadata == nil {
                completeness = .invalidConfig
            } else if fileManager.fileExists(atPath: folder.appendingPathComponent(".incomplete").path) {
                completeness = .incompleteDownload
            } else if weights.isEmpty {
                completeness = .missingWeights
            } else if weightBytes == 0 {
                completeness = .emptyWeights
            } else if let indexURL = files.first(where: { $0.lastPathComponent == "model.safetensors.index.json" }) {
                let indexData = (try? Data(contentsOf: indexURL)) ?? Data()
                do {
                    let missing = try ModelIndexParser.missingShards(
                        indexData: indexData,
                        availableFileNames: Set(weightNames)
                    )
                    completeness = missing.isEmpty ? .ready : .missingShards(missing)
                } catch {
                    completeness = .invalidIndex
                }
            } else {
                completeness = .ready
            }

            let quantization = metadata?.quantization
                ?? ModelMetadataParser.inferQuantization(fromWeightNames: weightNames)
                ?? "Unspecified"

            models.append(LocalModel(
                id: folder.standardizedFileURL,
                name: folder.lastPathComponent,
                kind: kind,
                weightBytes: weightBytes,
                weightFileNames: weightNames,
                quantization: quantization,
                completeness: completeness,
                modifiedDate: try? folder.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
            ))
        }
        return models
    }
}

struct ModelMetadata: Sendable {
    let kind: LocalModelKind
    let quantization: String?
    let modelType: String?
    let architectures: [String]
}

enum ModelMetadataParser {
    static func parse(configData: Data) throws -> ModelMetadata {
        let object = try JSONSerialization.jsonObject(with: configData)
        guard let root = object as? [String: Any] else {
            throw ModelMetadataError.invalidConfig
        }

        let modelType = root["model_type"] as? String
        let architectures = root["architectures"] as? [String] ?? []
        let nested = (root["text_config"] as? [String: Any]) ?? root
        let nestedModelType = nested["model_type"] as? String
        let nestedArchitectures = nested["architectures"] as? [String] ?? []

        let kind: LocalModelKind
        if root["dflash_config"] is [String: Any]
            || root["target_layer_ids"] is [Any]
            || nested["dflash_config"] is [String: Any]
            || nested["target_layer_ids"] is [Any] {
            kind = .dflash2
        } else {
            let combined = ([modelType, nestedModelType].compactMap { $0 } + architectures + nestedArchitectures)
                .joined(separator: " ")
                .lowercased()
            if combined.contains("dflash") {
                kind = .dflash2
            } else if combined.contains("mtp") || combined.contains("nextn") {
                kind = .mtp
            } else if combined.contains("qwen4") {
                kind = .qwen4
            } else {
                kind = .other
            }
        }

        let quantizationObject = (root["quantization_config"] as? [String: Any])
            ?? (root["quantization"] as? [String: Any])
            ?? (nested["quantization_config"] as? [String: Any])
            ?? (nested["quantization"] as? [String: Any])

        return ModelMetadata(
            kind: kind,
            quantization: quantizationDescription(quantizationObject),
            modelType: modelType ?? nestedModelType,
            architectures: architectures.isEmpty ? nestedArchitectures : architectures
        )
    }

    static func inferKind(fromFolderName name: String) -> LocalModelKind {
        let lowercased = name.lowercased()
        if lowercased.contains("dflash") { return .dflash2 }
        if lowercased.contains("mtp") { return .mtp }
        if lowercased.contains("qwen4") { return .qwen4 }
        return .other
    }

    static func inferQuantization(fromWeightNames names: [String]) -> String? {
        let combined = names.joined(separator: " ").lowercased()
        if combined.contains("mxfp4") { return "MXFP4" }
        if combined.contains("q4") || combined.contains("4bit") || combined.contains("4-bit") { return "4-bit" }
        if combined.contains("q8") || combined.contains("8bit") || combined.contains("8-bit") { return "8-bit" }
        if combined.contains("q6") || combined.contains("6bit") || combined.contains("6-bit") { return "6-bit" }
        if combined.contains("q3") || combined.contains("3bit") || combined.contains("3-bit") { return "3-bit" }
        if combined.contains("bf16") || combined.contains("bfloat16") { return "BF16" }
        if combined.contains("fp16") { return "FP16" }
        return nil
    }

    private static func quantizationDescription(_ object: [String: Any]?) -> String? {
        guard let object else { return nil }
        let bits = (object["bits"] as? NSNumber)?.intValue
        let groupSize = (object["group_size"] as? NSNumber)?.intValue
        let mode = object["mode"] as? String

        var parts: [String] = []
        if let bits { parts.append("\(bits)-bit") }
        if let groupSize { parts.append("group \(groupSize)") }
        if let mode, !mode.isEmpty { parts.append(mode) }
        if parts.isEmpty {
            if let method = object["quant_method"] as? String {
                return method
            }
            return nil
        }
        return parts.joined(separator: " · ")
    }
}

enum ModelIndexParser {
    static func missingShards(indexData: Data, availableFileNames: Set<String>) throws -> [String] {
        let object = try JSONSerialization.jsonObject(with: indexData)
        guard let root = object as? [String: Any],
              let weightMap = root["weight_map"] as? [String: String] else {
            throw ModelMetadataError.invalidIndex
        }
        return Array(Set(weightMap.values)).filter { !availableFileNames.contains($0) }.sorted()
    }
}

enum ModelDeleter {
    static func delete(_ model: LocalModel, under root: URL) throws {
        let fileManager = FileManager.default
        let standardizedRoot = root.resolvingSymlinksInPath().standardizedFileURL
        let standardizedModel = model.path.resolvingSymlinksInPath().standardizedFileURL

        guard standardizedModel.deletingLastPathComponent() == standardizedRoot,
              standardizedModel.lastPathComponent != standardizedRoot.lastPathComponent,
              model.path.lastPathComponent != "." && !model.path.lastPathComponent.isEmpty else {
            throw ModelDeletionError.outsideModelsDirectory
        }

        let values = try model.path.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey])
        guard values.isSymbolicLink != true, values.isDirectory == true else {
            throw ModelDeletionError.notAModelDirectory
        }

        try fileManager.removeItem(at: model.path)
    }
}

enum ModelMetadataError: LocalizedError {
    case invalidConfig
    case invalidIndex

    var errorDescription: String? {
        switch self {
        case .invalidConfig: "config.json must contain a JSON object."
        case .invalidIndex: "The safetensors index must contain a weight_map object."
        }
    }
}

enum ModelDeletionError: LocalizedError {
    case outsideModelsDirectory
    case notAModelDirectory

    var errorDescription: String? {
        switch self {
        case .outsideModelsDirectory: "Only model folders directly inside the Models folder can be deleted."
        case .notAModelDirectory: "The selected item is not a regular model directory."
        }
    }
}
