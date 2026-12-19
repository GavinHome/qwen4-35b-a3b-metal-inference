import Foundation
import XCTest
@testable import Qwen4MetalStudio

final class ModelLibraryTests: XCTestCase {
    func testScannerFindsQwen4AndDFlash2AndIgnoresUnrelatedModels() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        try writeModel(
            to: root,
            name: "Qwen4-35B-A3B-4bit",
            config: #"{"model_type":"qwen4","architectures":["Qwen4MoeForCausalLM"],"quantization_config":{"bits":4,"group_size":64,"mode":"affine"}}"#,
            weights: ["model.safetensors": Data(repeating: 1, count: 256)]
        )
        try writeModel(
            to: root,
            name: "Qwen4-35B-A3B-Dflash2",
            config: #"{"model_type":"qwen4","dflash_config":{"block_size":8},"target_layer_ids":[5,19,33,47,61]}"#,
            weights: ["draft.safetensors": Data(repeating: 2, count: 128)]
        )
        try writeModel(
            to: root,
            name: "Unrelated",
            config: #"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#,
            weights: ["model.safetensors": Data(repeating: 3, count: 64)]
        )

        let models = try ModelScanner.scan(root: root)
        XCTAssertEqual(models.count, 2)

        let qwen = try XCTUnwrap(models.first { $0.kind == .qwen4 })
        XCTAssertEqual(qwen.name, "Qwen4-35B-A3B-4bit")
        XCTAssertEqual(qwen.completeness, .ready)
        XCTAssertEqual(qwen.weightBytes, 256)
        XCTAssertEqual(qwen.quantization, "4-bit · group 64 · affine")
        XCTAssertTrue(qwen.isUsableAsMainModel)

        let draft = try XCTUnwrap(models.first { $0.kind == .dflash2 })
        XCTAssertEqual(draft.completeness, .ready)
        XCTAssertTrue(draft.isUsableAsDFlashDraft)
    }

    @MainActor
    func testModelLibraryResolvesSymlinkedModelsRoot() throws {
        let realRoot = try makeTemporaryRoot()
        let linkParent = try makeTemporaryRoot()
        defer {
            try? FileManager.default.removeItem(at: realRoot)
            try? FileManager.default.removeItem(at: linkParent)
        }
        let link = linkParent.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: realRoot)
        try writeModel(
            to: realRoot,
            name: "Qwen4-35B-A3B-4bit",
            config: #"{"model_type":"qwen4"}"#,
            weights: ["model.safetensors": Data(repeating: 1, count: 32)]
        )
        let library = ModelLibrary(modelsDirectory: link)
        XCTAssertEqual(library.modelsDirectory, realRoot.resolvingSymlinksInPath())
        XCTAssertEqual(try ModelScanner.scan(root: library.modelsDirectory).count, 1)
    }

    func testScannerReportsMissingWeightsAndMissingIndexedShards() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        try writeModel(
            to: root,
            name: "MissingWeights",
            config: #"{"model_type":"qwen4"}"#,
            weights: [:]
        )
        try writeModel(
            to: root,
            name: "MissingShard",
            config: #"{"model_type":"qwen4"}"#,
            weights: ["model-00001-of-00002.safetensors": Data(repeating: 1, count: 32)],
            index: #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        )

        let models = try ModelScanner.scan(root: root)
        XCTAssertEqual(try XCTUnwrap(models.first { $0.name == "MissingWeights" }).completeness, .missingWeights)
        XCTAssertEqual(
            try XCTUnwrap(models.first { $0.name == "MissingShard" }).completeness,
            .missingShards(["model-00002-of-00002.safetensors"])
        )
    }

    func testMetadataParserInfersQuantizationFromShardNames() throws {
        let metadata = try ModelMetadataParser.parse(
            configData: Data(#"{"architectures":["Qwen4ForCausalLM"]}"#.utf8)
        )
        XCTAssertEqual(metadata.kind, .qwen4)
        XCTAssertEqual(ModelMetadataParser.inferQuantization(fromWeightNames: ["model-Q4_K.safetensors"]), "4-bit")
        XCTAssertEqual(ModelMetadataParser.inferQuantization(fromWeightNames: ["model-MXFP4.safetensors"]), "MXFP4")
    }

    func testDeleterRemovesDirectModelChild() throws {
        let root = try makeTemporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        try writeModel(
            to: root,
            name: "Disposable",
            config: #"{"model_type":"qwen4"}"#,
            weights: ["model.safetensors": Data(repeating: 1, count: 16)]
        )
        let model = try XCTUnwrap(ModelScanner.scan(root: root).first)
        try ModelDeleter.delete(model, under: root)
        XCTAssertFalse(FileManager.default.fileExists(atPath: model.path.path))
    }

    func testDeleterRejectsFoldersOutsideModelsRoot() throws {
        let root = try makeTemporaryRoot()
        let outside = try makeTemporaryRoot()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }

        try writeModel(
            to: outside,
            name: "Outside",
            config: #"{"model_type":"qwen4"}"#,
            weights: ["model.safetensors": Data(repeating: 1, count: 16)]
        )
        let model = try XCTUnwrap(ModelScanner.scan(root: outside).first)
        XCTAssertThrowsError(try ModelDeleter.delete(model, under: root))
        XCTAssertTrue(FileManager.default.fileExists(atPath: model.path.path))
    }

    private func makeTemporaryRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("Qwen4MetalStudioTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func writeModel(
        to root: URL,
        name: String,
        config: String,
        weights: [String: Data],
        index: String? = nil
    ) throws {
        let folder = root.appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: folder.appendingPathComponent("config.json"))
        for (fileName, data) in weights {
            try data.write(to: folder.appendingPathComponent(fileName))
        }
        if let index {
            try Data(index.utf8).write(to: folder.appendingPathComponent("model.safetensors.index.json"))
        }
    }
}

@MainActor
final class ModelsFolderSettingTests: XCTestCase {
    private var defaults: UserDefaults!
    private var suiteName: String!

    override func setUp() async throws {
        suiteName = "ModelsFolderSettingTests.\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suiteName)
    }

    override func tearDown() async throws {
        defaults.removePersistentDomain(forName: suiteName)
    }

    func testSavedFolderIsRestored() throws {
        let saved = FileManager.default.temporaryDirectory.appendingPathComponent("saved-models", isDirectory: true)
        try FileManager.default.createDirectory(at: saved, withIntermediateDirectories: true)
        defaults.set(saved.path, forKey: ModelLibrary.folderKey)

        let library = ModelLibrary(defaults: defaults)
        XCTAssertEqual(library.modelsDirectory, saved.resolvingSymlinksInPath())
    }

    func testFallsBackToHomeModelsFolder() {
        let library = ModelLibrary(defaults: defaults)
        XCTAssertEqual(library.modelsDirectory, ModelLibrary.defaultDirectory.resolvingSymlinksInPath())
    }

    func testChangingFolderIsPersisted() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("other-models", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let library = ModelLibrary(defaults: defaults)

        await library.setModelsDirectory(folder)

        XCTAssertEqual(defaults.string(forKey: ModelLibrary.folderKey), folder.resolvingSymlinksInPath().path)
        XCTAssertEqual(ModelLibrary(defaults: defaults).modelsDirectory, folder.resolvingSymlinksInPath())
    }
}

@MainActor
final class MissingModelSelectionTests: XCTestCase {
    func testEmptyModelPathHasNoDisplayName() {
        XCTAssertEqual(EngineConfiguration(modelPath: "", modelName: "").displayModelName, "")
    }
}
