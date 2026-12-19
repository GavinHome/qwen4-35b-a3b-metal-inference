import Foundation
import XCTest
@testable import Qwen4MetalStudio

final class ModelDownloadTests: XCTestCase {
    func testRepositoryValidationAcceptsNamespacedIDsAndTrimsWhitespace() throws {
        XCTAssertEqual(
            try ModelDownloadValidator.repositoryID("  Qwen/Qwen4-35B-A3B-4bit  "),
            "Qwen/Qwen4-35B-A3B-4bit"
        )
        XCTAssertEqual(
            try ModelDownloadValidator.repositoryID("my_org/my.model-v2"),
            "my_org/my.model-v2"
        )
    }

    func testRepositoryValidationRejectsUnsafeOrIncompleteIDs() {
        let invalidIDs = [
            "",
            "Qwen",
            "/Qwen",
            "Qwen/",
            "Qwen//Model",
            "../model",
            "owner/..",
            "owner/model/extra",
            "owner/model name",
            "https://huggingface.co/owner/model",
            "-owner/model",
            "owner/.model",
            "owner/model..v2"
        ]

        for repositoryID in invalidIDs {
            XCTAssertThrowsError(
                try ModelDownloadValidator.repositoryID(repositoryID),
                "Expected \(repositoryID.debugDescription) to be rejected"
            )
        }
    }

    func testTargetValidationAllowsOnlyDirectChildrenOfModelsRoot() throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let target = try ModelDownloadValidator.targetDirectory(
            folderName: "Qwen4 Model",
            modelsDirectory: root
        )
        XCTAssertEqual(target, root.appendingPathComponent("Qwen4 Model", isDirectory: true).standardizedFileURL)

        for folderName in ["", ".", "..", "../Outside", "nested/model", "/tmp/model", "nested\\model"] {
            XCTAssertThrowsError(
                try ModelDownloadValidator.targetDirectory(folderName: folderName, modelsDirectory: root),
                "Expected \(folderName.debugDescription) to be rejected"
            )
        }
    }

    func testTargetValidationUsesResolvedSymlinkedModelsRoot() throws {
        let realRoot = try makeTemporaryDirectory()
        let linkParent = try makeTemporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: realRoot)
            try? FileManager.default.removeItem(at: linkParent)
        }
        let linkedRoot = linkParent.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: linkedRoot, withDestinationURL: realRoot)

        let target = try ModelDownloadValidator.targetDirectory(
            folderName: "Qwen4-35B-A3B",
            modelsDirectory: linkedRoot
        )

        XCTAssertEqual(
            target,
            realRoot.appendingPathComponent("Qwen4-35B-A3B", isDirectory: true).standardizedFileURL
        )
    }

    func testTargetValidationRejectsSymlinkEscapingModelsRoot() throws {
        let root = try makeTemporaryDirectory()
        let outside = try makeTemporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("Escape", isDirectory: true),
            withDestinationURL: outside
        )

        XCTAssertThrowsError(
            try ModelDownloadValidator.targetDirectory(folderName: "Escape", modelsDirectory: root)
        ) { error in
            XCTAssertEqual(error as? ModelDownloadError, .targetOutsideModelsDirectory)
        }
    }

    func testHuggingFaceCommandConstructionAndTokenEnvironment() throws {
        let root = try makeTemporaryDirectory()
        let executable = try makeExecutable(named: "hf", in: root)
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("Qwen4 Model", isDirectory: true)

        let command = try ModelDownloadCommandBuilder.build(
            source: .huggingFace,
            repositoryID: "Qwen/Qwen4-35B-A3B-4bit",
            targetDirectory: target,
            executableURL: executable,
            hfToken: "hf_secret",
            environment: ["PATH": "/usr/bin/bin"]
        )

        XCTAssertEqual(command.executableURL, executable)
        XCTAssertEqual(
            command.arguments,
            ["download", "Qwen/Qwen4-35B-A3B-4bit", "--local-dir", target.path]
        )
        XCTAssertEqual(command.environment["HF_TOKEN"], "hf_secret")
        XCTAssertEqual(command.environment["PATH"], "/usr/bin/bin")
        XCTAssertFalse(command.arguments.contains("hf_secret"))
        XCTAssertFalse(command.commandLine.contains("hf_secret"))
    }

    func testModelScopeCommandConstruction() throws {
        let root = try makeTemporaryDirectory()
        let executable = try makeExecutable(named: "modelscope", in: root)
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("ModelScope Model", isDirectory: true)

        let command = try ModelDownloadCommandBuilder.build(
            source: .modelScope,
            repositoryID: "Qwen/Qwen4-35B-A3B-4bit",
            targetDirectory: target,
            executableURL: executable,
            hfToken: "ignored-for-modelscope",
            environment: [:]
        )

        XCTAssertEqual(
            command.arguments,
            ["download", "--model", "Qwen/Qwen4-35B-A3B-4bit", "--local_dir", target.path]
        )
        XCTAssertNil(command.environment["HF_TOKEN"])
    }

    func testCLILocatorSearchesPATH() throws {
        let root = try makeTemporaryDirectory()
        let executable = try makeExecutable(named: "hf", in: root)
        defer { try? FileManager.default.removeItem(at: root) }

        let located = try ModelDownloadCLILocator.locate(
            source: .huggingFace,
            environment: ["PATH": root.path],
            homeDirectory: root,
            includeCommonDirectories: false
        )

        XCTAssertEqual(located, executable)
    }

    func testProgressParserHandlesTQDMAndSplitChunks() {
        var parser = ModelDownloadProgressParser()

        XCTAssertEqual(parser.consume("Downloading: 12%|█████"), 12)
        XCTAssertNil(parser.consume(" no update yet "))
        XCTAssertEqual(parser.consume(" 45"), nil)
        XCTAssertEqual(parser.consume(".5%| 45.5/100"), 45.5)
        XCTAssertEqual(parser.consume("ModelScope: 7"), nil)
        XCTAssertEqual(parser.consume("5%| 75/100"), 75)
        XCTAssertEqual(parser.consume("100%| complete"), 100)
        XCTAssertNil(parser.consume("150% is not a valid percentage"))
        XCTAssertEqual(parser.consume("0%"), 0)
    }

    @MainActor
    func testManagerStreamsProgressScansLibraryAndPreventsConcurrentStarts() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = """
        #!/bin/sh
        target="$4"
        printf '12%%\\r'
        /bin/sleep 0.1
        /bin/mkdir -p "$target"
        printf '%s' '{"model_type":"qwen4"}' > "$target/config.json"
        printf '%s' 'weights' > "$target/model.safetensors"
        printf '100%%\\n'
        """
        _ = try makeExecutable(named: "hf", in: root, contents: script)

        let library = ModelLibrary(modelsDirectory: root)
        let logStore = LogStore()
        let manager = ModelDownloadManager(
            modelLibrary: library,
            logStore: logStore,
            environment: ["PATH": root.path]
        )
        let request = ModelDownloadRequest(
            source: .huggingFace,
            repositoryID: "Qwen/Test-Qwen4",
            folderName: "Test Qwen4",
            kind: .main,
            hfToken: "hf_secret"
        )

        try manager.start(request)
        XCTAssertEqual(manager.state, .downloading)
        XCTAssertThrowsError(try manager.start(request)) { error in
            XCTAssertEqual(error as? ModelDownloadError, .alreadyDownloading)
        }

        let deadline = Date().addingTimeInterval(5)
        while manager.isActive && Date() < deadline {
            try await Task.sleep(for: .milliseconds(25))
        }

        XCTAssertEqual(manager.state, .completed)
        XCTAssertEqual(manager.progress, 1)
        XCTAssertEqual(manager.completedModel?.name, "Test Qwen4")
        XCTAssertEqual(manager.completedModel?.completeness, .ready)
        XCTAssertTrue(logStore.entries.contains { $0.message.contains("12%") })
        XCTAssertTrue(logStore.entries.contains { $0.message.contains("100%") })
        XCTAssertFalse(logStore.exportText().contains("hf_secret"))
    }

    @MainActor
    func testReportedProgressIsAFraction() async throws {
        // "42%" from the CLI must surface as 0.42, never 42 (shown as 4200%).
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = """
        #!/bin/sh
        printf '42.00%%\\r'
        /bin/sleep 1
        exit 1
        """
        _ = try makeExecutable(named: "hf", in: root, contents: script)

        let library = ModelLibrary(modelsDirectory: root)
        let manager = ModelDownloadManager(
            modelLibrary: library,
            logStore: LogStore(),
            environment: ["PATH": root.path]
        )
        try manager.start(ModelDownloadRequest(
            source: .huggingFace,
            repositoryID: "Qwen/Test-Qwen4",
            folderName: "Test Qwen4",
            kind: .main,
            hfToken: ""
        ))

        let deadline = Date().addingTimeInterval(3)
        while (manager.progress ?? 0) == 0, Date() < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(manager.progress ?? -1, 0.42, accuracy: 0.005)
        await manager.cancel()
    }

    @MainActor
    func testManagerCancellationStopsWithoutScanning() async throws {
        let root = try makeTemporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let script = """
        #!/bin/sh
        trap 'exit 0' TERM
        while :; do /bin/sleep 0.1; done
        """
        _ = try makeExecutable(named: "hf", in: root, contents: script)

        let library = ModelLibrary(modelsDirectory: root)
        let manager = ModelDownloadManager(
            modelLibrary: library,
            logStore: LogStore(),
            environment: ["PATH": root.path]
        )
        try manager.start(ModelDownloadRequest(
            source: .huggingFace,
            repositoryID: "Qwen/Cancelled-Qwen4",
            folderName: "Cancelled Qwen4",
            kind: .main,
            hfToken: ""
        ))

        await manager.cancel()

        XCTAssertEqual(manager.state, .cancelled)
        XCTAssertNil(manager.completedModel)
        XCTAssertTrue(library.models.isEmpty)
    }

    private func makeTemporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("Qwen4MetalStudioDownloadTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeExecutable(
        named name: String,
        in directory: URL,
        contents: String = "#!/bin/sh\nexit 0\n"
    ) throws -> URL {
        let url = directory.appendingPathComponent(name)
        try Data(contents.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }
}

final class DownloadCLIRunnableTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("cli-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ name: String, script: String) throws -> URL {
        let url = root.appendingPathComponent(name)
        try script.write(to: url, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    func testScriptWhoseInterpreterIsMissingIsSkipped() throws {
        let broken = try write("hf-a", script: "#!/nonexistent/python\nprint('hi')\n")
        XCTAssertFalse(ModelDownloadCLILocator.isRunnable(at: broken, fileManager: .default))
    }

    func testScriptWithALiveInterpreterAndEnvShebangAreAccepted() throws {
        let live = try write("hf-b", script: "#!/bin/sh\necho hi\n")
        let env = try write("hf-c", script: "#!/usr/bin/env python3\nprint('hi')\n")
        XCTAssertTrue(ModelDownloadCLILocator.isRunnable(at: live, fileManager: .default))
        XCTAssertTrue(ModelDownloadCLILocator.isRunnable(at: env, fileManager: .default))
    }

    func testLocatorPrefersTheWorkingInstallOverABrokenOne() throws {
        let home = root.appendingPathComponent("home", isDirectory: true)
        let brokenDirectory = home.appendingPathComponent(".local/bin", isDirectory: true)
        let workingDirectory = home.appendingPathComponent("miniforge3/bin", isDirectory: true)
        try FileManager.default.createDirectory(at: brokenDirectory, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: workingDirectory, withIntermediateDirectories: true)
        try "#!/nonexistent/python\n".write(to: brokenDirectory.appendingPathComponent("hf"), atomically: true, encoding: .utf8)
        try "#!/bin/sh\necho hi\n".write(to: workingDirectory.appendingPathComponent("hf"), atomically: true, encoding: .utf8)
        for directory in [brokenDirectory, workingDirectory] {
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: directory.appendingPathComponent("hf").path)
        }

        let located = try ModelDownloadCLILocator.locate(
            source: .huggingFace,
            environment: ["PATH": "/usr/bin:/bin"],
            fileManager: .default,
            homeDirectory: home
        )
        XCTAssertEqual(located, workingDirectory.appendingPathComponent("hf"))
    }
}
