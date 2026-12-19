import Combine
import Darwin
import Foundation

enum ModelDownloadSource: String, CaseIterable, Identifiable, Hashable, Sendable {
    case huggingFace
    case modelScope

    var id: Self { self }

    var title: String {
        switch self {
        case .huggingFace: "Hugging Face"
        case .modelScope: "ModelScope"
        }
    }

    var executableName: String {
        switch self {
        case .huggingFace: "hf"
        case .modelScope: "modelscope"
        }
    }

    var environmentPathKey: String {
        switch self {
        case .huggingFace: "HF_CLI_PATH"
        case .modelScope: "MODELSCOPE_CLI_PATH"
        }
    }

    var installationHint: String {
        switch self {
        case .huggingFace:
            "Install it with `python3 -m pip install --user -U 'huggingface_hub[cli]'`."
        case .modelScope:
            "Install it with `python3 -m pip install --user -U modelscope`."
        }
    }
}

enum ModelDownloadKind: String, CaseIterable, Identifiable, Hashable, Sendable {
    case main
    case draft
    case mtp

    var id: Self { self }

    var title: String {
        switch self {
        case .main: "Main model"
        case .draft: "Draft"
        case .mtp: "MTP"
        }
    }
}

struct ModelDownloadRequest: Sendable {
    let source: ModelDownloadSource
    let repositoryID: String
    let folderName: String
    let kind: ModelDownloadKind
    let hfToken: String
}

struct ModelDownloadCommand: Sendable {
    let executableURL: URL
    let arguments: [String]
    let environment: [String: String]

    var commandLine: String {
        let executable = ModelDownloadShellEscape.quote(executableURL.path)
        let arguments = self.arguments.map(ModelDownloadShellEscape.quote).joined(separator: " ")
        return "\(executable) \(arguments)"
    }
}

enum ModelDownloadCommandBuilder {
    static func build(
        source: ModelDownloadSource,
        repositoryID: String,
        targetDirectory: URL,
        executableURL: URL? = nil,
        hfToken: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) throws -> ModelDownloadCommand {
        let repository = try ModelDownloadValidator.repositoryID(repositoryID)
        let executable: URL
        if let executableURL {
            guard fileManager.isExecutableFile(atPath: executableURL.path) else {
                throw ModelDownloadError.cliNotFound(source)
            }
            executable = executableURL
        } else {
            executable = try ModelDownloadCLILocator.locate(
                source: source,
                environment: environment,
                fileManager: fileManager
            )
        }

        let arguments: [String]
        switch source {
        case .huggingFace:
            arguments = ["download", repository, "--local-dir", targetDirectory.path]
        case .modelScope:
            arguments = ["download", "--model", repository, "--local_dir", targetDirectory.path]
        }

        var launchEnvironment = environment
        if source == .huggingFace, let hfToken, !hfToken.isEmpty {
            launchEnvironment["HF_TOKEN"] = hfToken
        }

        return ModelDownloadCommand(
            executableURL: executable,
            arguments: arguments,
            environment: launchEnvironment
        )
    }
}

enum ModelDownloadValidator {
    static func repositoryID(_ rawValue: String) throws -> String {
        let repository = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let components = repository.split(separator: "/", omittingEmptySubsequences: false)
        guard repository.count <= 200,
              components.count == 2,
              components.allSatisfy({ !$0.isEmpty }) else {
            throw ModelDownloadError.invalidRepositoryID
        }

        let allowedScalars = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._")
        for component in components {
            guard component.count <= 100,
                  component != ".",
                  component != "..",
                  !component.hasPrefix("."),
                  !component.hasSuffix("."),
                  !component.hasPrefix("-"),
                  !component.hasSuffix("-"),
                  !component.contains(".."),
                  component.unicodeScalars.allSatisfy(allowedScalars.contains) else {
                throw ModelDownloadError.invalidRepositoryID
            }
        }
        return repository
    }

    static func targetDirectory(
        folderName: String,
        modelsDirectory: URL,
        fileManager: FileManager = .default
    ) throws -> URL {
        let name = folderName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty,
              name != ".",
              name != "..",
              !name.contains("/"),
              !name.contains("\\"),
              !name.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }) else {
            throw ModelDownloadError.invalidFolderName
        }

        let root = modelsDirectory.resolvingSymlinksInPath().standardizedFileURL
        let candidate = root.appendingPathComponent(name, isDirectory: true).standardizedFileURL
        guard candidate.deletingLastPathComponent().path == root.path else {
            throw ModelDownloadError.targetOutsideModelsDirectory
        }

        let resolvedCandidate = candidate.resolvingSymlinksInPath().standardizedFileURL
        guard resolvedCandidate.deletingLastPathComponent().path == root.path else {
            throw ModelDownloadError.targetOutsideModelsDirectory
        }

        if (try? fileManager.destinationOfSymbolicLink(atPath: candidate.path)) != nil {
            throw ModelDownloadError.targetNotDirectory
        }
        if fileManager.fileExists(atPath: candidate.path) {
            var isDirectory: ObjCBool = false
            guard fileManager.fileExists(atPath: candidate.path, isDirectory: &isDirectory), isDirectory.boolValue else {
                throw ModelDownloadError.targetNotDirectory
            }
        }

        return candidate
    }
}

enum ModelDownloadCLILocator {
    /// A CLI can exist and still fail to launch: pip and uv write a `#!` line
    /// that names the Python it was installed with, and that interpreter goes
    /// away when the environment is removed. Skip such entries so a working
    /// install further down the list is used instead.
    static func isRunnable(at url: URL, fileManager: FileManager) -> Bool {
        guard fileManager.isExecutableFile(atPath: url.path) else { return false }
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let head = try? handle.read(upToCount: 512),
              let firstLine = String(decoding: head, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).first,
              firstLine.hasPrefix("#!") else {
            return true
        }
        let interpreter = firstLine.dropFirst(2)
            .split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true).first.map(String.init) ?? ""
        // `/usr/bin/env python` resolves the interpreter at run time.
        guard interpreter.hasPrefix("/") else { return true }
        return fileManager.isExecutableFile(atPath: interpreter)
    }

    static func locate(
        source: ModelDownloadSource,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default,
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
        includeCommonDirectories: Bool = true
    ) throws -> URL {
        var candidates: [URL] = []

        for key in [source.environmentPathKey, source.executableName.uppercased() + "_BIN"] {
            if let override = environment[key], !override.isEmpty {
                let url = EngineLocator.expandedURL(override, homeDirectory: homeDirectory)
                guard fileManager.isExecutableFile(atPath: url.path) else {
                    throw ModelDownloadError.cliNotFound(source)
                }
                return url
            }
        }

        if let path = environment["PATH"] {
            for directory in path.split(separator: ":", omittingEmptySubsequences: false) {
                let value = String(directory)
                let url = value == "~"
                    ? homeDirectory
                    : EngineLocator.expandedURL(value, homeDirectory: homeDirectory)
                candidates.append(url.appendingPathComponent(source.executableName))
            }
        }

        if includeCommonDirectories {
            candidates.append(homeDirectory.appendingPathComponent(".local/bin/\(source.executableName)"))
            candidates.append(homeDirectory.appendingPathComponent("bin/\(source.executableName)"))
            candidates.append(URL(fileURLWithPath: "/opt/homebrew/bin/\(source.executableName)"))
            candidates.append(URL(fileURLWithPath: "/usr/local/bin/\(source.executableName)"))
            // Conda-style installs put the CLI in the environment's bin.
            for environmentName in ["miniforge3", "miniforge", "anaconda3", "miniconda3", "miniconda", "mambaforge"] {
                candidates.append(homeDirectory.appendingPathComponent("\(environmentName)/bin/\(source.executableName)"))
            }
        }

        for candidate in candidates where Self.isRunnable(at: candidate, fileManager: fileManager) {
            return candidate
        }
        throw ModelDownloadError.cliNotFound(source)
    }
}

struct ModelDownloadProgressParser {
    private static let percentagePattern = try? NSRegularExpression(
        pattern: #"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%"#
    )

    private var pending = ""

    mutating func consume(_ chunk: String) -> Double? {
        if let first = chunk.first, first.isNumber {
            let trailingNumber = Self.trailingNumericSuffix(in: pending)
            let leadingNumber = chunk.prefix { $0.isNumber }
            if trailingNumber.filter({ $0.isNumber }).count + leadingNumber.count > 3 {
                pending.removeLast(trailingNumber.count)
            }
        }
        pending += chunk
        guard let pattern = Self.percentagePattern else { return nil }

        let text = pending as NSString
        let matches = pattern.matches(in: pending, range: NSRange(location: 0, length: text.length))
        var latest: Double?
        var consumedThrough = 0

        for match in matches {
            guard let range = Range(match.range(at: 1), in: pending),
                  let value = Double(pending[range]),
                  value >= 0,
                  value <= 100 else {
                continue
            }
            latest = value
            consumedThrough = match.range.location + match.range.length
        }

        if matches.isEmpty {
            retainPendingSuffix()
        } else {
            let remainder = text.substring(from: min(consumedThrough, text.length))
            pending = Self.partialPercentageSuffix(in: remainder)
        }
        return latest
    }

    mutating func reset() {
        pending.removeAll(keepingCapacity: true)
    }

    private mutating func retainPendingSuffix() {
        let text = pending as NSString
        let length = min(64, text.length)
        pending = text.substring(from: text.length - length)
    }

    private static func partialPercentageSuffix(in text: String) -> String {
        guard let last = text.last, last.isNumber || last == "." else { return "" }
        let token = trailingNumericSuffix(in: text)
        guard token.filter({ $0.isNumber }).count <= 3 else { return "" }
        guard let preceding = text.dropLast(token.count).last else { return String(token) }
        guard preceding.isWhitespace || preceding == "|" || preceding == ":" else { return "" }
        return String(token)
    }

    private static func trailingNumericSuffix(in text: String) -> Substring {
        let count = text.reversed().prefix { $0.isNumber || $0 == "." }.count
        return text.suffix(count)
    }
}

@MainActor
final class ModelDownloadManager: ObservableObject {
    enum State: Equatable {
        case idle
        case downloading
        case cancelling
        case scanning
        case completed
        case cancelled
        case failed(String)

        var isActive: Bool {
            switch self {
            case .downloading, .cancelling, .scanning: true
            case .idle, .completed, .cancelled, .failed: false
            }
        }
    }

    @Published private(set) var state: State = .idle
    @Published private(set) var progress: Double?
    @Published private(set) var statusMessage = "Ready to download."
    @Published private(set) var targetDirectory: URL?
    @Published private(set) var completedModel: LocalModel?
    @Published private(set) var completedKind: ModelDownloadKind?

    let modelLibrary: ModelLibrary
    private let logStore: LogStore
    private let environment: [String: String]
    private let fileManager: FileManager
    private let outputQueue = DispatchQueue(label: "com.qwen4metal.studio.model-download-output")

    private var process: Process?
    private var outputPipe: Pipe?
    private var progressParser = ModelDownloadProgressParser()
    private var activeSource: ModelDownloadSource?
    private var cancelRequested = false

    private static let logSource = "model-download"

    init(
        modelLibrary: ModelLibrary,
        logStore: LogStore,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) {
        self.modelLibrary = modelLibrary
        self.logStore = logStore
        self.environment = environment
        self.fileManager = fileManager
    }

    var isActive: Bool { state.isActive }

    func reset() {
        guard !isActive, process == nil else { return }
        state = .idle
        progress = nil
        statusMessage = "Ready to download."
        targetDirectory = nil
        completedModel = nil
        completedKind = nil
        activeSource = nil
    }

    func start(_ request: ModelDownloadRequest) throws {
        guard !isActive, process == nil else {
            throw ModelDownloadError.alreadyDownloading
        }

        let repository = try ModelDownloadValidator.repositoryID(request.repositoryID)
        let target = try ModelDownloadValidator.targetDirectory(
            folderName: request.folderName,
            modelsDirectory: modelLibrary.modelsDirectory,
            fileManager: fileManager
        )
        let command = try ModelDownloadCommandBuilder.build(
            source: request.source,
            repositoryID: repository,
            targetDirectory: target,
            hfToken: request.hfToken.trimmingCharacters(in: .whitespacesAndNewlines),
            environment: environment,
            fileManager: fileManager
        )

        try fileManager.createDirectory(at: modelLibrary.modelsDirectory, withIntermediateDirectories: true)

        cancelRequested = false
        activeSource = request.source
        progressParser.reset()
        progress = 0
        targetDirectory = target
        completedModel = nil
        completedKind = request.kind
        state = .downloading
        statusMessage = "Downloading \(repository) from \(request.source.title)…"

        let newProcess = Process()
        newProcess.executableURL = command.executableURL
        newProcess.arguments = command.arguments
        newProcess.environment = command.environment

        let pipe = Pipe()
        newProcess.standardOutput = pipe
        newProcess.standardError = pipe
        let outputQueue = self.outputQueue
        newProcess.terminationHandler = { [weak self] terminatedProcess in
            let identifier = ObjectIdentifier(terminatedProcess)
            let exitCode = terminatedProcess.terminationStatus
            outputQueue.async { [weak self] in
                guard let self else { return }
                Task { @MainActor in
                    self.finishTermination(identifier: identifier, exitCode: exitCode)
                }
            }
        }

        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            outputQueue.async { [weak self] in
                guard let self else { return }
                Task { @MainActor in
                    if data.isEmpty {
                        self.finishOutput()
                    } else {
                        self.ingest(data)
                    }
                }
            }
        }

        do {
            try newProcess.run()
        } catch {
            pipe.fileHandleForReading.readabilityHandler = nil
            try? pipe.fileHandleForReading.close()
            try? pipe.fileHandleForWriting.close()
            var message = "The \(request.source.title) download could not start: \(error.localizedDescription)"
            message += " (\(request.source.executableName): \(EngineLocator.abbreviatingHome(command.executableURL.path)))"
            state = .failed(message)
            statusMessage = message
            logStore.append(line: message, source: Self.logSource, level: .error)
            throw ModelDownloadError.processStartFailed(error.localizedDescription)
        }

        process = newProcess
        outputPipe = pipe
        logStore.append(
            line: "Starting \(request.source.title) download: \(command.commandLine)",
            source: Self.logSource,
            level: .info
        )
        logStore.append(
            line: "Download process started with PID \(newProcess.processIdentifier).",
            source: Self.logSource,
            level: .debug
        )
    }

    func cancel() async {
        guard state == .downloading, let runningProcess = process else { return }
        cancelRequested = true
        state = .cancelling
        statusMessage = "Cancelling download…"
        logStore.append(line: "Cancelling model download; sending SIGTERM.", source: Self.logSource, level: .warning)

        if runningProcess.isRunning {
            kill(runningProcess.processIdentifier, SIGTERM)
        }

        let gracefulDeadline = Date().addingTimeInterval(3)
        while runningProcess.isRunning && Date() < gracefulDeadline {
            try? await Task.sleep(for: .milliseconds(100))
        }

        if runningProcess.isRunning {
            logStore.append(line: "Download did not stop gracefully; sending SIGKILL.", source: Self.logSource, level: .warning)
            kill(runningProcess.processIdentifier, SIGKILL)

            let forcedDeadline = Date().addingTimeInterval(2)
            while runningProcess.isRunning && Date() < forcedDeadline {
                try? await Task.sleep(for: .milliseconds(100))
            }
        }

        if runningProcess.isRunning {
            statusMessage = "The download process is still stopping."
            return
        }

        finishTermination(
            identifier: ObjectIdentifier(runningProcess),
            exitCode: runningProcess.terminationStatus
        )
    }

    private func ingest(_ data: Data) {
        guard !data.isEmpty, process != nil else { return }
        // The parser reports a percentage (0-100); `progress` is a fraction.
        if let percent = progressParser.consume(String(decoding: data, as: UTF8.self)) {
            self.progress = min(max(percent / 100, 0), 1)
        }

        // tqdm uses carriage returns for in-place updates. LogStore is line-oriented,
        // so normalize them while preserving the original UTF-8 byte boundaries.
        let normalized = Data(data.map { $0 == 0x0D ? 0x0A : $0 })
        logStore.append(normalized, source: Self.logSource)
    }

    private func finishOutput() {
        logStore.append(Data([0x0A]), source: Self.logSource)
    }

    private func finishTermination(identifier: ObjectIdentifier, exitCode: Int32) {
        guard let terminatedProcess = process,
              ObjectIdentifier(terminatedProcess) == identifier else {
            return
        }

        if let pipe = outputPipe {
            pipe.fileHandleForReading.readabilityHandler = nil
            try? pipe.fileHandleForReading.close()
            try? pipe.fileHandleForWriting.close()
        }
        process = nil
        outputPipe = nil
        finishOutput()

        if cancelRequested || state == .cancelling {
            progress = nil
            state = .cancelled
            statusMessage = "Download cancelled."
            logStore.append(line: "Model download cancelled.", source: Self.logSource, level: .warning)
            return
        }

        guard exitCode == 0 else {
            let message = "The \(activeSource?.title ?? "model") download exited with code \(exitCode). See Logs for details."
            state = .failed(message)
            statusMessage = message
            logStore.append(line: message, source: Self.logSource, level: .error)
            return
        }

        progress = 1
        state = .scanning
        statusMessage = "Download complete. Scanning the model library…"
        logStore.append(line: "Download completed successfully.", source: Self.logSource, level: .success)

        let completedTarget = targetDirectory
        Task { @MainActor [weak self] in
            guard let self else { return }
            while self.modelLibrary.isScanning {
                try? await Task.sleep(for: .milliseconds(50))
            }
            await self.modelLibrary.scan()

            guard let completedTarget else { return }
            let model = self.modelLibrary.models.first {
                $0.path.standardizedFileURL == completedTarget.standardizedFileURL
            }
            self.completedModel = model
            self.state = .completed
            if let model {
                if model.completeness.isReady {
                    self.statusMessage = "\(model.name) is ready to use."
                } else {
                    self.statusMessage = "Download complete, but \(model.name) needs attention: \(model.completeness.title)."
                }
            } else {
                self.statusMessage = "Download complete, but Studio could not recognize a supported model in this folder. See Logs."
            }
        }
    }
}

enum ModelDownloadError: LocalizedError, Equatable {
    case invalidRepositoryID
    case invalidFolderName
    case targetOutsideModelsDirectory
    case targetNotDirectory
    case cliNotFound(ModelDownloadSource)
    case alreadyDownloading
    case processStartFailed(String)

    var errorDescription: String? {
        switch self {
        case .invalidRepositoryID:
            "Enter a repository ID in namespace/name form using letters, numbers, dots, underscores, or hyphens."
        case .invalidFolderName:
            "Enter a single local folder name without slashes or path components."
        case .targetOutsideModelsDirectory:
            "Downloads must target a folder directly inside the resolved models directory."
        case .targetNotDirectory:
            "The target already exists and is not a regular model directory."
        case .cliNotFound(let source):
            "The \(source.title) CLI (`\(source.executableName)`) was not found in PATH or common install locations. \(source.installationHint)"
        case .alreadyDownloading:
            "Another model download is already running."
        case .processStartFailed(let message):
            "The download process could not start: \(message)"
        }
    }
}

private enum ModelDownloadShellEscape {
    static func quote(_ value: String) -> String {
        let safe = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-")
        if value.unicodeScalars.allSatisfy(safe.contains) {
            return value
        }
        return "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
