import Combine
import Darwin
import Foundation

struct EngineLaunchCommand: Equatable, Sendable {
    let executableURL: URL
    let arguments: [String]
    let environment: [String: String]

    var commandLine: String {
        let executable = ShellEscape.quote(executableURL.path)
        let arguments = self.arguments.map(ShellEscape.quote).joined(separator: " ")
        // The engine enables strict math whenever MOMETAL_STRICT_MATH is present, so the
        // variable is only included in the preview when strict math is actually enabled.
        let strictPrefix = environment["MOMETAL_STRICT_MATH"].map { "\(ShellEscape.quote("MOMETAL_STRICT_MATH=\($0)")) " } ?? ""
        return "\(strictPrefix)\(executable) \(arguments)"
    }
}

enum EngineCommandBuilder {
    static func build(
        configuration: EngineConfiguration,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> EngineLaunchCommand {
        guard !configuration.enginePath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw EngineLaunchError.emptyEnginePath
        }
        guard !configuration.modelPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw EngineLaunchError.emptyModelPath
        }
        guard (1...65_535).contains(configuration.port) else {
            throw EngineLaunchError.invalidPort(configuration.port)
        }
        guard configuration.maxSequenceLength >= 0 else {
            throw EngineLaunchError.invalidContextLength(configuration.maxSequenceLength)
        }
        guard [4, 8, 16].contains(configuration.kvBits) else {
            throw EngineLaunchError.invalidKVBits(configuration.kvBits)
        }
        guard configuration.mtpDepth >= 0 else {
            throw EngineLaunchError.invalidMTPDepth(configuration.mtpDepth)
        }
        guard configuration.loopDepth >= 0 else {
            throw EngineLaunchError.invalidLoopDepth(configuration.loopDepth)
        }
        guard configuration.sparseKVBudget >= 0 else {
            throw EngineLaunchError.invalidSparseKVBudget(configuration.sparseKVBudget)
        }
        guard configuration.maxDiskCacheGB >= 0 else {
            throw EngineLaunchError.invalidDiskCacheLimit(configuration.maxDiskCacheGB)
        }
        guard configuration.minCacheTokens >= 0 else {
            throw EngineLaunchError.invalidMinCacheTokens(configuration.minCacheTokens)
        }

        var arguments = [
            "serve",
            "--model", configuration.expandedModelPath,
            "--host", "127.0.0.1",
            "--port", String(configuration.port),
            "--kv-bits", String(configuration.kvBits)
        ]
        // Auto context: no --max-seq, so the engine uses the model default.
        if configuration.maxSequenceLength != EngineConfiguration.autoContextLength {
            arguments += ["--max-seq", String(configuration.maxSequenceLength)]
        }

        switch configuration.dflashMode {
        case .auto:
            arguments += ["--dflash", "auto"]
        case .off:
            arguments += ["--no-dflash"]
        case .custom:
            let path = try requiredCustomPath(configuration.dflashPath, kind: "DFlash 2")
            arguments += ["--dflash", path]
        }

        switch configuration.mtpMode {
        case .auto:
            arguments += ["--mtp", "auto"]
        case .off:
            arguments += ["--mtp", "off"]
        case .custom:
            let path = try requiredCustomPath(configuration.mtpPath, kind: "MTP")
            arguments += ["--mtp", path]
        }
        if configuration.mtpDepth > 0 {
            arguments += ["--mtp-depth", String(configuration.mtpDepth)]
        }

        switch configuration.loopMode {
        case .auto:
            arguments += ["--loop"]
            if configuration.loopDepth > 0 {
                arguments += ["--loop-depth", String(configuration.loopDepth)]
            }
        case .off:
            break
        case .custom:
            let path = try requiredCustomPath(configuration.loopPath, kind: "Loop adapter")
            arguments += ["--loop", path]
            if configuration.loopDepth > 0 {
                arguments += ["--loop-depth", String(configuration.loopDepth)]
            }
        }

        if !configuration.pldEnabled {
            arguments += ["--no-pld"]
        }

        switch configuration.aneMode {
        case .auto:
            arguments += ["--ane-models", "auto"]
        case .off:
            arguments += ["--ane-models", "off"]
        case .custom:
            let path = try requiredCustomPath(configuration.anePath, kind: "ANE")
            arguments += ["--ane-models", path]
        }

        let trimmedANETag = configuration.aneTag.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedANETag.isEmpty, trimmedANETag.lowercased() != "auto" {
            arguments += ["--ane-tag", trimmedANETag]
        }
        if !configuration.aneShare {
            arguments += ["--no-ane-share"]
        }

        // --sparse-kv-budget is deliberately not passed: the engine ignores it
        // for Qwen4, the only family this studio launches.

        let trimmedCacheDir = configuration.cacheDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedCacheDir.isEmpty {
            arguments += ["--cache-dir", EngineLocator.expandedPath(trimmedCacheDir)]
            if configuration.maxDiskCacheGB != 6 {
                arguments += ["--max-disk-cache-gb", String(configuration.maxDiskCacheGB)]
            }
            if configuration.minCacheTokens != 1_024 {
                arguments += ["--min-cache-tokens", String(configuration.minCacheTokens)]
            }
        }

        let trimmedCorsOrigin = configuration.corsOrigin.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedCorsOrigin.isEmpty {
            arguments += ["--cors-origin", trimmedCorsOrigin]
        }
        if !configuration.keepWarm {
            arguments += ["--no-keep-warm"]
        }

        let trimmedModelName = configuration.modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedModelName.isEmpty {
            arguments += ["--model-name", trimmedModelName]
        }

        var launchEnvironment = environment
        // The engine enables strict math whenever the variable is present, so it must be
        // removed entirely when strict math is disabled (setting "0" would still enable it).
        if configuration.strictMath {
            launchEnvironment["MOMETAL_STRICT_MATH"] = "1"
        } else {
            launchEnvironment.removeValue(forKey: "MOMETAL_STRICT_MATH")
        }
        let trimmedAPIKey = configuration.apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedAPIKey.isEmpty {
            launchEnvironment["MOMETAL_API_KEY"] = trimmedAPIKey
        } else {
            launchEnvironment.removeValue(forKey: "MOMETAL_API_KEY")
        }

        return EngineLaunchCommand(
            executableURL: EngineLocator.expandedURL(configuration.enginePath),
            arguments: arguments,
            environment: launchEnvironment
        )
    }

    private static func requiredCustomPath(_ path: String, kind: String) throws -> String {
        let expanded = EngineLocator.expandedPath(path)
        guard !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw EngineLaunchError.missingCustomPath(kind)
        }
        return expanded
    }
}

enum EngineLaunchError: LocalizedError, Equatable {
    case emptyEnginePath
    case emptyModelPath
    case invalidPort(Int)
    case invalidContextLength(Int)
    case invalidKVBits(Int)
    case invalidMTPDepth(Int)
    case invalidLoopDepth(Int)
    case invalidSparseKVBudget(Int)
    case invalidDiskCacheLimit(Int)
    case invalidMinCacheTokens(Int)
    case missingCustomPath(String)
    case executableNotFound(String)
    case alreadyRunning(Int32?)
    case processStartFailed(String)
    case stopTimedOut

    var errorDescription: String? {
        switch self {
        case .emptyEnginePath:
            "Choose a qwen4-metal4 executable in Settings."
        case .emptyModelPath:
            "Choose a model folder in Settings or Models."
        case .invalidPort(let port):
            "The port must be between 1 and 65535 (received \(port))."
        case .invalidContextLength(let length):
            "The context length must be greater than zero (received \(length))."
        case .invalidKVBits(let bits):
            "KV precision must be 4, 8, or 16 bits (received \(bits))."
        case .invalidMTPDepth(let depth):
            "MTP depth cannot be negative (received \(depth))."
        case .invalidLoopDepth(let depth):
            "Loop depth cannot be negative (received \(depth))."
        case .invalidSparseKVBudget(let budget):
            "Sparse KV budget cannot be negative (received \(budget))."
        case .invalidDiskCacheLimit(let limit):
            "Disk cache limit cannot be negative (received \(limit)) GiB."
        case .invalidMinCacheTokens(let tokens):
            "Minimum cache tokens cannot be negative (received \(tokens))."
        case .missingCustomPath(let kind):
            "Choose a custom \(kind) folder or select Auto/Off."
        case .executableNotFound(let path):
            "The engine executable was not found at \(path)."
        case .alreadyRunning(let pid):
            if let pid {
                "Another Studio engine instance is already running (PID \(pid))."
            } else {
                "Another Studio engine instance is already running."
            }
        case .processStartFailed(let message):
            "The engine could not be started: \(message)"
        case .stopTimedOut:
            "The engine did not exit after being terminated."
        }
    }
}

private enum ShellEscape {
    static func quote(_ value: String) -> String {
        let safe = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-")
        if value.unicodeScalars.allSatisfy(safe.contains) {
            return value
        }
        return "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}

@MainActor
final class EngineSupervisor: ObservableObject {
    enum RunState: Equatable, Sendable {
        case stopped
        case starting
        case running
        case stopping
        case failed(String)

        var isActive: Bool {
            switch self {
            case .starting, .running, .stopping: true
            case .stopped, .failed: false
            }
        }

        var title: String {
            switch self {
            case .stopped: "Stopped"
            case .starting: "Starting"
            case .running: "Running"
            case .stopping: "Stopping"
            case .failed: "Needs attention"
            }
        }
    }

    @Published private(set) var state: RunState = .stopped
    @Published private(set) var pid: pid_t?

    private let logStore: LogStore
    private let fileManager: FileManager
    private var process: Process?
    private var outputPipe: Pipe?
    private var processLock: EngineProcessLock?

    /// Launch progress driven by the engine's own startup output.
    @Published private(set) var launchCompletedSteps = 0
    @Published private(set) var launchStepCount = 0
    @Published private(set) var launchStartedAt: Date?
    private var launchConfiguration = EngineConfiguration()
    /// Tail of the previous output chunk, so a marker split across two reads
    /// is still matched.
    private var launchOutputTail = ""

    init(logStore: LogStore, fileManager: FileManager = .default) {
        self.logStore = logStore
        self.fileManager = fileManager
    }

    func start(configuration: EngineConfiguration) async throws {
        guard !state.isActive, process == nil else {
            throw EngineLaunchError.alreadyRunning(pid)
        }

        state = .starting
        logStore.append(line: "Preparing qwen4-metal4 on port \(configuration.port).", source: "studio", level: .info)

        do {
            let command = try EngineCommandBuilder.build(configuration: configuration)
            guard fileManager.isExecutableFile(atPath: command.executableURL.path) else {
                throw EngineLaunchError.executableNotFound(command.executableURL.path)
            }

            let lock = EngineProcessLock()
            try lock.acquire(at: lockFileURL())

            let newProcess = Process()
            newProcess.executableURL = command.executableURL
            newProcess.arguments = command.arguments
            newProcess.environment = command.environment

            let pipe = Pipe()
            newProcess.standardOutput = pipe
            newProcess.standardError = pipe

            newProcess.terminationHandler = { [weak self] terminatedProcess in
                let identifier = ObjectIdentifier(terminatedProcess)
                let exitCode = terminatedProcess.terminationStatus
                Task { @MainActor [weak self] in
                    self?.finishTermination(identifier: identifier, exitCode: exitCode)
                }
            }

            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                guard !data.isEmpty else {
                    handle.readabilityHandler = nil
                    return
                }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.logStore.append(data, source: "engine")
                    self.advanceLaunchProgress(for: data)
                }
            }

            do {
                try newProcess.run()
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                lock.release()
                throw EngineLaunchError.processStartFailed(error.localizedDescription)
            }

            launchConfiguration = configuration
            launchCompletedSteps = 0
            launchStepCount = EngineLaunchProgress.applicableSteps(for: configuration).count
            launchOutputTail = ""
            launchStartedAt = Date()

            processLock = lock
            process = newProcess
            outputPipe = pipe
            pid = newProcess.processIdentifier
            state = .starting
            logStore.append(
                line: "Engine process started with PID \(newProcess.processIdentifier); waiting for /health.",
                source: "studio",
                level: .success
            )
        } catch {
            if process == nil {
                processLock?.release()
                processLock = nil
            }
            pid = nil
            state = .failed(error.localizedDescription)
            logStore.append(line: error.localizedDescription, source: "studio", level: .error)
            throw error
        }
    }

    func stop() async throws {
        guard let runningProcess = process else {
            if let adoptedPID = pid, state.isActive {
                state = .stopping
                await stopAdopted(adoptedPID)
            } else {
            state = .stopped
            pid = nil
            processLock?.release()
            processLock = nil
            }
            return
        }

        if !runningProcess.isRunning {
            finishTermination(
                identifier: ObjectIdentifier(runningProcess),
                exitCode: runningProcess.terminationStatus
            )
            return
        }

        state = .stopping
        logStore.append(line: "Requesting engine shutdown.", source: "studio", level: .info)
        runningProcess.terminate()

        let gracefulDeadline = Date().addingTimeInterval(6)
        while runningProcess.isRunning && Date() < gracefulDeadline {
            try? await Task.sleep(for: .milliseconds(100))
        }

        if runningProcess.isRunning {
            logStore.append(line: "Engine did not stop gracefully; sending SIGKILL.", source: "studio", level: .warning)
            kill(runningProcess.processIdentifier, SIGKILL)

            let forcedDeadline = Date().addingTimeInterval(2)
            while runningProcess.isRunning && Date() < forcedDeadline {
                try? await Task.sleep(for: .milliseconds(100))
            }
        }

        if runningProcess.isRunning {
            state = .failed(EngineLaunchError.stopTimedOut.localizedDescription)
            throw EngineLaunchError.stopTimedOut
        }

        finishTermination(
            identifier: ObjectIdentifier(runningProcess),
            exitCode: runningProcess.terminationStatus
        )
    }

    func markRunning() {
        guard state == .starting, process?.isRunning == true else { return }
        state = .running
        logStore.append(line: "Engine is ready.", source: "studio", level: .success)
    }

    private func advanceLaunchProgress(for data: Data) {
        guard state == .starting, launchStepCount > 0 else { return }
        let text = launchOutputTail + String(decoding: data, as: UTF8.self)
        launchOutputTail = String(text.suffix(64))
        launchCompletedSteps = EngineLaunchProgress.completedSteps(
            in: text,
            configuration: launchConfiguration,
            after: launchCompletedSteps
        )
    }

    /// The engine answers on the configured port but this session did not
    /// launch it (for example Studio was relaunched while the engine from the
    /// previous session kept running). Adopt it so the UI shows the real
    /// state and Stop can terminate it by PID.
    func adoptRunning(pid externalPID: Int32?) {
        guard !state.isActive, process == nil else { return }
        pid = externalPID
        state = .running
        logStore.append(
            line: externalPID.map { "Using an engine that is already running (PID \($0))." }
                ?? "Using an engine that is already running.",
            source: "studio",
            level: .info
        )
    }

    /// The adopted engine went away without Studio stopping it.
    func markExternalEngineGone() {
        guard state == .running, process == nil, pid != nil else { return }
        pid = nil
        state = .stopped
        logStore.append(line: "The running engine is no longer reachable.", source: "studio", level: .warning)
    }

    /// Kills an adopted engine that Studio does not own as a child process.
    private func stopAdopted(_ targetPID: Int32) async {
        kill(targetPID, SIGTERM)
        let deadline = Date().addingTimeInterval(8)
        while Date() < deadline, kill(targetPID, 0) == 0 {
            try? await Task.sleep(for: .milliseconds(100))
        }
        if kill(targetPID, 0) == 0 {
            logStore.append(line: "Engine did not stop gracefully; sending SIGKILL.", source: "studio", level: .warning)
            kill(targetPID, SIGKILL)
        }
        pid = nil
        state = .stopped
        logStore.append(line: "Engine stopped.", source: "studio", level: .info)
    }

    func restart(configuration: EngineConfiguration) async throws {
        try await stop()
        try await start(configuration: configuration)
    }

    func stopForAppTermination() {
        guard let process, process.isRunning else { return }
        logStore.append(line: "Studio is quitting; terminating the engine.", source: "studio", level: .info)
        process.terminate()
    }

    private func finishTermination(identifier: ObjectIdentifier, exitCode: Int32) {
        guard let currentProcess = process, ObjectIdentifier(currentProcess) == identifier else { return }

        if let pipe = outputPipe {
            pipe.fileHandleForReading.readabilityHandler = nil
            try? pipe.fileHandleForReading.close()
            try? pipe.fileHandleForWriting.close()
        }

        process = nil
        outputPipe = nil
        pid = nil
        launchStartedAt = nil
        processLock?.release()
        processLock = nil

        let wasStopping = state == .stopping
        if wasStopping || exitCode == 0 {
            state = .stopped
            logStore.append(line: "Engine stopped.", source: "studio", level: .info)
        } else {
            let message = "Engine exited with code \(exitCode)."
            state = .failed(message)
            logStore.append(line: message, source: "studio", level: .error)
        }
    }

    private func lockFileURL() throws -> URL {
        let supportDirectory = try fileManager.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        return supportDirectory
            .appendingPathComponent("com.qwen4metal.studio", isDirectory: true)
            .appendingPathComponent("engine.lock")
    }
}

private final class EngineProcessLock {
    private var descriptor: Int32 = -1

    func acquire(at url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )

        descriptor = url.withUnsafeFileSystemRepresentation { pointer in
            guard let pointer else { return -1 }
            return Darwin.open(pointer, O_CREAT | O_RDWR, 0o600)
        }

        guard descriptor >= 0 else {
            throw EngineLaunchError.processStartFailed("Unable to open the engine lock file.")
        }

        // The engine child must not inherit the lock, otherwise the lock would
        // outlive this Studio process for as long as the engine runs.
        fcntl(descriptor, F_SETFD, FD_CLOEXEC)

        guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
            let existingPID = readPID()
            close(descriptor)
            descriptor = -1
            throw EngineLaunchError.alreadyRunning(existingPID)
        }

        _ = ftruncate(descriptor, 0)
        _ = lseek(descriptor, 0, SEEK_SET)
        let pidData = Data("\(getpid())".utf8)
        let bytesWritten = pidData.withUnsafeBytes { bytes in
            write(descriptor, bytes.baseAddress, pidData.count)
        }
        if bytesWritten != pidData.count {
            release()
            throw EngineLaunchError.processStartFailed("Unable to write the engine PID lock.")
        }
    }

    func release() {
        guard descriptor >= 0 else { return }
        _ = flock(descriptor, LOCK_UN)
        close(descriptor)
        descriptor = -1
    }

    deinit {
        release()
    }

    private func readPID() -> Int32? {
        _ = lseek(descriptor, 0, SEEK_SET)
        var buffer = [UInt8](repeating: 0, count: 64)
        let count = buffer.withUnsafeMutableBytes { bytes in
            read(descriptor, bytes.baseAddress, bytes.count)
        }
        guard count > 0 else { return nil }
        return Int32(String(decoding: buffer.prefix(count), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines))
    }
}
