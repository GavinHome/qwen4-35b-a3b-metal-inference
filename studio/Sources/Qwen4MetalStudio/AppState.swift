import Combine
import Foundation

struct ChatItem: Identifiable, Equatable {
    let id: UUID
    let role: ChatMessage.Role
    var content: String
    var reasoning: String = ""
    var isStreaming: Bool = false

    init(id: UUID = UUID(), role: ChatMessage.Role, content: String, reasoning: String = "", isStreaming: Bool = false) {
        self.id = id
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.isStreaming = isStreaming
    }
}

@MainActor
final class AppState: ObservableObject {
    @Published var configuration: EngineConfiguration {
        didSet {
            configurationStore.save(configuration)
            if engine.state.isActive {
                restartRequired = true
            }
        }
    }

    @Published private(set) var health: HealthResponse?
    @Published private(set) var status: EngineStatusResponse?
    @Published private(set) var stats: EngineStatsResponse?
    @Published private(set) var remoteModels: [EngineModel] = []
    @Published private(set) var isRefreshing = false
    @Published private(set) var lastRefreshDate: Date?
    @Published private(set) var lastHealthError: String?
    @Published private(set) var restartRequired = false

    /// Collapsible Logs section on the single page. Defaults are applied by
    /// the engine state observer: expanded while running, collapsed otherwise.
    @Published var isLogsExpanded = false

    @Published private(set) var chatItems: [ChatItem] = []
    @Published private(set) var isStreaming = false
    @Published var chatError: String?
    @Published private(set) var lastSelectedModelName: String?

    let logStore: LogStore
    let modelLibrary: ModelLibrary
    let modelDownloadManager: ModelDownloadManager
    let engine: EngineSupervisor
    let lastRunStore = LastRunSnapshotStore()

    private let configurationStore: ConfigurationStore
    private let modelProfiles = ModelProfileStore()
    private let client = EngineClient()
    private var monitorTask: Task<Void, Never>?
    private var activeChatStream: ChatStream?
    private var dependencyCancellables = Set<AnyCancellable>()

    init(
        configurationStore: ConfigurationStore = ConfigurationStore(),
        logStore: LogStore = LogStore(),
        modelLibrary: ModelLibrary = ModelLibrary(),
        modelDownloadManager: ModelDownloadManager? = nil
    ) {
        self.configurationStore = configurationStore
        self.logStore = logStore
        self.modelLibrary = modelLibrary
        self.modelDownloadManager = modelDownloadManager
            ?? ModelDownloadManager(modelLibrary: modelLibrary, logStore: logStore)
        self.engine = EngineSupervisor(logStore: logStore)
        self.configuration = configurationStore.load()

        logStore.append(line: "Qwen4 Metal Studio is ready.", source: "studio", level: .success)
        logStore.append(
            line: "Engine executable: \(EngineLocator.abbreviatingHome(EngineLocator.expandedPath(configuration.enginePath)))",
            source: "studio",
            level: .debug
        )
        logStore.append(
            line: "Models folder: \(EngineLocator.abbreviatingHome(modelLibrary.modelsDirectory.path)).",
            source: "studio",
            level: .debug
        )

        observeDependencies()
        startMonitoring()
    }

    deinit {
        monitorTask?.cancel()
        activeChatStream?.cancel()
    }

    /// Starts the periodic refresh loop. Called after init completes to avoid
    /// a Swift 6 task-deallocation crash when `async let` scopes finish inside
    /// a Task created during uninitialized `self` access.
    func startMonitoring() {
        guard monitorTask == nil else { return }
        monitorTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                await self?.refresh()
                try? await Task.sleep(for: .seconds(3))
            }
        }
        Task { @MainActor [weak self] in
            await self?.modelLibrary.scan()
        }
    }

    var engineState: EngineSupervisor.RunState { engine.state }
    /// Startup phases finished so far and the total for the current launch.
    var launchCompletedSteps: Int { engine.launchCompletedSteps }
    var launchStepCount: Int { engine.launchStepCount }
    var enginePID: pid_t? { engine.pid }
    var apiBaseURL: URL { configuration.baseURL }

    /// PID of the process listening on the engine port, if any. Used only to
    /// label and stop an engine that this session did not launch.
    private func enginePID(on baseURL: URL) -> Int32? {
        guard let port = baseURL.port else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        process.arguments = ["-nP", "-t", "-iTCP:\(port)", "-sTCP:LISTEN"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        do {
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return Int32(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        } catch {
            return nil
        }
    }

    /// The engine supervisor, model library, and download manager publish on
    /// their own objects. Forward their changes so every view bound to
    /// `AppState` (including the single-page ServerView) stays reactive, and
    /// apply the default Logs section visibility on engine transitions.
    private func observeDependencies() {
        for cancellable in [
            engine.objectWillChange,
            modelLibrary.objectWillChange,
            modelDownloadManager.objectWillChange,
        ].map({ publisher in
            publisher.sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    self?.objectWillChange.send()
                    self?.clearSelectionIfModelIsMissing()
                }
            }
        }) {
            dependencyCancellables.insert(cancellable)
        }

        engine.objectWillChange.sink { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.applyDefaultLogVisibility()
            }
        }
        .store(in: &dependencyCancellables)
    }

    private func applyDefaultLogVisibility() {
        switch engine.state {
        case .running, .starting: isLogsExpanded = true
        case .stopped, .failed: isLogsExpanded = false
        case .stopping: break
        }
    }

    func startEngine() async {
        do {
            if (try? await client.health(baseURL: apiBaseURL, apiKey: configuration.apiKey)) != nil {
                throw EngineLaunchError.alreadyRunning(engine.pid)
            }
            try await engine.start(configuration: configuration)
            restartRequired = false
            await refresh()
        } catch {
            logStore.append(line: error.localizedDescription, source: "studio", level: .error)
        }
    }

    func stopEngine() async {
        do {
            try await engine.stop()
            health = nil
            status = nil
            stats = nil
            remoteModels = []
            lastHealthError = nil
        } catch {
            logStore.append(line: error.localizedDescription, source: "studio", level: .error)
        }
    }

    func restartEngine() async {
        do {
            try await engine.restart(configuration: configuration)
            restartRequired = false
            await refresh()
        } catch {
            logStore.append(line: error.localizedDescription, source: "studio", level: .error)
        }
    }

    func toggleEngine() async {
        if engine.state.isActive {
            await stopEngine()
        } else {
            await startEngine()
        }
    }

    func refresh() async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }

        let baseURL = apiBaseURL
        let apiKey = configuration.apiKey

        do {
            let response = try await client.health(baseURL: baseURL, apiKey: apiKey)
            health = response
            engine.markRunning()
            if engine.state == .stopped { engine.adoptRunning(pid: enginePID(on: baseURL)) }
            lastHealthError = nil
            lastRefreshDate = Date()
        } catch {
            engine.markExternalEngineGone()
            health = nil
            status = nil
            stats = nil
            remoteModels = []
            lastHealthError = error.localizedDescription
            return
        }

        // Sequential calls avoid the Swift 6 `async let` task-deallocation crash
        // that occurs when these are cancelled mid-flight from a parent Task.
        do { status = try await client.status(baseURL: baseURL, apiKey: apiKey) } catch { status = nil }
        do { stats = try await client.stats(baseURL: baseURL, apiKey: apiKey) } catch { stats = nil }
        do { remoteModels = try await client.models(baseURL: baseURL, apiKey: apiKey) } catch { remoteModels = [] }
        lastRefreshDate = Date()

        if health != nil {
            lastRunStore.record(health: health, status: status, stats: stats)
        }
    }

    func updateConfiguration(_ update: (inout EngineConfiguration) -> Void) {
        var copy = configuration
        update(&copy)
        guard copy != configuration else { return }
        let wasRunning = engine.state.isActive
        configuration = copy
        let expandedPath = copy.expandedModelPath
        if !expandedPath.isEmpty {
            modelProfiles.save(ModelLaunchProfile(from: copy), for: expandedPath)
        }
        logStore.append(
            line: wasRunning
                ? "Configuration changed. Restart the engine to apply it."
                : "Configuration saved.",
            source: "studio",
            level: wasRunning ? .warning : .info
        )
    }

    func apply(_ preset: EnginePreset) {
        updateConfiguration { $0 = preset.applying(to: $0) }
        logStore.append(line: "Applied \(preset.title) preset.", source: "studio", level: .info)
    }

    func resetConfiguration() {
        configurationStore.reset()
        configuration = EngineConfiguration()
        restartRequired = engine.state.isActive
        logStore.append(line: "Restored default configuration.", source: "studio", level: .info)
    }

    func useMainModel(_ model: LocalModel) {
        guard model.isUsableAsMainModel else { return }
        let remembered = modelProfiles.profile(for: model.path.path)
        updateConfiguration {
            $0.modelPath = model.path.path
            $0.modelName = model.name
            if let remembered {
                remembered.applying(to: &$0)
            }
        }
        lastSelectedModelName = model.name
        logStore.append(line: "Selected main model \(model.name).", source: "studio", level: .success)
        if remembered != nil {
            logStore.append(line: "Applied remembered configuration for \(model.name).", source: "studio", level: .info)
        }
    }

    func clearLastSelectedModel() {
        lastSelectedModelName = nil
    }

    /// Opens a coding agent in Terminal, pointed at the running engine.
    func launchCodingAgent(_ kind: CodingAgentKind) {
        guard engine.state == .running else {
            logStore.append(line: CodingAgentError.engineNotRunning.localizedDescription, source: "studio", level: .warning)
            return
        }
        do {
            guard let target = CodingAgentLauncher.makeTarget(configuration: configuration, models: remoteModels) else {
                throw EngineClientError.invalidResponse
            }
            try CodingAgentLauncher.launch(kind, target: target, executable: CodingAgentLocator.locate(kind))
            logStore.append(
                line: "Started \(kind.title) on \(target.model) at \(target.endpoint.absoluteString).",
                source: "studio",
                level: .success
            )
        } catch {
            logStore.append(
                line: "\(kind.title) could not be started: \(error.localizedDescription)",
                source: "studio",
                level: .error
            )
        }
    }

    func setModelsFolder(_ url: URL) async {
        await modelLibrary.setModelsDirectory(url)
        logStore.append(
            line: "Models folder set to \(EngineLocator.abbreviatingHome(modelLibrary.modelsDirectory.path)).",
            source: "studio",
            level: .success
        )
        clearSelectionIfModelIsMissing()
    }

    /// After the Models folder changes (or a scan completes) the configured
    /// model may no longer be on disk. Then nothing is selected: the page
    /// shows an empty model rather than a name that cannot be started.
    func clearSelectionIfModelIsMissing() {
        guard modelLibrary.lastScanDate != nil, !modelLibrary.isScanning, modelLibrary.scanError == nil else { return }
        let configured = EngineLocator.expandedURL(configuration.modelPath)
        guard !configuration.modelPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        let wanted = configured.resolvingSymlinksInPath().standardizedFileURL
        guard !modelLibrary.models.contains(where: { $0.id.standardizedFileURL == wanted }) else { return }
        updateConfiguration { $0.modelPath = ""; $0.modelName = "" }
        lastSelectedModelName = nil
        logStore.append(
            line: "The selected model is not in the Models folder; selection cleared.",
            source: "studio",
            level: .warning
        )
    }

    func useDFlashDraft(_ model: LocalModel) {
        guard model.isUsableAsDFlashDraft else { return }
        updateConfiguration {
            $0.dflashMode = .custom
            $0.dflashPath = model.path.path
        }
        logStore.append(line: "Selected DFlash 2 draft \(model.name).", source: "studio", level: .success)
    }

    func useMTPModel(_ model: LocalModel) {
        guard model.kind == .mtp, model.completeness.isReady else { return }
        updateConfiguration {
            $0.mtpMode = .custom
            $0.mtpPath = model.path.path
        }
        logStore.append(line: "Selected MTP adapter \(model.name).", source: "studio", level: .success)
    }

    func sendChat(_ text: String, model: String) async {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isStreaming else { return }

        let history = chatItems
            .filter { !$0.content.isEmpty && ($0.role == .user || $0.role == .assistant) }
            .map { ChatMessage(role: $0.role, content: $0.content) }
        let messages = history + [ChatMessage(role: .user, content: prompt)]
        let assistantID = UUID()

        chatItems.append(ChatItem(role: .user, content: prompt))
        chatItems.append(ChatItem(id: assistantID, role: .assistant, content: "", isStreaming: true))
        isStreaming = true
        chatError = nil

        let request = ChatCompletionRequest(
            model: model,
            messages: messages,
            stream: true,
            maxTokens: 1_024,
            temperature: 0.7,
            streamOptions: .init(includeUsage: true)
        )
        let baseURL = apiBaseURL
        let apiKey = configuration.apiKey

        activeChatStream = client.streamChat(baseURL: baseURL, apiKey: apiKey, request: request) { [weak self] event in
            Task { @MainActor [weak self] in
                self?.handleChatEvent(event, assistantID: assistantID)
            }
        }
    }

    func cancelChat() {
        activeChatStream?.cancel()
    }

    func clearChat() {
        activeChatStream?.cancel()
        activeChatStream = nil
        chatItems.removeAll()
        isStreaming = false
        chatError = nil
    }

    func shutdown() {
        monitorTask?.cancel()
        monitorTask = nil
        activeChatStream?.cancel()
        activeChatStream = nil
        engine.stopForAppTermination()
        logStore.flush()
    }

    private func handleChatEvent(_ event: ChatStreamEvent, assistantID: UUID) {
        guard let index = chatItems.firstIndex(where: { $0.id == assistantID }) else {
            isStreaming = false
            activeChatStream = nil
            return
        }

        switch event {
        case .delta(let text):
            chatItems[index].content += text
        case .reasoning(let text):
            chatItems[index].reasoning += text
        case .finished:
            chatItems[index].isStreaming = false
            isStreaming = false
            activeChatStream = nil
        case .failed(let message):
            chatItems[index].isStreaming = false
            isStreaming = false
            activeChatStream = nil
            chatError = message
            logStore.append(line: "Chat request failed: \(message)", source: "studio", level: .error)
        case .cancelled:
            chatItems[index].isStreaming = false
            isStreaming = false
            activeChatStream = nil
        }
    }
}
