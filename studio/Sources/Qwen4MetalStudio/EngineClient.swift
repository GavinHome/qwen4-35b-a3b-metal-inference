import Foundation

struct HealthResponse: Codable, Equatable, Sendable {
    let status: String
    let arch: String?
    let model: String?
    let position: Int?
    let loaded: Bool?
    let uptimeSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case status, arch, model, position, loaded
        case uptimeSeconds = "uptime_seconds"
    }
}

struct EngineStatusResponse: Codable, Equatable, Sendable {
    struct ModelStatus: Codable, Equatable, Sendable {
        var id: String?
        var arch: String?
        var dir: String?
        var quantization: String?
        var contextLength: Int?
        var kvBytes: Int64?
        var mappedWeightBytes: Int64?
        var loadTimeMs: Double?

        enum CodingKeys: String, CodingKey {
            case id, arch, dir, quantization
            case contextLength = "context_length"
            case kvBytes = "kv_bytes"
            case mappedWeightBytes = "mapped_weight_bytes"
            case loadTimeMs = "load_time_ms"
        }
    }

    struct SpeculationStatus: Codable, Equatable, Sendable {
        var dflash: Bool?
        var mtp: Bool?
        var draftDepth: Int?

        enum CodingKeys: String, CodingKey {
            case dflash, mtp
            case draftDepth = "draft_depth"
        }
    }

    struct GPUStatus: Codable, Equatable, Sendable {
        var name: String?
        var tier: Int?
        var cores: Int?
        var bandwidthGBs: Double?
        var recommendedWorkingSetBytes: Int64?
        var currentAllocatedBytes: Int64?

        enum CodingKeys: String, CodingKey {
        case name, tier, cores
        case bandwidthGBs = "bandwidth_gbs"
            case recommendedWorkingSetBytes = "recommended_working_set_bytes"
            case currentAllocatedBytes = "current_allocated_bytes"
        }
    }

    struct ProcessStatus: Codable, Equatable, Sendable {
        var residentSizeBytes: Int64?
        var residentPeakBytes: Int64?
        var physFootprintBytes: Int64?

        enum CodingKeys: String, CodingKey {
            case residentSizeBytes = "resident_size_bytes"
            case residentPeakBytes = "resident_peak_bytes"
            case physFootprintBytes = "phys_footprint_bytes"
        }
    }

    struct CacheStatus: Codable, Equatable, Sendable {
        var enabled: Bool?
        var maxBytes: Int64?
        var usedBytes: Int64?

        enum CodingKeys: String, CodingKey {
            case enabled
            case maxBytes = "max_bytes"
            case usedBytes = "used_bytes"
        }
    }

    var schemaVersion: Int?
    var status: String?
    var uptimeSeconds: Double?
    var busy: Bool?
    var kvBytesStale: Bool?
    var queuedRequests: Int?
    var activeConnections: Int?
    var cachedPosition: Int?
    var model: ModelStatus?
    var speculation: SpeculationStatus?
    var gpu: GPUStatus?
    var process: ProcessStatus?
    var cache: CacheStatus?

    enum CodingKeys: String, CodingKey {
        case status, busy, model, speculation, gpu, process, cache
        case schemaVersion = "schema_version"
        case uptimeSeconds = "uptime_seconds"
        case kvBytesStale = "kv_bytes_stale"
        case queuedRequests = "queued_requests"
        case activeConnections = "active_connections"
        case cachedPosition = "cached_position"
    }
}

struct EngineStatsResponse: Codable, Equatable, Sendable {
    struct RequestStats: Codable, Equatable, Sendable {
        var total: Int?
        var active: Int?
        var succeeded: Int?
        var failed: Int?
    }

    struct TokenStats: Codable, Equatable, Sendable {
        var prompt: Int?
        var generated: Int?
        var total: Int?
        var prefill: Int?
        var decode: Int?
    }

    struct TimingStats: Codable, Equatable, Sendable {
        var count: Int?
        var sumMs: Double?
        var avgMs: Double?
        var maxMs: Double?

        enum CodingKeys: String, CodingKey {
            case count
            case sumMs = "sum_ms"
            case avgMs = "avg_ms"
            case maxMs = "max_ms"
        }
    }

    struct ThroughputStats: Codable, Equatable, Sendable {
        var prefillTPS: Double?
        var decodeTPS: Double?

        enum CodingKeys: String, CodingKey {
            case prefillTPS = "prefill_tps"
            case decodeTPS = "decode_tps"
        }
    }

    struct SpeculationStats: Codable, Equatable, Sendable {
        var drafted: Int?
        var accepted: Int?
        var acceptanceRate: Double?
        var pldHits: Int?

        enum CodingKeys: String, CodingKey {
            case drafted, accepted
            case acceptanceRate = "acceptance_rate"
            case pldHits = "pld_hits"
        }
    }

    var schemaVersion: Int?
    var window: String?
    var uptimeSeconds: Double?
    var requests: RequestStats?
    var tokens: TokenStats?
    var ttftMs: TimingStats?
    var prefillMs: TimingStats?
    var decodeMs: TimingStats?
    var throughput: ThroughputStats?
    var speculation: SpeculationStats?

    var tokensPerSecond: Double? { throughput?.decodeTPS }
    var prefillTokensPerSecond: Double? { throughput?.prefillTPS }
    var promptTokens: Int? { tokens?.prompt }
    var generatedTokens: Int? { tokens?.generated }
    var activeRequests: Int? { requests?.active }
    var speculationAcceptance: Double? { speculation?.acceptanceRate }

    enum CodingKeys: String, CodingKey {
        case requests, tokens, throughput, speculation, window
        case schemaVersion = "schema_version"
        case uptimeSeconds = "uptime_seconds"
        case ttftMs = "ttft_ms"
        case prefillMs = "prefill_ms"
        case decodeMs = "decode_ms"
    }
}

struct EngineModel: Codable, Identifiable, Equatable, Sendable {
    let id: String
    var object: String?
    var ownedBy: String?
    var created: Int?
    var contextLength: Int?

    enum CodingKeys: String, CodingKey {
        case id, object, created
        case ownedBy = "owned_by"
        case contextLength = "context_length"
    }
}

struct ModelListResponse: Codable, Sendable {
    let object: String?
    let data: [EngineModel]
}

struct ChatMessage: Codable, Hashable, Sendable {
    enum Role: String, Codable, Hashable, Sendable {
        case system
        case user
        case assistant
    }

    let role: Role
    let content: String

    init(role: Role, content: String) {
        self.role = role
        self.content = content
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let rawRole = try container.decode(String.self, forKey: .role)
        guard let decodedRole = Role(rawValue: rawRole) else {
            throw DecodingError.dataCorruptedError(
                forKey: .role,
                in: container,
                debugDescription: "Unsupported chat role: \(rawRole)"
            )
        }
        role = decodedRole
        content = try container.decode(String.self, forKey: .content)
    }

    enum CodingKeys: String, CodingKey {
        case role, content
    }
}

struct ChatCompletionRequest: Codable, Sendable {
    struct StreamOptions: Codable, Sendable {
        let includeUsage: Bool

        enum CodingKeys: String, CodingKey {
            case includeUsage = "include_usage"
        }
    }

    let model: String
    let messages: [ChatMessage]
    let stream: Bool
    let maxTokens: Int
    let temperature: Double
    var streamOptions: StreamOptions? = nil

    enum CodingKeys: String, CodingKey {
        case model, messages, stream, temperature
        case maxTokens = "max_tokens"
        case streamOptions = "stream_options"
    }
}

struct ChatUsage: Codable, Equatable, Sendable {
    var promptTokens: Int?
    var completionTokens: Int?
    var totalTokens: Int?

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
    }
}

struct ChatCompletionChunk: Codable, Sendable {
    var choices: [ChatChoice]?
    var usage: ChatUsage?
}

struct ChatChoice: Codable, Sendable {
    var index: Int?
    var delta: ChatDelta?
    var message: ChatDelta?
    var finishReason: String?

    enum CodingKeys: String, CodingKey {
        case index, delta, message
        case finishReason = "finish_reason"
    }
}

struct ChatDelta: Codable, Sendable {
    var role: String?
    var content: String?
    var reasoningContent: String?

    enum CodingKeys: String, CodingKey {
        case role, content
        case reasoningContent = "reasoning_content"
    }
}

struct ChatCompletionResponse: Codable, Sendable {
    let choices: [ChatChoice]
    let usage: ChatUsage?
}

struct ChatErrorEnvelope: Codable, Sendable {
    struct Payload: Codable, Sendable {
        let message: String?
        let type: String?
    }

    let error: Payload
}

enum ChatStreamEvent: Sendable {
    case delta(String)
    case reasoning(String)
    case finished(ChatUsage?)
    case failed(String)
    case cancelled
}

final class ChatStream: @unchecked Sendable {
    private let task: Task<Void, Never>

    init(task: Task<Void, Never>) {
        self.task = task
    }

    func cancel() {
        task.cancel()
    }

    var isCancelled: Bool { task.isCancelled }
}

struct SSEEvent: Sendable {
    var event: String?
    var data: String
}

struct SSEDecoder {
    private var eventName: String?
    private var dataLines: [String] = []

    mutating func feed(line: String) -> SSEEvent? {
        if line.isEmpty {
            return dispatch()
        }
        if line.hasPrefix(":") {
            return nil
        }

        let separator = line.firstIndex(of: ":") ?? line.endIndex
        let field = String(line[..<separator])
        var value = separator == line.endIndex ? "" : String(line[line.index(after: separator)...])
        if value.hasPrefix(" ") {
            value.removeFirst()
        }

        switch field {
        case "event":
            eventName = value
        case "data":
            dataLines.append(value)
        default:
            break
        }
        return nil
    }

    mutating func finish() -> SSEEvent? {
        dispatch()
    }

    private mutating func dispatch() -> SSEEvent? {
        guard !dataLines.isEmpty else {
            eventName = nil
            return nil
        }
        let result = SSEEvent(event: eventName, data: dataLines.joined(separator: "\n"))
        eventName = nil
        dataLines.removeAll(keepingCapacity: true)
        return result
    }
}

enum EngineClientError: LocalizedError {
    case invalidURL
    case invalidHTTPStatus(Int, String?)
    case invalidResponse
    case decodingFailed

    var errorDescription: String? {
        switch self {
        case .invalidURL:
            "The local engine URL is invalid."
        case .invalidHTTPStatus(let status, let message):
            if let message, !message.isEmpty {
                "Engine request failed with HTTP \(status): \(message)"
            } else {
                "Engine request failed with HTTP \(status)."
            }
        case .invalidResponse:
            "The engine returned an invalid response."
        case .decodingFailed:
            "The engine response did not match the expected schema."
        }
    }
}

final class EngineClient: @unchecked Sendable {
    private let session: URLSession
    private let decoder: JSONDecoder

    init() {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 10
        configuration.timeoutIntervalForResource = 600
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        session = URLSession(configuration: configuration)
        decoder = JSONDecoder()
    }

    func health(baseURL: URL, apiKey: String = "") async throws -> HealthResponse {
        try await get("/health", baseURL: baseURL, apiKey: apiKey)
    }

    func status(baseURL: URL, apiKey: String = "") async throws -> EngineStatusResponse {
        do {
            return try await get("/v1/status", baseURL: baseURL, apiKey: apiKey)
        } catch let error as EngineClientError where isNotFound(error) {
            return try await get("/status", baseURL: baseURL, apiKey: apiKey)
        }
    }

    func stats(baseURL: URL, apiKey: String = "") async throws -> EngineStatsResponse {
        do {
            return try await get("/v1/stats", baseURL: baseURL, apiKey: apiKey)
        } catch let error as EngineClientError where isNotFound(error) {
            return try await get("/stats", baseURL: baseURL, apiKey: apiKey)
        }
    }

    func models(baseURL: URL, apiKey: String = "") async throws -> [EngineModel] {
        let response: ModelListResponse = try await get("/v1/models", baseURL: baseURL, apiKey: apiKey)
        return response.data
    }

    @discardableResult
    func streamChat(
        baseURL: URL,
        apiKey: String,
        request: ChatCompletionRequest,
        onEvent: @escaping @Sendable (ChatStreamEvent) -> Void
    ) -> ChatStream {
        let task = Task {
            do {
                var urlRequest = try makeRequest(
                    path: "/v1/chat/completions",
                    baseURL: baseURL,
                    apiKey: apiKey,
                    method: "POST"
                )
                urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
                urlRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                urlRequest.httpBody = try JSONEncoder().encode(request)

                let (bytes, response) = try await session.bytes(for: urlRequest)
                try validate(response)

                guard let httpResponse = response as? HTTPURLResponse else {
                    throw EngineClientError.invalidResponse
                }
                let contentType = httpResponse.value(forHTTPHeaderField: "Content-Type")?.lowercased() ?? ""
                if contentType.contains("text/event-stream") {
                    try await consumeSSE(bytes, onEvent: onEvent)
                } else {
                    try await consumeJSON(bytes, onEvent: onEvent)
                }
            } catch is CancellationError {
                onEvent(.cancelled)
            } catch {
                if Task.isCancelled {
                    onEvent(.cancelled)
                } else {
                    onEvent(.failed(error.localizedDescription))
                }
            }
        }
        return ChatStream(task: task)
    }

    private func get<T: Decodable>(
        _ path: String,
        baseURL: URL,
        apiKey: String
    ) async throws -> T {
        let request = try makeRequest(path: path, baseURL: baseURL, apiKey: apiKey, method: "GET")
        let (data, response) = try await session.data(for: request)
        try validate(response, data: data)
        do {
            return try decoder.decode(T.self, from: data)
        } catch {
            throw EngineClientError.decodingFailed
        }
    }

    private func makeRequest(
        path: String,
        baseURL: URL,
        apiKey: String,
        method: String
    ) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: baseURL)?.absoluteURL else {
            throw EngineClientError.invalidURL
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.timeoutInterval = 10
        let key = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    private func validate(_ response: URLResponse, data: Data = Data()) throws {
        guard let http = response as? HTTPURLResponse else {
            throw EngineClientError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            let body = String(decoding: data.prefix(65_536), as: UTF8.self)
            let message = errorMessage(from: body) ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
            throw EngineClientError.invalidHTTPStatus(http.statusCode, message)
        }
    }

    private func consumeSSE(
        _ bytes: URLSession.AsyncBytes,
        onEvent: @escaping @Sendable (ChatStreamEvent) -> Void
    ) async throws {
        var decoder = SSEDecoder()
        var didFinish = false

        // `bytes.lines` can drop the blank line separating two events when it
        // straddles a network chunk boundary, which merges two `data:` payloads
        // into one invalid JSON document. Split lines from raw bytes instead.
        var pending: [UInt8] = []
        func emit(_ line: [UInt8]) throws -> Bool {
            let text = String(decoding: line, as: UTF8.self)
            if let event = decoder.feed(line: text),
               try handle(event, didFinish: &didFinish, onEvent: onEvent) {
                return true
            }
            return false
        }
        for try await byte in bytes {
            if Task.isCancelled {
                onEvent(.cancelled)
                return
            }
            switch byte {
            case 0x0A:
                if pending.last == 0x0D { pending.removeLast() }
                if try emit(pending) { return }
                pending.removeAll(keepingCapacity: true)
            default:
                pending.append(byte)
            }
        }
        if try emit(pending) { return }

        if let event = decoder.finish(), try handle(event, didFinish: &didFinish, onEvent: onEvent) {
            return
        }
        if !didFinish && !Task.isCancelled {
            onEvent(.finished(nil))
        }
    }

    private func consumeJSON(
        _ bytes: URLSession.AsyncBytes,
        onEvent: @escaping @Sendable (ChatStreamEvent) -> Void
    ) async throws {
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            if data.count > 8_388_608 {
                throw EngineClientError.invalidResponse
            }
        }
        let response = try decoder.decode(ChatCompletionResponse.self, from: data)
        for choice in response.choices {
            let delta = choice.message ?? choice.delta
            if let content = delta?.content, !content.isEmpty {
                onEvent(.delta(content))
            }
            if let reasoning = delta?.reasoningContent, !reasoning.isEmpty {
                onEvent(.reasoning(reasoning))
            }
        }
        onEvent(.finished(response.usage))
    }

    private func handle(
        _ event: SSEEvent,
        didFinish: inout Bool,
        onEvent: @escaping @Sendable (ChatStreamEvent) -> Void
    ) throws -> Bool {
        if event.data.trimmingCharacters(in: .whitespacesAndNewlines) == "[DONE]" {
            if !didFinish {
                didFinish = true
                onEvent(.finished(nil))
            }
            return true
        }

        let data = Data(event.data.utf8)
        if let envelope = try? decoder.decode(ChatErrorEnvelope.self, from: data) {
            onEvent(.failed(envelope.error.message ?? envelope.error.type ?? "The engine returned an error."))
            return true
        }

        let chunk: ChatCompletionChunk
        do {
            chunk = try decoder.decode(ChatCompletionChunk.self, from: data)
        } catch {
            let detail: String
            if let decodingError = error as? DecodingError {
                switch decodingError {
                case .dataCorrupted(let ctx):
                    detail = ctx.debugDescription
                case .typeMismatch(_, let ctx):
                    detail = "\(ctx.debugDescription) at \(ctx.codingPath.map(\.stringValue).joined(separator: "."))"
                case .keyNotFound(let key, let ctx):
                    detail = "key '\(key.stringValue)' not found at \(ctx.codingPath.map(\.stringValue).joined(separator: "."))"
                case .valueNotFound(let type, let ctx):
                    detail = "value of \(type) not found at \(ctx.codingPath.map(\.stringValue).joined(separator: "."))"
                @unknown default:
                    detail = String(describing: decodingError)
                }
            } else {
                detail = String(describing: error)
            }
            onEvent(.failed("SSE chunk decode failed: \(detail). Raw: \(String(decoding: data, as: UTF8.self).prefix(200))"))
            return true
        }

        if let usage = chunk.usage {
            // Usage commonly arrives in the final chunk after finish_reason.
            onEvent(.finished(usage))
            didFinish = true
        }

        for choice in chunk.choices ?? [] {
            if let reasoning = choice.delta?.reasoningContent, !reasoning.isEmpty {
                onEvent(.reasoning(reasoning))
            }
            if let content = choice.delta?.content, !content.isEmpty {
                onEvent(.delta(content))
            }
            // finish_reason can precede the final usage chunk; wait for [DONE] or usage.
        }

        if chunk.choices == nil && chunk.usage == nil {
            onEvent(.finished(nil))
            didFinish = true
            return true
        }
        return didFinish
    }

    private func isNotFound(_ error: EngineClientError) -> Bool {
        if case .invalidHTTPStatus(let status, _) = error {
            return status == 404
        }
        return false
    }

    private func errorMessage(from body: String) -> String? {
        guard !body.isEmpty,
              let data = body.data(using: .utf8),
              let envelope = try? decoder.decode(ChatErrorEnvelope.self, from: data) else {
            return nil
        }
        return envelope.error.message ?? envelope.error.type
    }
}
