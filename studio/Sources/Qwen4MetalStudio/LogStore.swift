import Combine
import Foundation

struct LogEntry: Identifiable, Equatable, Sendable {
    enum Level: String, CaseIterable, Codable, Hashable, Sendable {
        case debug
        case info
        case success
        case warning
        case error

        var id: Self { self }

        var title: String {
            switch self {
            case .debug: "Debug"
            case .info: "Info"
            case .success: "Success"
            case .warning: "Warning"
            case .error: "Error"
            }
        }

        var colorName: String {
            switch self {
            case .debug: "secondary"
            case .info: "info"
            case .success: "success"
            case .warning: "warning"
            case .error: "error"
            }
        }
    }

    let id: UInt64
    let timestamp: Date
    let message: String
    let source: String
    let level: Level

    var timeText: String {
        timestamp.formatted(
            .dateTime
            .hour()
            .minute()
            .second()
        )
    }

    var exportText: String {
        "\(timestamp.ISO8601Format()) [\(level.rawValue.uppercased())] [\(source)] \(message)"
    }
}

enum LogLevelFilter: String, CaseIterable, Identifiable, Hashable, Sendable {
    case all
    case debug
    case info
    case success
    case warning
    case error

    var id: Self { self }

    var title: String {
        switch self {
        case .all: "All levels"
        case .debug: "Debug"
        case .info: "Info"
        case .success: "Success"
        case .warning: "Warnings"
        case .error: "Errors"
        }
    }

    func includes(_ level: LogEntry.Level) -> Bool {
        self == .all || rawValue == level.rawValue
    }
}

@MainActor
final class LogStore: ObservableObject {
    @Published private(set) var entries: [LogEntry] = []

    private var nextID: UInt64 = 1
    private var pendingBytes: [String: Data] = [:]
    private let capacity: Int
    private let maximumPendingBytes = 1_048_576

    init(capacity: Int = 10_000) {
        self.capacity = max(1, capacity)
    }

    func append(_ data: Data, source: String) {
        var buffer = pendingBytes[source, default: Data()]
        buffer.append(data)

        let lines = buffer.split(separator: 0x0A, omittingEmptySubsequences: false)
        pendingBytes[source] = Data(lines.last ?? Data.SubSequence())

        for rawLine in lines.dropLast() {
            appendLineData(Data(rawLine), source: source)
        }

        if let pending = pendingBytes[source], pending.count > maximumPendingBytes {
            let truncated = pending.prefix(maximumPendingBytes)
            appendLineData(Data(truncated), source: source)
            pendingBytes[source] = Data()
            append(line: "… log line exceeded 1 MiB and was truncated.", source: source, level: .warning)
        }
    }

    func append(line: String, source: String, level: LogEntry.Level? = nil) {
        let parsed = LogParser.parse(line: Self.redactingHome(line), source: source)
        let entry = LogEntry(
            id: nextID,
            timestamp: parsed.timestamp,
            message: parsed.message,
            source: source,
            level: level ?? parsed.level
        )
        nextID += 1
        entries.append(entry)
        trimIfNeeded()
    }

    func flush() {
        for (source, data) in pendingBytes {
            guard !data.isEmpty else { continue }
            appendLineData(data, source: source)
            pendingBytes[source] = nil
        }
    }

    func clear() {
        entries.removeAll(keepingCapacity: true)
        pendingBytes.removeAll(keepingCapacity: true)
    }

    func filteredEntries(query: String = "", level: LogLevelFilter = .all) -> [LogEntry] {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return entries.filter { entry in
            guard level.includes(entry.level) else { return false }
            guard !needle.isEmpty else { return true }
            return entry.message.localizedCaseInsensitiveContains(needle)
                || entry.source.localizedCaseInsensitiveContains(needle)
                || entry.level.rawValue.localizedCaseInsensitiveContains(needle)
        }
    }

    func exportText(query: String = "", level: LogLevelFilter = .all) -> String {
        let lines = filteredEntries(query: query, level: level).map(\.exportText)
        return lines.joined(separator: "\n") + (lines.isEmpty ? "" : "\n")
    }

    private func appendLineData(_ data: Data, source: String) {
        var line = String(decoding: data, as: UTF8.self)
        if line.hasSuffix("\r") {
            line.removeLast()
        }
        guard !line.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        append(line: line, source: source)
    }

    /// The user's home directory contains their account name, which should
    /// not end up in logs (they can be exported and shared). Any occurrence
    /// of the path, not just a leading one, is replaced with `~`.
    static func redactingHome(_ text: String, home: String = LogStore.homePath) -> String {
        guard !home.isEmpty, text.contains(home) else { return text }
        return text.replacingOccurrences(of: home, with: "~")
    }

    private static let homePath = FileManager.default.homeDirectoryForCurrentUser.path

    private func trimIfNeeded() {
        guard entries.count > capacity else { return }
        entries.removeFirst(entries.count - capacity)
    }
}

enum LogParser {
    private static let levelPattern = try? NSRegularExpression(
        pattern: "(?i)\\[(trace|debug|info|warn|warning|error|fatal|success)\\]\\s*"
    )
    private static let leadingLevelPattern = try? NSRegularExpression(
        pattern: "^(?i)(trace|debug|info|warn|warning|error|fatal|success)\\s*[:\\-]?\\s*"
    )

    struct ParsedLine {
        let timestamp: Date
        let message: String
        let level: LogEntry.Level
    }

    static func parse(line: String, source: String, now: Date = Date()) -> ParsedLine {
        var message = line.trimmingCharacters(in: .whitespacesAndNewlines)
        var timestamp = now
        var parsedLevel = LogEntry.Level.info

        if let bracket = message.firstIndex(of: "["),
           message.hasPrefix("["),
           let close = message.firstIndex(of: "]"),
           close > bracket {
            let token = String(message[message.index(after: bracket)..<close])
            if let parsedDate = parseTimestamp(token) {
                timestamp = parsedDate
                message = String(message[message.index(after: close)...])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
        } else if let token = message.split(whereSeparator: \.isWhitespace).first,
                  let parsedDate = parseTimestamp(String(token)) {
            timestamp = parsedDate
            message = String(message.dropFirst(token.count))
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        if let match = LogParser.leadingLevelPattern?.firstMatch(
            in: message,
            range: NSRange(message.startIndex..., in: message)
        ) {
            parsedLevel = level(from: String(message[Range(match.range, in: message)!]))
            message = String(message[Range(match.range, in: message)!.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } else if let match = LogParser.levelPattern?.firstMatch(
            in: message,
            range: NSRange(message.startIndex..., in: message)
        ) {
            parsedLevel = level(from: String(message[Range(match.range, in: message)!]))
            message = String(message[Range(match.range, in: message)!.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            let lowercased = message.lowercased()
            if lowercased.hasPrefix("fatal") || lowercased.hasPrefix("error") {
                parsedLevel = .error
            } else if lowercased.hasPrefix("warn") {
                parsedLevel = .warning
            } else if lowercased.hasPrefix("debug") || lowercased.hasPrefix("trace") {
                parsedLevel = .debug
            }
        }

        return ParsedLine(timestamp: timestamp, message: message, level: parsedLevel)
    }

    private static func parseTimestamp(_ value: String) -> Date? {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = formatter.date(from: value) {
            return date
        }
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.date(from: value)
    }

    private static func level(from value: String) -> LogEntry.Level {
        switch value.lowercased() {
        case let token where token.contains("trace"): .debug
        case let token where token.contains("debug"): .debug
        case let token where token.contains("warn"): .warning
        case let token where token.contains("error"): .error
        case let token where token.contains("fatal"): .error
        case let token where token.contains("success"): .success
        default: .info
        }
    }
}
