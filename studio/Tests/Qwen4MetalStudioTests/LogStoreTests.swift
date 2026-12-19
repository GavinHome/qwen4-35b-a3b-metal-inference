import Foundation
import XCTest
@testable import Qwen4MetalStudio

@MainActor
final class LogStoreTests: XCTestCase {
    func testIncrementalAppendAndFlushPreservePartialLines() async {
        let store = LogStore(capacity: 10)
        store.append(Data("first line\npartial".utf8), source: "engine")
        XCTAssertEqual(store.entries.map(\.message), ["first line"])

        store.append(Data(" line\n".utf8), source: "engine")
        XCTAssertEqual(store.entries.map(\.message), ["first line", "partial line"])

        store.append(Data("tail".utf8), source: "engine")
        XCTAssertEqual(store.entries.count, 2)
        store.flush()
        XCTAssertEqual(store.entries.map(\.message), ["first line", "partial line", "tail"])
    }

    func testUTF8CharacterSplitAcrossChunksIsNotCorrupted() async {
        let store = LogStore()
        let data = Data("hello 🌌\n".utf8)
        let split = data.count - 3
        store.append(Data(data.prefix(split)), source: "engine")
        store.append(Data(data.dropFirst(split)), source: "engine")
        XCTAssertEqual(store.entries.first?.message, "hello 🌌")
    }

    func testParserExtractsTimestampLevelAndMessage() async {
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        let parsed = LogParser.parse(
            line: "2026-12-15T10:20:30.000Z [ERROR] Metal allocation failed",
            source: "engine",
            now: now
        )
        XCTAssertEqual(parsed.level, .error)
        XCTAssertEqual(parsed.message, "Metal allocation failed")
        XCTAssertNotEqual(parsed.timestamp, now)

        let warning = LogParser.parse(line: "[WARN] KV cache is growing", source: "engine", now: now)
        XCTAssertEqual(warning.level, .warning)
        XCTAssertEqual(warning.message, "KV cache is growing")
    }

    func testCapacityFilteringAndExport() async {
        let store = LogStore(capacity: 3)
        store.append(line: "first", source: "studio", level: .info)
        store.append(line: "second", source: "studio", level: .warning)
        store.append(line: "third", source: "studio", level: .error)
        store.append(line: "fourth", source: "studio", level: .info)

        XCTAssertEqual(store.entries.map(\.message), ["second", "third", "fourth"])
        XCTAssertEqual(store.filteredEntries(level: .error).map(\.message), ["third"])
        XCTAssertEqual(store.filteredEntries(query: "FOUR").map(\.message), ["fourth"])
        XCTAssertTrue(store.exportText(query: "third").contains("[ERROR] [studio] third"))
    }
}

final class SSEDecoderTests: XCTestCase {
    func testDecoderHandlesCommentsMultilineDataAndDone() {
        var decoder = SSEDecoder()
        XCTAssertNil(decoder.feed(line: ": keepalive"))
        XCTAssertNil(decoder.feed(line: "event: message"))
        XCTAssertNil(decoder.feed(line: "data: {\"choices\":"))
        XCTAssertNil(decoder.feed(line: "data: []}"))

        let event = decoder.feed(line: "")
        XCTAssertEqual(event?.event, "message")
        XCTAssertEqual(event?.data, "{\"choices\":\n[]}")

        XCTAssertNil(decoder.feed(line: "data: [DONE]"))
        XCTAssertEqual(decoder.feed(line: "")?.data, "[DONE]")
    }

    func testDecoderFlushesAnEventAtEndOfStream() {
        var decoder = SSEDecoder()
        _ = decoder.feed(line: "data: final")
        XCTAssertEqual(decoder.finish()?.data, "final")
        XCTAssertNil(decoder.finish())
    }
}

@MainActor
final class LogRedactionTests: XCTestCase {
    private let home = "/Users/someone"

    func testHomePathInsideALineIsReplaced() {
        let line = "[qwen4] ANE prefill from /Users/someone/.cache/mometal/ane/packs loaded"
        XCTAssertEqual(
            LogStore.redactingHome(line, home: home),
            "[qwen4] ANE prefill from ~/.cache/mometal/ane/packs loaded"
        )
    }

    func testEveryOccurrenceIsReplaced() {
        XCTAssertEqual(
            LogStore.redactingHome("/Users/someone/a -> /Users/someone/b", home: home),
            "~/a -> ~/b"
        )
    }

    func testLinesWithoutTheHomePathAreUntouched() {
        let line = "[mometal] Model: qwen4 | /Volumes/SSD/models/Qwen4"
        XCTAssertEqual(LogStore.redactingHome(line, home: home), line)
    }

    func testEngineOutputIsRedactedThroughAppend() {
        // `append` always uses the real home directory of the test process.
        let realHome = FileManager.default.homeDirectoryForCurrentUser.path
        let store = LogStore()
        store.append(line: "loaded \(realHome)/models/x", source: "engine")
        store.append(Data("from \(realHome)/.cache/y\n".utf8), source: "engine")
        store.flush()
        let messages = store.entries.map(\.message)
        XCTAssertEqual(messages, ["loaded ~/models/x", "from ~/.cache/y"])
    }
}
