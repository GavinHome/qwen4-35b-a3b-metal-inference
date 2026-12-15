import Foundation
import XCTest
@testable import Qwen4MetalStudio

final class EngineClientTests: XCTestCase {
    func testNestedStatusPayloadDecodes() throws {
        let json = """
        {
          "status": "ok",
          "uptime_seconds": 12.5,
          "busy": false,
          "queued_requests": 0,
          "active_connections": 1,
          "cached_position": 128,
          "model": {
            "id": "Qwen4-35B-A3B-4bit",
            "arch": "qwen4",
            "context_length": 32768,
            "kv_bytes": 4096,
            "mapped_weight_bytes": 123456,
            "load_time_ms": 42.0
          },
          "speculation": {"dflash": true, "mtp": false, "draft_depth": 7},
          "gpu": {"name": "Apple M4 Max", "tier": 9, "current_allocated_bytes": 2048},
          "process": {"resident_size_bytes": 8192, "resident_peak_bytes": 9216, "phys_footprint_bytes": 4096},
          "cache": {"enabled": true, "used_bytes": 1024}
        }
        """
        let response = try JSONDecoder().decode(EngineStatusResponse.self, from: Data(json.utf8))
        XCTAssertEqual(response.status, "ok")
        XCTAssertEqual(response.uptimeSeconds, 12.5)
        XCTAssertEqual(response.model?.id, "Qwen4-35B-A3B-4bit")
        XCTAssertEqual(response.model?.contextLength, 32_768)
        XCTAssertEqual(response.speculation?.draftDepth, 7)
        XCTAssertEqual(response.gpu?.name, "Apple M4 Max")
        XCTAssertEqual(response.gpu?.tier, 9)
        XCTAssertEqual(response.process?.residentSizeBytes, 8_192)
        XCTAssertEqual(response.process?.residentPeakBytes, 9_216)
        XCTAssertEqual(response.speculation?.dflash, true)
        XCTAssertEqual(response.speculation?.mtp, false)
    }

    func testNestedStatsPayloadDecodesAndExposesDashboardMetrics() throws {
        let json = """
        {
          "schema_version": 1,
          "window": "process_lifetime",
          "uptime_seconds": 30.0,
          "requests": {"total": 10, "active": 2, "succeeded": 9, "failed": 1},
          "tokens": {"prompt": 1000, "generated": 500, "total": 1500, "prefill": 900, "decode": 499},
          "ttft_ms": {"count": 10, "sum_ms": 100.0, "avg_ms": 10.0, "max_ms": 20.0},
          "prefill_ms": {"count": 10, "sum_ms": 500.0, "avg_ms": 50.0, "max_ms": 80.0},
          "decode_ms": {"count": 10, "sum_ms": 1000.0, "avg_ms": 100.0, "max_ms": 150.0},
          "throughput": {"prefill_tps": 1800.0, "decode_tps": 42.5},
          "speculation": {"drafted": 100, "accepted": 75, "acceptance_rate": 0.75, "pld_hits": 3}
        }
        """
        let response = try JSONDecoder().decode(EngineStatsResponse.self, from: Data(json.utf8))
        XCTAssertEqual(response.tokensPerSecond, 42.5)
        XCTAssertEqual(response.prefillTokensPerSecond, 1_800.0)
        XCTAssertEqual(response.promptTokens, 1_000)
        XCTAssertEqual(response.generatedTokens, 500)
        XCTAssertEqual(response.activeRequests, 2)
        XCTAssertEqual(response.speculationAcceptance, 0.75)
        XCTAssertEqual(response.ttftMs?.avgMs, 10.0)
        XCTAssertEqual(response.schemaVersion, 1)
        XCTAssertEqual(response.window, "process_lifetime")
        XCTAssertEqual(response.uptimeSeconds, 30.0)
    }

    func testChatChunkDecodesReasoningAndFinishReason() throws {
        let json = """
        {
          "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "reasoning_content": "Thinking"},
            "finish_reason": null
          }],
          "usage": null
        }
        """
        let chunk = try JSONDecoder().decode(ChatCompletionChunk.self, from: Data(json.utf8))
        XCTAssertEqual(chunk.choices?.first?.delta?.reasoningContent, "Thinking")
        XCTAssertNil(chunk.choices?.first?.finishReason)
    }

    func testChatRequestAsksForUsageWithoutEmbeddingSecrets() throws {
        let request = ChatCompletionRequest(
            model: "Qwen4-35B-A3B-4bit",
            messages: [ChatMessage(role: .user, content: "Hello")],
            stream: true,
            maxTokens: 128,
            temperature: 0.0,
            streamOptions: .init(includeUsage: true)
        )
        let data = try JSONEncoder().encode(request)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let options = try XCTUnwrap(object["stream_options"] as? [String: Bool])
        XCTAssertEqual(options["include_usage"], true)
        XCTAssertNil(object["api_key"])
        XCTAssertNil(object["apiKey"])
    }
}
