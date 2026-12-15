// Host-only tests for the read-only server APIs, request metrics and normal dispatcher policy.
#include "json.hpp"
#include "model.hpp"
#include "request_metrics.hpp"
#include "server.hpp"
#include "stats_api.hpp"
#include "status_api.hpp"
#include "tokenizer.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace mi;
using namespace mi::server_detail;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                      \
            return false;                                                  \
        }                                                                  \
        ++g_pass;                                                          \
    } while (0)

class FakeModel final : public Model {
public:
    explicit FakeModel(bool dflash = false) : dflash_(dflash) {
        info_.arch = "fake";
        info_.model_dir = "/fake/model";
        info_.quant_desc = "Q4_K_M";
        info_.vocab_size = 8;
        info_.hidden_size = 8;
        info_.num_layers = 2;
        info_.max_seq_len = 2048;
        info_.mapped_weight_bytes = 1024;
        info_.kv_cache_bytes = 4096;
        info_.load_time_ms = 12.5;
    }

    const ModelInfo& info() const override { return info_; }
    void reset() override { position_ = 0; }
    int position() const override { return position_; }
    bool has_mtp() const override { return true; }
    bool has_dflash() const override { return dflash_; }
    int mtp_depth() const override { return 3; }
    spec::SpecCapabilities spec_capabilities() const override {
        return spec::SpecCapabilities::qwen4_moe(dflash_, !dflash_);
    }

    const float* forward(const int*, int n_tokens, int* out_argmax, StepStats*) override {
        position_ += n_tokens;
        if (out_argmax) *out_argmax = 0;
        static const float logits[1] = {0.0f};
        return logits;
    }

    int forward_greedy(int, StepStats*) override {
        ++position_;
        return 0;
    }

private:
    ModelInfo info_;
    int position_ = 0;
    bool dflash_ = false;
};

bool test_request_metrics() {
    RequestMetricsCollector collector;
    {
        RequestMetricsScope scope(collector);
        CHECK(collector.snapshot().requests_total == 1, "request is counted on scope entry");
        scope.mark_active();
        CHECK(collector.active_requests() == 1, "active request is published after lock acquisition");
        CHECK(collector.active_inference() == 1, "generation publishes inference activity");
        RequestMetricsSample& sample = scope.sample();
        sample.prompt_tokens = 50;
        sample.generated_tokens = 10;
        sample.prefill_tokens = 100;
        sample.decode_tokens = 9;
        sample.ttft_ms = 10.0;
        sample.prefill_ms = 8.0;
        sample.decode_ms = 20.0;
        sample.has_ttft = true;
        sample.has_prefill = true;
        sample.has_decode = true;
        sample.speculation_drafted = 4;
        sample.speculation_accepted = 3;
        sample.pld_hits = 2;
        sample.succeeded = true;
    }
    {
        RequestMetricsScope scope(collector);
        RequestMetricsSample& failed = scope.sample();
        failed.prompt_tokens = 999;
        failed.prefill_tokens = 999;
        failed.succeeded = false;
    }

    const RequestMetricsSnapshot snapshot = collector.snapshot();
    CHECK(snapshot.requests_total == 2, "request total accumulates");
    CHECK(snapshot.requests_succeeded == 1 && snapshot.requests_failed == 1, "success and failure counts accumulate");
    CHECK(snapshot.requests_active == 0 && collector.active_requests() == 0, "RAII releases active count");
    CHECK(collector.active_inference() == 0, "RAII releases inference activity");
    {
        InferenceActivityScope activity(collector);
        CHECK(collector.active_inference() == 1, "prewarm-style activity is published without a request");
    }
    CHECK(collector.active_inference() == 0, "prewarm-style activity is released");
    CHECK(snapshot.prompt_tokens == 50 && snapshot.generated_tokens == 10, "token counts accumulate");
    CHECK(snapshot.prefill_tokens == 100 && snapshot.decode_tokens == 9, "phase token counts accumulate");
    CHECK(snapshot.ttft_count == 1 && snapshot.ttft_sum_ms == 10.0 && snapshot.ttft_max_ms == 10.0,
          "TTFT timing accumulates");
    CHECK(snapshot.prefill_count == 1 && snapshot.prefill_sum_ms == 8.0, "prefill timing accumulates");
    CHECK(snapshot.decode_count == 1 && snapshot.decode_sum_ms == 20.0, "decode timing accumulates");
    CHECK(snapshot.speculation_drafted == 4 && snapshot.speculation_accepted == 3 && snapshot.pld_hits == 2,
          "speculation counters accumulate");

    const Json json = build_stats_json(snapshot);
    CHECK(json["requests"]["total"].as_int() == 2, "stats JSON request total");
    CHECK(json["tokens"]["total"].as_int() == 60, "stats JSON total tokens");
    CHECK(json["ttft_ms"]["avg_ms"].as_double() == 10.0, "stats JSON TTFT average");
    CHECK(json["throughput"]["prefill_tps"].as_double() == 12500.0, "stats JSON aggregate prefill TPS");
    CHECK(json["throughput"]["decode_tps"].as_double() == 450.0, "stats JSON aggregate decode TPS");
    CHECK(json["speculation"]["acceptance_rate"].as_double() == 0.75, "stats JSON acceptance rate");

    RequestMetricsCollector prefill_only;
    {
        RequestMetricsScope scope(prefill_only);
        RequestMetricsSample& sample = scope.sample();
        sample.prompt_tokens = 10;
        sample.prefill_tokens = 10;
        sample.prefill_ms = 100.0;
        sample.has_prefill = true;
        sample.succeeded = true;
    }
    const Json prefill_json = build_stats_json(prefill_only.snapshot());
    CHECK(prefill_json["ttft_ms"]["count"].as_int() == 0, "zero-token request has no TTFT sample");
    CHECK(prefill_json["throughput"]["prefill_tps"].as_double() == 100.0,
          "zero-token request keeps prefill TPS numerator and denominator paired");
    return true;
}

bool test_status_json() {
    FakeModel model;
    Tokenizer tokenizer;
    ServerConfig cfg;
    cfg.model_id = "fake-model";
    cfg.cache_max_bytes = 123456;
    cfg.gpu_summary = GpuDeviceSummary{"Fake GPU", 8, 10, 123.0, 8192};
    cfg.gpu_allocated_bytes = []() -> std::optional<uint64_t> { return 4096; };

    char dir_template[] = "/tmp/mometal-status-api-XXXXXX";
    const char* dir = mkdtemp(dir_template);
    CHECK(dir != nullptr, "create temporary cache directory");
    cfg.cache_dir = dir;
    {
        std::ofstream lock(std::filesystem::path(dir) / ".micache.lock", std::ios::binary);
        lock << "";
        std::ofstream out(std::filesystem::path(dir) / "abc.micache", std::ios::binary);
        out << std::string(64, 'x');
    }

    ServerState state(model, tokenizer, cfg, cfg.model_id);
    state.cached_position.store(17, std::memory_order_relaxed);
    state.active_conns.store(2, std::memory_order_relaxed);
    state.urgent_requests.store(1, std::memory_order_relaxed);

    const Json json = build_status_json(state);
    CHECK(json["schema_version"].as_int() == 1, "status schema version");
    CHECK(json["status"].as_string() == "ok", "status is ok");
    CHECK(json["uptime_seconds"].as_double() >= 0.0, "status includes uptime");
    CHECK(!json["busy"].as_bool(true), "idle status is not busy");
    CHECK(json["queued_requests"].as_int() == 1, "status includes queued requests");
    CHECK(json["active_connections"].as_int() == 2, "status includes active connections");
    CHECK(json["cached_position"].as_int() == 17, "status includes cached position");
    CHECK(json["model"]["id"].as_string() == "fake-model", "status model id");
    CHECK(json["model"]["arch"].as_string() == "fake", "status model arch");
    CHECK(json["model"]["dir"].as_string() == "/fake/model", "status model directory");
    CHECK(json["model"]["quantization"].as_string() == "Q4_K_M", "status model quantization");
    CHECK(json["model"]["context_length"].as_int() == 2048, "status model context length");
    CHECK(json["model"]["kv_bytes"].as_int() == 4096, "status KV bytes");
    CHECK(json["model"]["mapped_weight_bytes"].as_int() == 1024, "status mapped weights");
    CHECK(json["model"]["load_time_ms"].as_double() == 12.5, "status load time");
    CHECK(!json["speculation"]["dflash"].as_bool(true) && json["speculation"]["mtp"].as_bool(),
          "status speculation enabled flags");
    CHECK(json["speculation"]["draft_depth"].as_int() == 3, "status draft depth");
    CHECK(json["gpu"]["name"].as_string() == "Fake GPU", "status GPU name");
    CHECK(json["gpu"]["tier"].as_int() == 8, "status GPU tier");
    CHECK(json["gpu"]["cores"].as_int() == 10, "status GPU cores");
    CHECK(json["gpu"]["bandwidth_gbs"].as_double() == 123.0, "status GPU bandwidth");
    CHECK(json["gpu"]["recommended_working_set_bytes"].as_int() == 8192, "status GPU working set");
    CHECK(json["gpu"]["current_allocated_bytes"].as_int() == 4096, "status live GPU allocation");
    CHECK(json["process"]["resident_size_bytes"].is_null() ||
          json["process"]["resident_size_bytes"].is_number(), "status resident size is numeric or null");
    CHECK(json["process"]["phys_footprint_bytes"].is_null() ||
          json["process"]["phys_footprint_bytes"].is_number(), "status phys footprint is numeric or null");
    CHECK(json["cache"]["max_bytes"].as_int() == 123456, "status cache maximum");
    CHECK(json["cache"]["used_bytes"].as_int() == 64, "status cache used bytes");

    state.kv_cache_bytes.store(8192, std::memory_order_relaxed);
    const Json updated = build_status_json(state);
    CHECK(updated["model"]["kv_bytes"].as_int() == 8192, "status reads published KV snapshot");

    FakeModel dflash_model(true);
    ServerState dflash_state(dflash_model, tokenizer, cfg, "fake-dflash-model");
    const Json dflash_json = build_status_json(dflash_state);
    CHECK(dflash_json["speculation"]["dflash"].as_bool() &&
          !dflash_json["speculation"]["mtp"].as_bool(true),
          "DFlash-only status does not also report MTP");

    const int cache_lock = ::open((std::filesystem::path(dir) / ".micache.lock").c_str(), O_RDONLY);
    CHECK(cache_lock >= 0, "open cache lock for contention test");
    CHECK(::flock(cache_lock, LOCK_EX | LOCK_NB) == 0, "acquire exclusive cache lock");
    const Json contended = build_status_json(state);
    CHECK(contended["cache"]["used_bytes"].is_null(), "cache usage is null while writer holds lock");
    ::flock(cache_lock, LOCK_UN);
    ::close(cache_lock);

    std::filesystem::remove_all(dir);

    char unavailable_template[] = "/tmp/mometal-status-api-unavailable-XXXXXX";
    const char* unavailable_dir = mkdtemp(unavailable_template);
    CHECK(unavailable_dir != nullptr, "create temporary cache directory for unavailable snapshot");
    ServerConfig unavailable_cfg;
    unavailable_cfg.cache_dir = unavailable_dir;
    ServerState unavailable_state(model, tokenizer, unavailable_cfg, "fake-model");
    std::filesystem::remove_all(unavailable_dir);
    const Json unavailable = build_status_json(unavailable_state);
    CHECK(unavailable["gpu"]["name"].is_null(), "unavailable GPU summary is null");
    CHECK(unavailable["gpu"]["current_allocated_bytes"].is_null(), "unavailable GPU allocation is null");
    CHECK(unavailable["cache"]["used_bytes"].is_null(), "unavailable cache usage is null");
    return true;
}

struct HttpResponse {
    int status = 0;
    std::string wire;
};

bool send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = send(fd, data.data() + sent, data.size() - sent, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

HttpResponse http_request(Model& model, Tokenizer& tokenizer, const ServerConfig& cfg,
                          const std::string& request) {
    int fds[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return {};
    int one = 1;
    setsockopt(fds[0], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    setsockopt(fds[1], SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    std::thread server([&]() {
        serve_single_http_connection(model, tokenizer, cfg, fds[1], /*allow_keep_alive=*/false);
    });
    const bool sent = send_all(fds[0], request);
    shutdown(fds[0], SHUT_WR);

    HttpResponse response;
    char buf[4096];
    while (true) {
        const ssize_t n = recv(fds[0], buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        response.wire.append(buf, static_cast<size_t>(n));
    }
    close(fds[0]);
    server.join();
    if (!sent || response.wire.size() < 12) return response;
    std::sscanf(response.wire.c_str(), "HTTP/1.1 %d", &response.status);
    return response;
}

std::string response_body(const HttpResponse& response) {
    const size_t split = response.wire.find("\r\n\r\n");
    return split == std::string::npos ? std::string() : response.wire.substr(split + 4);
}

bool test_routes() {
    FakeModel model;
    Tokenizer tokenizer;
    ServerConfig cfg;
    cfg.model_id = "fake-model";
    cfg.cors_origin = "https://example.test";

    HttpResponse response = http_request(model, tokenizer, cfg,
        "GET /v1/status HTTP/1.1\r\nHost: localhost\r\nOrigin: https://example.test\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 200, "GET status route succeeds");
    CHECK(response.wire.find("Access-Control-Allow-Origin: https://example.test") != std::string::npos,
          "status route honors CORS");
    CHECK(parse_json(response_body(response))["model"]["id"].as_string() == "fake-model",
          "status route returns JSON");

    response = http_request(model, tokenizer, cfg,
        "HEAD /v1/status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 200 && response_body(response).empty(), "HEAD status has no body");

    {
        RequestMetricsScope scope(RequestMetricsCollector::instance());
        scope.sample().succeeded = true;
        scope.sample().prompt_tokens = 7;
    }
    response = http_request(model, tokenizer, cfg,
        "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 200, "GET stats route succeeds");
    CHECK(parse_json(response_body(response))["tokens"]["prompt"].as_int() == 7,
          "stats route exposes process metrics singleton");

    response = http_request(model, tokenizer, cfg,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 200, "GET models route succeeds");
    const Json models = parse_json(response_body(response));
    CHECK(models["data"][0]["input_modalities"][0].as_string() == "text", "models input modalities");
    CHECK(models["data"][0]["reasoning"]["thinks"].is_null(), "models reasoning thinks null");
    CHECK(models["data"][0]["context_length"].as_int() == 2048, "models context length");

    response = http_request(model, tokenizer, cfg,
        "POST /v1/status HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 405, "status rejects unsupported method");

    cfg.api_key = "secret";
    response = http_request(model, tokenizer, cfg,
        "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 401, "stats honors API key authentication");
    response = http_request(model, tokenizer, cfg,
        "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 200, "stats accepts valid API key");
    response = http_request(model, tokenizer, cfg,
        "OPTIONS /v1/status HTTP/1.1\r\nHost: localhost\r\nOrigin: https://example.test\r\nConnection: close\r\n\r\n");
    CHECK(response.status == 204, "status uses normal CORS preflight handling");
    return true;
}

} // namespace

int main() {
    if (!test_request_metrics()) return 1;
    if (!test_status_json()) return 1;
    if (!test_routes()) return 1;
    std::printf("[PASS] test_server_api (%d checks)\n", g_pass);
    return 0;
}
