#include "stats_api.hpp"

#include "http_codec.hpp"
#include "json.hpp"

namespace mi::server_detail {
namespace {

Json timing_json(uint64_t count, double sum_ms, double max_ms) {
    Json::Object out;
    out["count"] = static_cast<int64_t>(count);
    out["sum_ms"] = sum_ms;
    out["avg_ms"] = count != 0 ? Json(sum_ms / static_cast<double>(count)) : Json(nullptr);
    out["max_ms"] = max_ms;
    return Json(std::move(out));
}

Json nullable_rate(uint64_t numerator, uint64_t denominator) {
    return denominator != 0 ? Json(static_cast<double>(numerator) / static_cast<double>(denominator))
                            : Json(nullptr);
}

Json nullable_tps(uint64_t tokens, double sum_ms) {
    return sum_ms > 0.0 ? Json((static_cast<double>(tokens) * 1000.0) / sum_ms) : Json(nullptr);
}

} // namespace

Json build_stats_json(const RequestMetricsSnapshot& s, double uptime_seconds) {
    Json::Object requests;
    requests["total"] = static_cast<int64_t>(s.requests_total);
    requests["active"] = static_cast<int64_t>(s.requests_active);
    requests["succeeded"] = static_cast<int64_t>(s.requests_succeeded);
    requests["failed"] = static_cast<int64_t>(s.requests_failed);

    Json::Object tokens;
    tokens["prompt"] = static_cast<int64_t>(s.prompt_tokens);
    tokens["generated"] = static_cast<int64_t>(s.generated_tokens);
    tokens["total"] = static_cast<int64_t>(s.prompt_tokens + s.generated_tokens);
    tokens["prefill"] = static_cast<int64_t>(s.prefill_tokens);
    tokens["decode"] = static_cast<int64_t>(s.decode_tokens);

    Json::Object throughput;
    throughput["prefill_tps"] = nullable_tps(s.prefill_tokens, s.prefill_sum_ms);
    throughput["decode_tps"] = nullable_tps(s.decode_tokens, s.decode_sum_ms);

    Json::Object speculation;
    speculation["drafted"] = static_cast<int64_t>(s.speculation_drafted);
    speculation["accepted"] = static_cast<int64_t>(s.speculation_accepted);
    speculation["acceptance_rate"] = nullable_rate(s.speculation_accepted, s.speculation_drafted);
    speculation["pld_hits"] = static_cast<int64_t>(s.pld_hits);

    Json::Object out;
    out["schema_version"] = 1;
    out["window"] = "process_lifetime";
    out["uptime_seconds"] = uptime_seconds;
    out["requests"] = std::move(requests);
    out["tokens"] = std::move(tokens);
    out["ttft_ms"] = timing_json(s.ttft_count, s.ttft_sum_ms, s.ttft_max_ms);
    out["prefill_ms"] = timing_json(s.prefill_count, s.prefill_sum_ms, s.prefill_max_ms);
    out["decode_ms"] = timing_json(s.decode_count, s.decode_sum_ms, s.decode_max_ms);
    out["throughput"] = std::move(throughput);
    out["speculation"] = std::move(speculation);
    return Json(std::move(out));
}

Json build_stats_json() {
    auto& collector = RequestMetricsCollector::instance();
    return build_stats_json(collector.snapshot(), collector.uptime_seconds());
}

bool handle_stats(int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    return send_json_response(fd, 200, "OK", build_stats_json().dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

} // namespace mi::server_detail
