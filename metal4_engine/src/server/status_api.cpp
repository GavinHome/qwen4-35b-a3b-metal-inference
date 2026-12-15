#include "status_api.hpp"

#include "http_codec.hpp"
#include "json.hpp"
#include "request_metrics.hpp"
#include "vm_stats.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace mi::server_detail {
namespace {

Json nullable_bytes(uint64_t value, bool available) {
    return available ? Json(static_cast<int64_t>(value)) : Json(nullptr);
}

} // namespace

Json build_status_json(const ServerState& st) {
    const ModelInfo& info = st.model.info();
    auto& metrics = RequestMetricsCollector::instance();

    Json::Object model;
    model["id"] = st.model_id;
    model["arch"] = info.arch;
    model["dir"] = info.model_dir;
    model["quantization"] = info.quant_desc;
    model["context_length"] = info.max_seq_len;
    model["kv_bytes"] = static_cast<int64_t>(st.kv_cache_bytes.load(std::memory_order_relaxed));
    model["mapped_weight_bytes"] = static_cast<int64_t>(info.mapped_weight_bytes);
    model["load_time_ms"] = info.load_time_ms;

    const auto spec_caps = st.model.spec_capabilities();
    const bool dflash_loaded = spec_caps.supports_dflash2 || st.model.has_dflash();
    const bool mtp_loaded = spec_caps.supports_mtp || (st.model.has_mtp() && !dflash_loaded);
    Json::Object speculation;
    speculation["dflash"] = dflash_loaded;
    speculation["mtp"] = mtp_loaded;
    speculation["draft_depth"] = st.model.mtp_depth();

    Json::Object gpu;
    if (st.cfg.gpu_summary) {
        gpu["name"] = st.cfg.gpu_summary->device_name;
        gpu["tier"] = st.cfg.gpu_summary->gpu_tier;
        gpu["cores"] = st.cfg.gpu_summary->estimated_gpu_cores;
        gpu["bandwidth_gbs"] = st.cfg.gpu_summary->estimated_bandwidth_gbs;
        gpu["recommended_working_set_bytes"] =
            static_cast<int64_t>(st.cfg.gpu_summary->recommended_max_working_set_size);
    } else {
        gpu["name"] = nullptr;
        gpu["tier"] = nullptr;
        gpu["cores"] = nullptr;
        gpu["bandwidth_gbs"] = nullptr;
        gpu["recommended_working_set_bytes"] = nullptr;
    }
    std::optional<uint64_t> allocated;
    if (st.cfg.gpu_allocated_bytes) {
        try {
            allocated = st.cfg.gpu_allocated_bytes();
        } catch (...) {
            allocated.reset();
        }
    }
    gpu["current_allocated_bytes"] = allocated ? Json(static_cast<int64_t>(*allocated)) : Json(nullptr);

    const vm::TaskVmSnapshot process = vm::capture_task_snapshot();
    Json::Object process_json;
    process_json["resident_size_bytes"] = nullable_bytes(process.resident_bytes, process.resident_bytes != 0);
    process_json["resident_peak_bytes"] =
        nullable_bytes(process.resident_peak_bytes, process.resident_peak_bytes != 0);
    process_json["phys_footprint_bytes"] =
        nullable_bytes(process.phys_footprint_bytes, process.phys_footprint_bytes != 0);

    uint64_t cache_bytes = 0;
    const bool cache_available = st.disk_cache.try_usage_bytes(cache_bytes);
    Json::Object cache;
    cache["enabled"] = st.disk_cache.enabled();
    cache["max_bytes"] = static_cast<int64_t>(st.disk_cache.max_bytes());
    cache["used_bytes"] = nullable_bytes(cache_bytes, cache_available);

    Json::Object out;
    out["schema_version"] = 1;
    out["status"] = "ok";
    out["uptime_seconds"] = metrics.uptime_seconds();
    out["busy"] = metrics.active_inference() != 0;
    out["queued_requests"] = st.urgent_requests.load(std::memory_order_acquire);
    out["active_connections"] = st.active_conns.load(std::memory_order_acquire);
    out["cached_position"] = st.cached_position.load(std::memory_order_relaxed);
    out["kv_bytes_stale"] = metrics.active_inference() != 0;
    out["model"] = std::move(model);
    out["speculation"] = std::move(speculation);
    out["gpu"] = std::move(gpu);
    out["process"] = std::move(process_json);
    out["cache"] = std::move(cache);
    return Json(std::move(out));
}

bool handle_status(ServerState& st, int fd, const std::string& method,
                   const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    return send_json_response(fd, 200, "OK", build_status_json(st).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

} // namespace mi::server_detail
