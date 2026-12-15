#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

namespace mi::server_detail {

// One generation request's contribution to the process-lifetime counters. The server fills this from
// timestamps and StepStats it already collects; recording happens once when RequestMetricsScope exits.
struct RequestMetricsSample {
    uint64_t prompt_tokens = 0;
    uint64_t generated_tokens = 0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;

    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    bool has_ttft = false;
    bool has_prefill = false;
    bool has_decode = false;

    uint64_t speculation_drafted = 0;
    uint64_t speculation_accepted = 0;
    uint64_t pld_hits = 0;

    bool succeeded = false;
};

struct RequestMetricsSnapshot {
    uint64_t requests_total = 0;
    uint64_t requests_succeeded = 0;
    uint64_t requests_failed = 0;
    uint64_t requests_active = 0;

    uint64_t prompt_tokens = 0;
    uint64_t generated_tokens = 0;
    uint64_t prefill_tokens = 0;
    uint64_t decode_tokens = 0;

    uint64_t ttft_count = 0;
    double ttft_sum_ms = 0.0;
    double ttft_max_ms = 0.0;

    uint64_t prefill_count = 0;
    double prefill_sum_ms = 0.0;
    double prefill_max_ms = 0.0;

    uint64_t decode_count = 0;
    double decode_sum_ms = 0.0;
    double decode_max_ms = 0.0;

    uint64_t speculation_drafted = 0;
    uint64_t speculation_accepted = 0;
    uint64_t pld_hits = 0;
};

class RequestMetricsCollector {
public:
    explicit RequestMetricsCollector();

    static RequestMetricsCollector& instance();

    void begin_request();
    void mark_active();
    void end_request(const RequestMetricsSample& sample, bool was_active);
    void mark_server_started();

    uint64_t active_requests() const { return active_requests_.load(std::memory_order_acquire); }
    uint64_t active_inference() const { return active_inference_.load(std::memory_order_acquire); }
    double uptime_seconds() const;
    RequestMetricsSnapshot snapshot() const;

private:
    friend class InferenceActivityScope;

    std::chrono::steady_clock::time_point start_;
    mutable std::mutex mtx_;
    std::optional<std::chrono::steady_clock::time_point> server_start_;
    RequestMetricsSnapshot totals_;
    std::atomic<uint64_t> active_requests_{0};
    std::atomic<uint64_t> active_inference_{0};
};

// Counts a request even if it waits for infer_mtx or exits early. mark_active() is called once the
// request owns the inference lock, so status can distinguish busy from queued without touching that lock.
class RequestMetricsScope {
public:
    explicit RequestMetricsScope(RequestMetricsCollector& collector);
    ~RequestMetricsScope() noexcept;

    RequestMetricsScope(const RequestMetricsScope&) = delete;
    RequestMetricsScope& operator=(const RequestMetricsScope&) = delete;

    void mark_active();
    RequestMetricsSample& sample() { return sample_; }
    const RequestMetricsSample& sample() const { return sample_; }

private:
    RequestMetricsCollector& collector_;
    RequestMetricsSample sample_;
    bool active_ = false;
};

// Publishes inference-lock activity for work such as /prewarm without adding it to generation statistics.
class InferenceActivityScope {
public:
    explicit InferenceActivityScope(RequestMetricsCollector& collector);
    ~InferenceActivityScope() noexcept;

    InferenceActivityScope(const InferenceActivityScope&) = delete;
    InferenceActivityScope& operator=(const InferenceActivityScope&) = delete;

private:
    RequestMetricsCollector& collector_;
};

} // namespace mi::server_detail
