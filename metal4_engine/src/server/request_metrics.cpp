#include "request_metrics.hpp"

#include <algorithm>
#include <cmath>

namespace mi::server_detail {
namespace {

const std::chrono::steady_clock::time_point kProcessStart = std::chrono::steady_clock::now();

double nonnegative_finite(double value) {
    return (std::isfinite(value) && value > 0.0) ? value : 0.0;
}

} // namespace

RequestMetricsCollector::RequestMetricsCollector() : start_(kProcessStart) {}

RequestMetricsCollector& RequestMetricsCollector::instance() {
    static RequestMetricsCollector collector;
    return collector;
}

void RequestMetricsCollector::begin_request() {
    std::lock_guard<std::mutex> lk(mtx_);
    ++totals_.requests_total;
    active_requests_.fetch_add(1, std::memory_order_acq_rel);
}

void RequestMetricsCollector::mark_active() {
    active_inference_.fetch_add(1, std::memory_order_acq_rel);
}

void RequestMetricsCollector::end_request(const RequestMetricsSample& sample, bool was_active) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (sample.succeeded) {
            ++totals_.requests_succeeded;
        } else {
            ++totals_.requests_failed;
        }

        // Throughput counters are aggregated only for completed requests so token numerators can
        // never be added without their matching prefill/decode time denominators.
        if (sample.succeeded) {
            totals_.prompt_tokens += sample.prompt_tokens;
            totals_.generated_tokens += sample.generated_tokens;
            totals_.prefill_tokens += sample.prefill_tokens;
            totals_.decode_tokens += sample.decode_tokens;

            if (sample.has_ttft) {
                const double value = nonnegative_finite(sample.ttft_ms);
                ++totals_.ttft_count;
                totals_.ttft_sum_ms += value;
                totals_.ttft_max_ms = std::max(totals_.ttft_max_ms, value);
            }
            if (sample.has_prefill) {
                const double value = nonnegative_finite(sample.prefill_ms);
                ++totals_.prefill_count;
                totals_.prefill_sum_ms += value;
                totals_.prefill_max_ms = std::max(totals_.prefill_max_ms, value);
            }
            if (sample.has_decode) {
                const double value = nonnegative_finite(sample.decode_ms);
                ++totals_.decode_count;
                totals_.decode_sum_ms += value;
                totals_.decode_max_ms = std::max(totals_.decode_max_ms, value);
            }

            totals_.speculation_drafted += sample.speculation_drafted;
            totals_.speculation_accepted += sample.speculation_accepted;
            totals_.pld_hits += sample.pld_hits;
        }
        active_requests_.fetch_sub(1, std::memory_order_acq_rel);
        if (was_active) {
            active_inference_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

void RequestMetricsCollector::mark_server_started() {
    std::lock_guard<std::mutex> lk(mtx_);
    if (!server_start_) {
        server_start_ = std::chrono::steady_clock::now();
    }
}

double RequestMetricsCollector::uptime_seconds() const {
    std::lock_guard<std::mutex> lk(mtx_);
    const auto start = server_start_.value_or(start_);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

RequestMetricsSnapshot RequestMetricsCollector::snapshot() const {
    std::lock_guard<std::mutex> lk(mtx_);
    RequestMetricsSnapshot out = totals_;
    out.requests_active = active_requests_.load(std::memory_order_acquire);
    return out;
}

RequestMetricsScope::RequestMetricsScope(RequestMetricsCollector& collector) : collector_(collector) {
    collector_.begin_request();
}

RequestMetricsScope::~RequestMetricsScope() noexcept {
    collector_.end_request(sample_, active_);
}

void RequestMetricsScope::mark_active() {
    if (active_) return;
    collector_.mark_active();
    active_ = true;
}

InferenceActivityScope::InferenceActivityScope(RequestMetricsCollector& collector) : collector_(collector) {
    collector_.active_inference_.fetch_add(1, std::memory_order_acq_rel);
}

InferenceActivityScope::~InferenceActivityScope() noexcept {
    collector_.active_inference_.fetch_sub(1, std::memory_order_acq_rel);
}

} // namespace mi::server_detail
