#pragma once

#include "json.hpp"
#include "request_metrics.hpp"

#include <string>

namespace mi::server_detail {

Json build_stats_json(const RequestMetricsSnapshot& snapshot, double uptime_seconds = 0.0);
Json build_stats_json();

// GET or HEAD /v1/stats. Authentication, CORS and OPTIONS are handled by the normal dispatcher.
bool handle_stats(int fd, const std::string& method, const std::string& cors, bool keep_alive);

} // namespace mi::server_detail
