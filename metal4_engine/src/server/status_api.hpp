#pragma once

#include "json.hpp"
#include "server_state.hpp"

namespace mi::server_detail {

Json build_status_json(const ServerState& st);

// GET or HEAD /v1/status. This handler never acquires infer_mtx.
bool handle_status(ServerState& st, int fd, const std::string& method,
                   const std::string& cors, bool keep_alive);

} // namespace mi::server_detail
