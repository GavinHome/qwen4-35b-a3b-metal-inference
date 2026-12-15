#pragma once

#include "server_state.hpp"

#include <string>

namespace mi::server_detail {

// Dispatches the read-only routes that are not part of the generation API. Returns false for an
// unrecognized route. Auth, host checks, CORS preflight and keep-alive policy stay in handle_connection().
bool handle_extra_route(ServerState& st, int fd, const std::string& method,
                        const std::string& route, const std::string& cors, bool keep_alive);

} // namespace mi::server_detail
