#include "extra_routes.hpp"

#include "stats_api.hpp"
#include "status_api.hpp"

namespace mi::server_detail {

bool handle_extra_route(ServerState& st, int fd, const std::string& method,
                        const std::string& route, const std::string& cors, bool keep_alive) {
    if (route == "/v1/status") {
        return handle_status(st, fd, method, cors, keep_alive);
    }
    if (route == "/v1/stats") {
        return handle_stats(fd, method, cors, keep_alive);
    }
    return false;
}

} // namespace mi::server_detail
