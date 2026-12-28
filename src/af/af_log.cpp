#include "af_log.h"

#include "af_knobs.h"

#include <cstdio>

namespace nc {

std::string af_start_line(int rank) {
    char head[64];
    std::snprintf(head, sizeof(head), "[af] rank %d digest=%016llx", rank, static_cast<unsigned long long>(af_digest()));
    std::string out = head;
    const std::string dump = af_dump(true);
    for (size_t at = 0; at < dump.size();) {
        const size_t end = dump.find('\n', at);
        const std::string item = dump.substr(at, end - at);
        if (item.rfind("AF_LOG_KNOBS=", 0) != 0) out += " " + item;
        if (end == std::string::npos) break;
        at = end + 1;
    }
    return out;
}

void af_log_start(int rank) {
    if (af(AF_LOG_KNOBS) == 0) return;
    std::printf("%s\n", af_start_line(rank).c_str());
}

} // namespace nc
