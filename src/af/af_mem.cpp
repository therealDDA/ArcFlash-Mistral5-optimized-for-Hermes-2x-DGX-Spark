#include "af_mem.h"

#include <fstream>
#include <string>

namespace nc {

uint64_t af_mem_available() {
    std::ifstream mi("/proc/meminfo");
    std::string key, unit;
    uint64_t kb = 0;
    while (mi >> key >> kb >> unit) if (key == "MemAvailable:") return kb * 1024;
    return 0;
}

} // namespace nc
