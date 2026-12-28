#pragma once
// One line per rank at startup that says which ArcFlash knobs differ from upstream's behaviour (AF_LOG_KNOBS).
// The launcher reads it and refuses a pair whose digests differ.

#include <string>

namespace nc {

// "[af] rank R digest=HEX NAME=value ...", the digest covers every knob, the list only those that differ from their off value.
std::string af_start_line(int rank);
void        af_log_start(int rank);

} // namespace nc
