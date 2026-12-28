#pragma once
// AF_PAIR_CHECK=1: before the weights are loaded, both ranks compare the engine file, the settings and the environment and stop with the
// differing lines. Upstream's handshake exchanges only the rank number, so ranks with different builds or settings start and then
// hang or answer nonsense. With the knob at 0 nothing extra is sent, so both ranks need the same value.
//
// Wire format over the control socket, rank 0 first, then the worker: u32 magic, u32 length, text.

#include <string>
#include <vector>

namespace nc {

struct RuntimeConfig;

// One "name=value" line per item, sorted. Names that differ between ranks by design are left out, secrets are hashed.
std::string af_pair_text(const RuntimeConfig& rt);
// Text for af_pair_check, built before the control socket exists
void        af_pair_prepare(const RuntimeConfig& rt);

// "rank 0: X=1 | rank 1: X is not set" per difference, empty when equal
std::vector<std::string> af_pair_diff(const std::string& text0, const std::string& text1, int other_rank = 1);

// Exchanges the prepared text over connected sockets: rank 0 passes every worker, a worker passes its one socket to rank 0.
// Returns true when all texts are equal, or when the knob is off.
bool af_pair_check(int rank, const std::vector<int>& fds);
// The same with explicit text and time limit, for tests
bool af_pair_exchange(int rank, const std::vector<int>& fds, const std::string& mine, int timeout_ms, std::string& report);

} // namespace nc
