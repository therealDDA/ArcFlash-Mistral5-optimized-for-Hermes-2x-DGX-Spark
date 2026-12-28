#pragma once
// AF_OP_RING=1: the last commands between the ranks, printed to stderr when the process gets SIGUSR2 (arcflash/hang-capture.sh does that).
// Both ranks number the commands from 1, so the first number at which the two lists differ, or at which rank 1 did not finish, is where
// a hang began. arcflash/lib/op_ring.py compares them.
//
//   [af-ring] rank 1 begin, 87 records, now 1766874191000000000
//   [af-ring] 1041 1766874190998112233 op=8 a=0 b=16384 c=0
//   [af-ring] 1041 1766874190999112233 op=8 end
//   [af-ring] rank 1 end

#include <cstdint>
#include <string>

namespace nc {

constexpr int AF_RING_RECORDS = 512;   // rank 1 writes two per command, so at least the last 256 commands are there

// Once per process, before the first command. Installs the signal handler and the printing thread when the knob is on.
void af_ring_start(int rank);
// Start of a command: as rank 0 sends it, as rank 1 has received it. One thread per process sends or receives commands.
void af_ring_op(uint32_t op, int32_t a, int32_t b, int32_t c);
// Rank 1: the command before is finished. Does nothing when there was none.
void af_ring_op_end();
std::string af_ring_text();

} // namespace nc
