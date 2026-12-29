# Four-slot WY3 prefill experiment

`AF_WY3_PF_TURBO=1` selects one extra kernel for the TP2 scan used by
`max` (`AF_GDP_WY3=3 AF_GDP_WY3_RING=4 AF_GDP_WY3_V32=0`). The knob is
off by default. It changes no preset, numerical bit or allocation. Run
both ranks with the same build and settings. Performance on GB10 is unverified.

## Reproduce the comparisons

The standalone test switches the knob in the same process and compares
the output, convolution history and FP32 state byte for byte. In gpuemu
it also checks that the expected launches changed. From the repository
root in the development container, use the normal gpuemu build and run
these cases with the 48-SM launch geometry.

```bash
export EMU_RESIDENCY=96 EMU_UNINIT=error EMU_TRACK_INIT=1
export EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_SEED=274
EMU_RACE=2 tools/gpuemu/run.sh -t tests/af/gdp_wy3.cu -- --turbo 1 --sms 48 --rows 33,129,257 --seg 0,80 --bound -20 --rounds 1
tools/gpuemu/run.sh -t tests/af/gdp_wy3.cu -- --turbo 1 --sms 48 --rows 32768 --bound -20 --rounds 1
```

## What changed

The scan uses one block per head and keeps all 64 value columns. It
consumes the four rows of W/Q tiles together. The two output warps
save twelve FP32 values per lane in shared memory across the first
barrier. The state update then uses one tile row at a time. The separate
triangular product keeps the original order of the first three key
tiles for warp 6 and all six for warp 7. There is no change to the
rounding points, including the TF32 conversions.

The first barrier ends all reads of the current slot. The sole consumer
can then release it while other warps do the state update. Producers
check only counter 0. The last iteration also publishes counter 1 so a
later V32 launch can use the original protocol. The producer loop is
specialized separately because factoring both kernels through a shared
helper changed the original kernel's generated code.

## Static audit

CUDA 13.3.1, `TARGET=spark`, revision `ad6473d` as control. Counts below
are from ptxas and `cuobjdump --dump-sass`. Loop counts include predicated
instructions and both paths of branches.

| Per 256-thread WY3 block | Control | Turbo |
| --- | ---: | ---: |
| Registers per thread | 128 | 128 |
| Shared bytes | 46,544 | 48,144 |
| Stack bytes per thread | 48 | 0 |
| Spill stores / loads in bytes per thread | 44 / 44 | 0 / 0 |
| Static scan HMMA / WARPSYNC / CTA barriers | 136 / 48 / 2 | 136 / 12 / 2 |
| GPU release fences per nonfinal step | 2 | 1 |

Both fit two blocks per SM, or 16 resident warps. This does not imply
that two scan blocks execute together. At 48 SMs with no reserved blocks,
20 scan blocks share the machine with 76 producers.

For 131,072 rows in four chunks of 32,768, each rank runs 40 layers
times 8,192 serial steps across 20 concurrent heads. That gives
6,553,600 head-steps. Per head-step, the scan executes 512 W/Q, 384
state and 36 triangular TF32 m16n8k8 products. At 2,048 FLOPs per
product this is 12,509,092,249,600 tensor FLOPs per rank, unchanged.
At four SM clocks per product the scan alone needs at least 3,728
SM cycles per head-step. This uses the calibration convention in
`tests/af/bench_layers.cu`. It excludes concurrent preparation, scalar
work and stalls.

| Logical traffic | Bytes per head-step | Bytes per rank at 128K |
| --- | ---: | ---: |
| Slot payload, once in each direction | 72,708 | 476,499,148,800 per direction |
| BF16 output | 2,048 | 13,421,772,800 |
| Control S/U shared reads and writes | 405,504 | 2,657,511,014,400 |
| Additional Q scratch and U reads | 24,576 | 161,061,273,600 |
| Removed thread-local stores and loads | 15,616 | 102,341,017,600 |

The slot counts W/Q, K/M, U-bar and one copy of the broadcast decay.
Each unsegmented launch also reads and writes 32,768 bytes of state
per head. Local stores cover all 256 threads. Only 8 load bytes per
thread are unconditional and the remaining 36 are read by 64 output
threads. These counts do not predict DRAM traffic.

## Estimated time sensitivity

The 150 ms threshold requires 1,145 saved critical-path cycles per
16-row step at an assumed 2.5 GHz. Neither head count nor TP degree
multiplies elapsed time. A scan-limited model charges 192 cycles for
the extra shared traffic at 128 bytes per cycle. It credits four
potential waits in the control loop:

* The next-ready acquire at 0x2df0 just before the first barrier moves
  to the beginning of the step where other warps can do useful work.
* The local reload at 0x3b30 feeds the second state batch. Its first
  dependent multiply is at 0x3dd0, only a few instructions away on
  the branch taken by warps 0 through 5.
* Two GPU fences at 0x4d80 and 0x4dc0 follow the next W/Q loads.
  The second orders the first credit store. Turbo moves one fence
  into the state update and skips the other on nonfinal steps.

Let L be the average **exposed cycles removed** at those four sites
after overlap. Do not also count the W/Q load latency, the nine late
output reloads at 0x4830 through 0x48c0, or savings from fewer
WARPSYNC instructions. The latter reloads can overlap the fence path.
The estimate is `(4L - 192) * 40 * rows / 16 / 2.5e6` milliseconds.

| Assumed L | 32K saved | 128K saved |
| ---: | ---: | ---: |
| 192 cycles | 18.9 ms | 75.5 ms |
| 256 cycles | 27.3 ms | 109.1 ms |
| 384 cycles | 44.0 ms | 176.2 ms |

Only the high-stall case clears the target. Break-even is about 335
cycles per site. SASS identifies dependencies but cannot measure L.
An earlier probe can miss an unprepared slot, and the output warps
do more shared reads. With producer stalls or good cache hits the
gain could disappear or reverse. Keep this opt-in pending paired
measurements. Compare the two RING=4 arms of
`build/af/bench_layers --only gdp --rows 26624,32768` and check cold
end-to-end prefill separately.

## Why FQ6 and fused W1 stayed unchanged

This estimate uses the layer inventory from the synthetic benchmark,
without inspecting checkpoint weights. Allow all 12 DSA Q projections
at N=1,024, 36 shared W1 at N=3,584 and four dense W1 at N=11,264 to
use the 256 by 128 path, K=5,632. The final-token LM head contributes
no long GEMM. Smaller tiles or sharded queries reduce coverage.

| At 128K, per rank | K128 tile iterations | INT8 operations | Logical input bytes |
| --- | ---: | ---: | ---: |
| FQ6 Q | 2,162,688 | 18,141,941,858,304 | 108,515,033,088 |
| Fused W1 | 30,638,080 | 257,010,842,992,640 | 1,537,296,302,080 |

Each iteration is 8,388,608 operations and 50,176 bytes including
256 row scales. At 1,024 MACs per SM clock the floor is 4,096 cycles.
The K loop has 128 IMMA, 128 I2FP, 128 FFMA, 16 LDSM and three
WARPSYNC per warp. FQ6 projection, FQ6 W1 and tile-8 FQ5 W1 use
254, 253 and 251 registers respectively, without spills. The 100,352
shared bytes allow one block per SM. FQ6 needs its own epilogue
because it lacks the FQ5 zero-point correction.

A throwaway W1 full-tile build with spread copies and four scales per
load used 255 registers and no spills. It removed the three WARPSYNC
sites but retained the conversions and products. The tile-8 loop's
641 instruction slots include 70 on the alternate copy branch. The
full path uses about 571 versus 578 in the prototype. Moving copies
out of the gaps before and between the IMMA trains shortened those
gaps by about 97 slots per warp. Allow 194 cycles for two warps per
scheduler, 192 cycles for 192 fewer 32-byte scale sector requests at
32 bytes per cycle, and about 50 cycles for synchronization. Even
rounding up to 440 cycles saved on every tile gives only 30.1 ms at
32K and 120.3 ms at 128K on 48 SMs at 2.5 GHz. The threshold needs
549 cycles. This already assumes no overlap of those savings and
applies the W1 estimate to FQ6 too.
