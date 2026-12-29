# gpuemu: run the engine's CUDA kernels on a CPU

A functional emulator. The real `.cu` files are compiled by the real nvcc to PTX, every kernel a program launches is translated to
C++ at its first launch, and a replacement CUDA runtime (`libgpuemu.so`) runs it on ordinary Linux arm64 cores. `tests/test_kernels.cu`
and other CUDA programs link unchanged. There is no GPU, no driver and no CUDA library underneath.

It answers "does this kernel compute the right thing, and is it free of memory, synchronisation and ordering mistakes". **It says nothing
about speed.** Times printed by a program under the emulator are host CPU times and must never be quoted as results.

## Quick start

From the repository root on the Mac (each call starts one container with at most 4 GB of memory, `EMU_MEM=6g` changes that):

```
tools/gpuemu/run.sh -s 'fitq2_round9*,gdp_rank3'       # suites of tests/test_kernels.cu, one process per suite
tools/gpuemu/run.sh -t tools/gpuemu/selftest.cu        # checks the emulator itself
tools/gpuemu/run.sh -t tools/gpuemu/test_mesh.cu       # RDMA collectives between 2 and 4 emulated ranks
tools/gpuemu/run.sh -t tests/af/my_test.cu -- --flag   # your own program with its own main()
tools/gpuemu/run.sh -x python3 tools/gpuemu/mutate.py list   # any command inside the container
EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_STREAMS=rand EMU_SEED=7 tools/gpuemu/run.sh -s fitq2_round20_kernels
```

`run.sh -h` lists its options. All `EMU_*`, `NC_*` and `AF_*` variables of the calling shell are passed into the container. On a shared machine
wrap the call in `slot.sh emu 2`. After the first run, `slot.sh build 3 tools/gpuemu/run.sh -P ...` does the compiling for a changed program outside the emulator
slot. Files go to `build/emu` (choose another directory with `-b`): objects, one log per suite in `log/`,
translated kernels in `cache/` (named by the hash of PTX, translator and options, safe to delete), and in `manifest/` the list of kernels
each program used, so that the next run compiles them in parallel at start.

Exit code: 0 passed, 97 checker error, 98 crash, 124 time limit, 137 killed (usually the memory limit), anything else comes from the program. **A line
`[gpuemu] warning` is a finding too**: reads of shared memory nobody wrote, often a missing barrier, only warn by default. With `-s` such a suite
is marked `WARN` and `run.sh` fails, a program started with `-t` still ends with 0. `EMU_UNINIT=error` turns these warnings into errors.

A small program with its own `main()` that uses two ranks needs about half a minute the first time, compiling the whole engine and translating the
20 kernels it launches included, and 17 seconds after that (measured with a warm compiler cache). Only launched kernels are translated.

## Writing a test

Any `.cu` with a `main()` works: allocate, launch, copy back, compare with a host reference. It is linked with all objects of `src/`,
including `src/af`. For several ranks include `fake_mesh.h`:

```
#include "fake_mesh.h"
run_ranks(2, [](int rank, int world, nc::RdmaMesh& mesh, cudaStream_t s) {
    launch_rdma_allreduce_bf16(mesh.dev(), in, out, n, s);      // both ranks run at the same time
});
```

Each rank is a host thread with its own emulated GPU. A test that needs a real process per rank, because it kills one or wants the TCP
control channel, forks before the first CUDA call: `tests/af/rdma_fault.cu` does that. `src/rdma_mesh.cpp` runs unmodified, proxy thread and start-up self tests included.
Only libibverbs underneath is replaced: writes are bounds checked against the registered regions, ordering holds within a queue pair and
not between queue pairs, payloads are read when the write is delivered, and send slots return only through polled completions. Host tests
of an engine helper without a kernel do not need the emulator.

A new kernel should pass, in this order:

1. the default run,
2. `EMU_RACE=2`, which finds most of what the default run misses (see "Mutation test"),
3. `EMU_TRACK_INIT=1 EMU_UNINIT=error`,
4. `EMU_LOCKSTEP=off`,
5. `EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand` with a few seeds,
6. `EMU_ORDER=1` if it touches streams or events, `EMU_WIRE_US=200 EMU_STREAMS=rand` if it communicates.

A test also needs a comparison with a reference. A kernel that reads a wrong but valid row makes no mistake a checker could name. Data that
differs per row, page and expert, a page table that is not the identity, and counts that leave a remainder make such errors visible.

## Options

| Variable | Values (default first) | Meaning |
|---|---|---|
| `EMU_CTA_ORDER`, `EMU_THREAD_ORDER` | `fwd`, `rev`, `rand` | order in which blocks and threads are started and resumed |
| `EMU_SEED` | 1 | seed of every random choice |
| `EMU_WORKERS` | all cores | host threads that execute blocks |
| `EMU_SERIAL` | 0 | 1: one block at a time (cooperative kernels then hang, on purpose) |
| `EMU_ONE_BY_ONE` | | comma separated texts: kernels with one of them in their name run one block at a time, in order. See "Comparing two runs bit by bit" |
| `EMU_RESIDENCY` | `hw`, a number | how many blocks are in flight. `hw` follows 20 SMs and the shared memory, thread and block limits per SM, so a kernel that needs more blocks at once than the GPU can hold is reported as a hang |
| `EMU_STREAMS` | `eager` | every operation completes at submission |
| | `async` | streams run concurrently on host threads, as on hardware |
| | `lazy` | nothing runs until the host waits, and then only what the wait needs. Finds missing waits |
| | `rand` | deferred, executed in a random legal order. Finds missing event dependencies. What is ready also runs when the host has made no call for 20 ms |
| `EMU_LOCKSTEP` | `full`, `cp`, `off` | see "Warps" below |
| `EMU_ON_ERROR` | `abort`, `continue` | stop at the first checker error or go on and exit with 97 at the end |
| `EMU_UNINIT` | `warn`, `error`, `off` | reads of shared memory nobody wrote, and of device memory with `EMU_TRACK_INIT=1` |
| `EMU_POISON` | 1 | fill fresh device and shared memory with a pattern (0: zeros) |
| `EMU_TRACK_INIT` | 0 | 1: report reads of device memory nobody wrote (slower) |
| `EMU_RACE` | 0 | report races, 1 as warnings, 2 as errors (slower, and needs up to four times the memory of the buffers that kernels write). See "Races" below |
| `EMU_WARPS` | `run`, `fair` | `run`: a warp keeps going until it blocks, the most hostile order for code that forgot a `__syncthreads()`. `fair`: warps take turns at every warp level operation, closer to hardware |
| `EMU_FADD` | `round` | every `atomicAdd` of a float rounds, so the last bit of a sum depends on the order of the blocks, as on hardware |
| | `exact` | the cell holds the exact sum so far, rounded once. The result is the same in every order. See "Comparing two runs bit by bit" |
| `EMU_GEMM` | | `shape`: the order in which a cuBLAS GEMM adds up depends on its numbers of rows and columns. See "Comparing two runs bit by bit" |
| `EMU_ORDER` | 0 | 1: report work on different streams that touches the same memory without an order in between, 2: also explain every event wait. See "Stream order" below |
| `EMU_ORDER_TRACE` | | file that receives one JSON line per operation: stream, kernel, waits, ranges read and written (needs `EMU_ORDER`) |
| `EMU_HANG_SEC` | 120 | report a hang, with the position of each waiting thread, after this time without progress |
| `EMU_WIRE_US`, `EMU_HCAS` | 0, 2 | random delay per RDMA write in microseconds, number of rails |
| `EMU_RETRY_MS` | 600 | time until a write to a dead peer, queue pair or link completes with "transport retry counter exceeded". The queue pair is then in the error state and flushes everything else, as on hardware |
| `EMU_RDMA_FAULT` | | faults in the RDMA writes of this process: `drop@S[/R]`, `delay@S=MS`, `err@S[/R]`, `cut@S[=MS]`, comma separated. `S` is the sequence number of the collective, `R` the rail, `r<N>:` in front limits one to emulated device N. See the head of `emu_verbs.cpp`; `gpuemu_rdma_fault(spec)` adds more at run time |
| `EMU_DEVICES`, `EMU_MEM_GB` | 1, 119.7 | what the program sees (`run_ranks` raises the device count itself) |
| `EMU_ATS` | 0 | 1: kernels may dereference plain host pointers, as on GB10. Such accesses are not bounds checked |
| `EMU_JIT_JOBS` | 4 (`run.sh`: 2) | parallel kernel compilations |
| `EMU_TRANSLATE_ONLY` | 0 | 1: compile the kernels of `EMU_MANIFEST` into the cache and exit instead of launching the first kernel. This is build work, it needs no emulator slot |
| `EMU_KEEP_CPP`, `EMU_CXXFLAGS` | | keep the generated C++, add compiler flags |
| `EMU_VERBOSE`, `EMU_PROFILE` | 0 | 1: log launches, print host time per kernel |
| `EMU_HOME`, `EMU_CACHE`, `EMU_MANIFEST` | set by `run.sh` | where the translator, the kernel cache and the kernel list live |

## Comparing two runs bit by bit

Two runs of upstream itself differ in the last bits, on hardware most likely too. There are two sources, and one option for each:

| Source | Kernels | Option |
|---|---|---|
| float sums with `atomicAdd` across blocks, rounded in the order of arrival. They correct the zero point in front of a 5-bit W2 | `*relu2_a8*`, `fitq_moe_w2_a8_imma_kernel` | `EMU_FADD=exact` |
| lists filled through an atomic write cursor: the order of the entries, and which of several equal scores gets in | `dsa_prefill*`, `af_dsa_*` | `EMU_ONE_BY_ONE=dsa_prefill,af_dsa_`. Two different kernels, such as `AF_DSA_PIPE` and the one it replaces, still give two orders: compare them with `AF_STRICT_SUMS=1` |

Always repeat the run without any change as a control in the same job. A difference says something about the change only if the control is identical.

The opposite trap is a GEMM that a change cuts into other groups of rows. cuBLAS repeats its bits for the same call, but it may choose another
algorithm for another shape, and on a GX10 a few words per million then differ. Here every row gives the same bits however the rows are cut, so
such a test passes. Set `EMU_GEMM=shape` for every claim that new cuts keep the bits (`tests/af/optc_tiles.cu` does it itself).

## Stream order

`EMU_ORDER=1` records which 4-byte words every kernel, copy, memset and BLAS call loads and stores, and which operations are ordered by
stream order, event waits, the NULL stream or a host wait. Two operations that touch the same word, one of them with a store, must be
ordered. Otherwise the run stops with both kernels, their streams, the buffer and the offset:

```
no order between fitq_wide_kernel (stream 5, operation 212) writes and rdma_pack_kernel (stream 6, operation 214) reads 2048 bytes from ...
```

One eager run covers every legal schedule of the operations it has seen, so there is no need to be lucky with `EMU_STREAMS=rand`. With
`EMU_ORDER=2` the summary at exit takes one event wait away at a time and says which accesses would lose their order. A wait that is
reported as `0 of n needed` protects nothing that was observed in this run, which is either a redundant wait or a gap in the test:

```
wait: stream 5 before gdp_scan waits for stream 7 after gdp_prep: 63 of 64 needed, for example gdp_prep (...) writes and gdp_scan (...) reads ...
```

A test can name buffers and streams for the report. Both functions exist only in the emulator, so declare them weak:

```
extern "C" __attribute__((weak)) void gpuemu_name(void* p, size_t bytes, const char* name);
extern "C" __attribute__((weak)) void gpuemu_name_stream(cudaStream_t s, const char* name);
extern "C" __attribute__((weak)) void gpuemu_mark(const char* text);              // a line in the trace that starts a new part
extern "C" __attribute__((weak)) unsigned long long gpuemu_schedule();            // hash of all operations since the last call: stream, name and grid, in the order of submission
```

`tools/gpuemu/order_diff.py TRACE` compares the parts of one trace: which operations a switch added, removed or moved. A part whose schedule
equals the first one is reported, because a switch that changes nothing was probably not active in the test.
`gpuemu_schedule()` answers the same question inside a test, without `EMU_ORDER` and at no cost (`tests/af/trunk_engine.cu`).

Not tracked: accesses by the CPU and the NIC, and the order of nodes inside one CUDA graph (a graph launch is one operation). RDMA kernels
of one channel share its sequence counter, so two collectives that are open at the same time on different streams are reported too. It works
in every `EMU_STREAMS` mode. `eager` is the fastest.

## Races

`EMU_RACE` remembers who touched a byte last and compares barriers, not timing. A race is therefore usually reported even when this run
happened to produce the right result:

- **Shared memory**: written by one thread and read or written by another, or read by one warp and overwritten by another, without a barrier
  in between. The write of a `cp.async` counts from its issue on.
- **Global memory, within one launch**: the same between two warps of a block, and between two blocks at any time. Storing the value that is
  already there is not reported, storing two different values is. Kernels whose blocks wait for each other (volatile, relaxed, acquire or
  release accesses to global memory) are only compared within a block. After a block has executed a global atomic, a load and a store of different
  blocks are no longer reported, two stores still are. In buffers above 32 MiB a load that comes before the overwriting store is only seen
  where a kernel has stored something before.
- **Flags** in kernels that wait for each other: a flag that is stored without `.release`, or an arrival counter that is incremented, while an earlier
  store of the thread, or of a thread it has synchronised with, has not been covered by a fence. Data of another block or of the network card
  that is read after a flag was polled without `.acquire` and without a fence behind the loop. A single `ld.global.cv` counts as data, not as a flag.
- **Data from another rank** that is read although nobody has looked at a flag that came later on the same queue pair, for example when a
  kernel waits for one rail of two, or when a slot is reused too early. Data that had arrived before the kernel started is accepted, because the
  host may have waited for it. Only ranks in one process (`run_ranks`) are covered. `EMU_WIRE_US=200` makes late arrivals likely.

Not checked: the scope of a fence (`.gpu` or `.sys`), stores that no barrier connects to the thread that raises the flag, the order between two
`.relaxed` stores, and races between kernels of different streams (use `EMU_ORDER`). The rules follow the PTX memory model as implemented here.
They have not been compared with the chip.

## Mutation test

`mutate.py` copies engine sources, puts one typical mistake into each copy (a `cp.async` wait, a barrier or a fence left out, a bound off by one, a
wrong page or row index, an atomic turned into a plain increment, an event wait left out or recorded too early) and checks whether the
emulator names it. `mutants.cu` holds the test cases. The unchanged kernels have to stay silent in every mode.

```
slot.sh build 3 tools/gpuemu/run.sh -x python3 tools/gpuemu/mutate.py build
slot.sh emu 2   tools/gpuemu/run.sh -x python3 tools/gpuemu/mutate.py run [name patterns] [-m modes]
slot.sh build 3 tools/gpuemu/run.sh -x python3 tools/gpuemu/mutate.py translate      # after a change of the translator, saves time in the emulator slot
```

Result of 2026-12-27, 62 mistakes in 15 kernel and device functions and in stream code:

| Found by | Mistakes | Which |
|---|---|---|
| default run | 29 | every missing `cp.async` wait and the barrier behind it, bounds that leave a buffer, a page number out of range. 10 of them are only a warning about uninitialised shared memory |
| `EMU_RACE=2` | 12 | missing barriers around reused shared memory, a missing atomic, blocks that write the same row, a missing fence or acquire, a wait for only one of two rails |
| `EMU_TRACK_INIT=1 EMU_UNINIT=error` | 6 | a wrong row, a missing page table, a load behind the valid length, a wrong chunk count, if the test leaves that memory unwritten |
| `EMU_WIRE_US=200` | 1 | an arrival counter that is off by one: the ranks hang, and the hang is reported |
| `EMU_ORDER=1` | 2 | an event wait left out, an event recorded too early |
| only a comparison with a reference | 6 | `bq4_causal_bound` (one key too many in the causal mask), `kv_next_row` and `kv_flat_page` (row of a neighbour, page table ignored), `wait_no_peer`, `wait_no_sync`, `finish_no_sync` (the start-up test of the mesh sees wrong sums) |
| nothing | 1 | `post_relaxed`: length and sequence number both stored with `.relaxed`, so the proxy could see the new number with the old length |
| harmless | 5 | the change has no effect, `mutate.py` prints the reason |

Before the audit the emulator noticed none of the global memory races, no missing fence, no missing acquire and not the wait for one rail.


## What is checked

Errors name the kernel, the block, the thread, the PTX line and the instruction.

- Global memory: out of bounds and use after free, to the byte (every allocation has guard zones), misalignment, optionally uninitialised reads.
- Shared memory: out of bounds, misalignment, uninitialised reads, reads of a `cp.async` destination before its wait.
- Optionally races in shared and global memory and missing fences.
- `shfl`, `vote`, `match`, `mma`, `ldmatrix`, `bar.warp.sync`: lanes of the member mask that wait at different instructions, exited or
  never arrive, calls by a lane outside its own mask, `bar.sync` that not all threads can reach.
- Runtime: launch limits (threads, shared memory, grid), ranges of copies, memsets and BLAS operands, calls that are illegal during graph
  capture, RDMA writes outside registered memory, completion queue overrun.
- Hangs, including two ranks that wait for each other.
- An instruction or runtime call the emulator does not know is always a hard error, never skipped. `ptx2cpp.py --check file.ptx` lists
  unsupported instructions of a module without running anything.

`selftest.cu` contains one deliberate mistake per checker and compares every implemented instruction family with an independent host version.
The lane layouts of `mma` and `ldmatrix`, the selectors of the scaled FP8 `mma`, `shf`, `bfe`, `bfi` and the rounding, clamping and NaN rules of `cvt`
were written down from the PTX ISA manual 9.5, not from the translator.

## How it works

`ptx2cpp.py` turns a PTX entry into one C++ function that executes one CUDA thread. `emu_core.cpp` runs each thread as a fiber, implements
the warp and block level instructions as rendezvous between fibers, spreads blocks over a worker pool and keeps cooperating blocks (and other
ranks) running while one of them polls. `emu_cuda.cpp` is the runtime: memory, streams, events, graphs with child and conditional nodes.
`emu_blas.cpp` holds the few cuBLAS and cuBLASLt calls of the engine, `emu_verbs.cpp` the fake libibverbs, `emu_rt.h` the instruction helpers.

### Warps

PTX leaves the relative order of lanes undefined between synchronising instructions. Hardware runs converged lanes in lockstep, and some
upstream kernels depend on that: a lane reads a shared cell that another lane of the same warp overwrites a few instructions later, or
reissues `cp.async` into a buffer the warp has just read, without `__syncwarp()`. `EMU_LOCKSTEP=full` reproduces the converged order for shared
memory (lanes with the lowest program counter go first, all loads of one instruction happen before the following store). After a `continue` that only
some lanes take, the hardware may choose another order. `cp` does so only around `cp.async`. `off` is strict PTX: a kernel that passes in this mode
does not rely on lockstep at all. Test new kernels with `off` too, and add the missing `__syncwarp()` if they fail there. `EMU_RACE=2` does not
replace this: it reports a lane that reads what another lane of its warp has stored, not a lane that overwrites what another lane has just read.

Upstream kernels known to need lockstep, found by running `tests/test_kernels.cu` with `off`:

| Kernel | Pattern |
|---|---|
| `fitq_a8_imma_prefill_kernel`, `fitq_a8_imma_prefill_relu2_a8_kernel`, `fitq_moe_w1_a8_imma_prefill_k128_kernel` | `cp.async` is issued into the buffer the warp has just read, no `__syncwarp()` in between |
| `dsa_prefill_dense_radix_reg_kernel` | a shared counter is read by all lanes and then overwritten by one of them |

### Known failure

`round5_kernels` fails in its last check with the default options. The same check, copied into a small program, passes with `EMU_WARPS=fair` and
with `EMU_THREAD_ORDER=rev`. The kernel is wrong, not the emulator:
`pca_finalize_sparse_draft_kernel` uses `s_dval[0]` first for the sum Z, which all threads read after a barrier, and then for the best key of
warp 0, without a barrier in between. When warp 0 is far ahead, the other warps normalise with the wrong number. `EMU_RACE=1` names both
instructions, also in `round2_decode_and_smqa` and `round7_wide_pca_b8`. On the GPU warp 0 has to finish its random race first, so a collision is
unlikely, but nothing excludes it. With a `__syncthreads()` right after
`inv_z` has been computed, all checks of the suite pass. `dist_draft_finalize_kernel` and `dist_pca_draft_finalize_kernel` have the same mistake. It is
reported by `EMU_RACE` in `flash_r5_hybrid_block_verify`, which passes by default. Commit 9f6e6c6 on `wip/decode` repairs those two, not
`pca_finalize_sparse_draft_kernel`.

### Coverage so far

`tests/test_kernels.cu --no-bench`, one process per suite, state of 2026-12-27:

- **46 of 57 suites pass with `EMU_RACE=2`** without a report or a warning, all 18 `fitq2_*` suites among them. They were run while the audit went on,
  so not all of them with the last commit.
- `flash_r5_hybrid_block_verify` and `round7_wide_pca_b8` pass by default and are reported by `EMU_RACE=2`, `round5_kernels` fails in both modes: the
  race described above in all three.
- Not finished in the time that was available, no wrong result seen: `p01_p02_block_verify_and_pca`, `round2_decode_and_smqa`, `round3_prefill_and_decode`
  (12000 to 20000 Monte Carlo launches each), `round4_gdp_and_moe`, `flash_r2_prefill_kernels`, and `round6_dsa_prefill`, `round7_qmma_w2_bn64`,
  `round9_cursors_and_shm_ring`. The last three passed with an older version of the emulator and have not been repeated to the end since. In
  `round6_dsa_prefill`, `EMU_RACE` gave a false report that has been corrected, but the suite has not been repeated in that mode.
  `slot.sh emu 2 tools/gpuemu/run.sh -s 'p01*,round2_*,round3_*,round4_*' -p 2 -T 7200` runs the long ones.
- `test_mesh.cu` (2 and 4 ranks: all-reduce on one and two rails, reduce-scatter with all-gather, broadcast, gather) passes with `EMU_RACE=2`, with `EMU_ORDER=1` and with `EMU_WIRE_US=200 EMU_STREAMS=rand`.
- `selftest.cu` passes by default and with `EMU_RACE=2`. A few commits earlier it also passed with `EMU_LOCKSTEP=off`, in reversed order, and with random
  orders and `EMU_STREAMS=rand`.
- Random and reversed orders, `EMU_TRACK_INIT` and `EMU_STREAMS` other than `eager` have not been run over whole suites.

## Limits of fidelity

- `rcp`, `sqrt`, `rsqrt`, `div`, `ex2`, `lg2`, `sin`, `cos`, `tanh` return correctly rounded or libm values. The hardware `.approx` forms are
  allowed these errors by the PTX ISA: `rcp` 1 ulp, `sqrt` 2^-23 and `rsqrt` 2^-22.9 relative, `div.approx` and `div.full` 2 ulp, `ex2` 2 ulp, `lg2` 2^-22 absolute
  near 1, and **`tanh.approx.f32` 2^-11 relative**, which is far coarser than the emulator. Two kernels that use the same instructions agree bit for
  bit here and on hardware. A kernel that swaps one of these functions for another formula, or a comparison with stored GPU output, needs a tolerance.
- FP `mma` sums the products of one instruction exactly and rounds once into the f32 accumulator. The order and intermediate precision inside
  the tensor core are not documented, so the last bit may differ from hardware when terms cancel. Integer `mma` is exact.
- cuBLAS results are those of a plain f32 GEMM, not bit identical to NVIDIA's kernels. They do not depend on the number of rows unless
  `EMU_GEMM=shape` is set, NVIDIA's can.
- Memory is sequentially consistent apart from what the host CPU reorders. A missing fence, release or acquire never changes the output here.
  `EMU_RACE` finds the usual cases, see "Races". Review the rest by hand.
- The order of warps within a block is legal but not the hardware's. Run `EMU_RACE=2` to find races instead of hoping for a bad order.
- `EMU_RACE` keeps one store and one load per word. Of several earlier accesses it compares with the latest, and lanes of one warp that store different
  values into one word with the same instruction are not reported.
- Global memory accesses are not ordered in lockstep.
- The `relu2_a8` kernels for 5 bit weights add the activation sums of their blocks with `atomicAdd(float)`, and the older MoE kernels their outputs. With several
  workers two identical runs therefore differ in the last bit of these sums, and after a few layers of 8 bit rounding by about 1 percent in the hidden state. The GPU
  has the same freedom. `EMU_FADD=exact` removes it. The sum is then closer to the true value than on hardware, by less than the rounding of the adds.
- `rand` stream order and random thread order sample the legal schedules. They do not prove anything about the ones not sampled.
- Caches, cache hints, prefetch, persisting L2 and priorities have no effect.
- Not supported (hard error): `.func` definitions (inline them), textures and surfaces, dynamic allocation in kernels, add with carry,
  `cudaDeviceGetAttribute` values other than those in `emu_cuda.cpp`, RDMA operations other than write, verbs parent domains (the mesh falls back
  to a normal protection domain). Ranks that are separate processes write into each other with `process_vm_writev`.
