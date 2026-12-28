# gpuemu: run the engine's CUDA kernels on a CPU

A functional emulator. The real `.cu` files are compiled by the real nvcc to PTX, every kernel a program launches is translated to
C++ at its first launch, and a replacement CUDA runtime (`libgpuemu.so`) runs it on ordinary Linux arm64 cores. `tests/test_kernels.cu`
and other CUDA programs link unchanged. There is no GPU, no driver and no CUDA library underneath.

It answers "does this kernel compute the right thing, and is it free of memory, synchronisation and ordering mistakes". **It says nothing
about speed.** Times printed by a program under the emulator are host CPU times and must never be quoted as results.

## Quick start

From the repository root on the Mac (each call starts one container through `~/arcflash-m5-work/dev.sh`, override with `GPUEMU_DEV`):

```
tools/gpuemu/run.sh -s 'fitq2_round9*,gdp_rank3'       # suites of tests/test_kernels.cu, one process per suite
tools/gpuemu/run.sh -t tools/gpuemu/selftest.cu        # checks the emulator itself
tools/gpuemu/run.sh -t tools/gpuemu/test_mesh.cu       # RDMA collectives between 2 and 4 emulated ranks
tools/gpuemu/run.sh -t tests/af/my_test.cu -- --flag   # your own program with its own main()
EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand EMU_STREAMS=rand EMU_SEED=7 tools/gpuemu/run.sh -s fitq2_round20_kernels
```

`run.sh -h` lists its options. All `EMU_*`, `NC_*` and `AF_*` variables of the calling shell are passed into the container. On a shared machine
wrap the call in `slot.sh emu 2`. Files go to `build/emu` (choose another directory with `-b`): objects, one log per suite in `log/`,
translated kernels in `cache/` (named by the hash of PTX, translator and options, safe to delete), and in `manifest/` the list of kernels
each program used, so that the next run compiles them in parallel at start.

Exit code: 0 passed, 97 checker error, 98 crash, 124 time limit, anything else comes from the program.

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

A new kernel should pass, in this order: the default run, `EMU_LOCKSTEP=off`, `EMU_CTA_ORDER=rand EMU_THREAD_ORDER=rand` with a few seeds, `EMU_STREAMS=lazy`
`rand` and `EMU_ORDER=1` if it touches streams or events, `EMU_WIRE_US=200` if it communicates, and once each with `EMU_RACE=2` and `EMU_TRACK_INIT=1`.

## Options

| Variable | Values (default first) | Meaning |
|---|---|---|
| `EMU_CTA_ORDER`, `EMU_THREAD_ORDER` | `fwd`, `rev`, `rand` | order in which blocks and threads are started and resumed |
| `EMU_SEED` | 1 | seed of every random choice |
| `EMU_WORKERS` | all cores | host threads that execute blocks |
| `EMU_SERIAL` | 0 | 1: one block at a time (cooperative kernels then hang, on purpose) |
| `EMU_RESIDENCY` | `hw`, a number | how many blocks are in flight. `hw` follows 20 SMs and the shared memory, thread and block limits per SM, so a kernel that needs more blocks at once than the GPU can hold is reported as a hang |
| `EMU_STREAMS` | `eager` | every operation completes at submission |
| | `async` | streams run concurrently on host threads, as on hardware |
| | `lazy` | nothing runs until the host waits, and then only what the wait needs. Finds missing waits |
| | `rand` | deferred, executed in a random legal order. Finds missing event dependencies |
| `EMU_LOCKSTEP` | `full`, `cp`, `off` | see "Warps" below |
| `EMU_ON_ERROR` | `abort`, `continue` | stop at the first checker error or go on and exit with 97 at the end |
| `EMU_UNINIT` | `warn`, `error`, `off` | reads of shared memory nobody wrote |
| `EMU_POISON` | 1 | fill fresh device and shared memory with a pattern (0: zeros) |
| `EMU_TRACK_INIT` | 0 | 1: report reads of device memory nobody wrote (slower) |
| `EMU_RACE` | 0 | report shared memory races, 1 as warnings, 2 as errors (slower): a word written by one thread and read or written by another, or read by one warp and overwritten by another, without a barrier in between. Accesses below 4 bytes are not tracked |
| `EMU_WARPS` | `run`, `fair` | `run`: a warp keeps going until it blocks, the most hostile order for code that forgot a `__syncthreads()`. `fair`: warps take turns at every warp level operation, closer to hardware |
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
```

`tools/gpuemu/order_diff.py TRACE` compares the parts of one trace: which operations a switch added, removed or moved. A part whose schedule
equals the first one is reported, because a switch that changes nothing was probably not active in the test.

Not tracked: accesses by the CPU and the NIC, and the order of nodes inside one CUDA graph (a graph launch is one operation). RDMA kernels
of one channel share its sequence counter, so two collectives that are open at the same time on different streams are reported too. It works
in every `EMU_STREAMS` mode. `eager` is the fastest.

## What is checked

Errors name the kernel, the block, the thread, the PTX line and the instruction.

- Global memory: out of bounds and use after free, to the byte (every allocation has guard zones), misalignment, optionally uninitialised reads.
- Shared memory: out of bounds, misalignment, uninitialised reads, reads of a `cp.async` destination before its wait, optionally races.
- `shfl`, `vote`, `match`, `mma`, `ldmatrix`, `bar.warp.sync`: lanes of the member mask that wait at different instructions, exited or
  never arrive, calls by a lane outside its own mask, `bar.sync` that not all threads can reach.
- Runtime: launch limits (threads, shared memory, grid), ranges of copies, memsets and BLAS operands, calls that are illegal during graph
  capture, RDMA writes outside registered memory, completion queue overrun.
- Hangs, including two ranks that wait for each other.
- An instruction or runtime call the emulator does not know is always a hard error, never skipped. `ptx2cpp.py --check file.ptx` lists
  unsupported instructions of a module without running anything.

`selftest.cu` contains one deliberate mistake per checker and compares every implemented instruction family with an independent host version.

## How it works

`ptx2cpp.py` turns a PTX entry into one C++ function that executes one CUDA thread. `emu_core.cpp` runs each thread as a fiber, implements
the warp and block level instructions as rendezvous between fibers, spreads blocks over a worker pool and keeps cooperating blocks (and other
ranks) running while one of them polls. `emu_cuda.cpp` is the runtime: memory, streams, events, graphs with child and conditional nodes.
`emu_blas.cpp` holds the few cuBLAS and cuBLASLt calls of the engine, `emu_verbs.cpp` the fake libibverbs, `emu_rt.h` the instruction helpers.

### Warps

PTX leaves the relative order of lanes undefined between synchronising instructions. Hardware runs converged lanes in lockstep, and some
upstream kernels depend on that: a lane reads a shared cell that another lane of the same warp overwrites a few instructions later, or
reissues `cp.async` into a buffer the warp has just read, without `__syncwarp()`. `EMU_LOCKSTEP=full` reproduces the converged order for shared
memory (lanes with the lowest program counter go first, all loads of one instruction happen before the following store). `cp` does so only
around `cp.async`. `off` is strict PTX: a kernel that passes in this mode does not rely on lockstep at all. Test new kernels with `off` too, and
add the missing `__syncwarp()` if they fail there.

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
instructions. On the GPU warp 0 has to finish its random race first, so a collision is unlikely, but nothing excludes it. A barrier before the
second use, or a separate array for the keys, should fix it.

### Coverage so far

51 of the 57 suites have passed with `--no-bench`, all `fitq2_*` ones among them. Four of them (`layer_pattern`, `wide_residual`, `round6_dsa_prefill`,
`round6_long_decode`) were not repeated after the last changes to the emulator. All `fitq2_*` suites, `gdp_rank3`, `relu2_and_router`,
`round7_paged_kv_and_16lane`, `round10_dsa_shared_prefix`, `flash_p6_dsa_8h_dev` and `flash_r5_seq_prefill_parity` also ran with `EMU_RACE=1` without a warning. Not finished, because the shared machine was too slow for them: `p01_p02_block_verify_and_pca`,
`round2_decode_and_smqa`, `round3_prefill_and_decode` (12000 to 20000 Monte Carlo launches each), `round4_gdp_and_moe`, `flash_r2_prefill_kernels`.
Every check they reached passed. Of the hostile modes, only `EMU_LOCKSTEP=off` and `EMU_RACE=1` have been run over whole suites. `EMU_CTA_ORDER`,
`EMU_THREAD_ORDER`, `EMU_TRACK_INIT`, `EMU_STREAMS` other than `eager` and `EMU_WIRE_US` have only been used on small programs or not at all.

## Limits of fidelity

- `rcp`, `sqrt`, `rsqrt`, `div`, `ex2`, `lg2`, `sin`, `cos`, `tanh` return correctly rounded or libm values. The hardware `.approx` forms are
  allowed these errors by the PTX ISA: `rcp` 1 ulp, `sqrt` 2^-23 and `rsqrt` 2^-22.9 relative, `div.approx` and `div.full` 2 ulp, `ex2` 2 ulp, `lg2` 2^-22 absolute
  near 1, and **`tanh.approx.f32` 2^-11 relative**, which is far coarser than the emulator. Two kernels that use the same instructions agree bit for
  bit here and on hardware. A kernel that swaps one of these functions for another formula, or a comparison with stored GPU output, needs a tolerance.
- FP `mma` sums the products of one instruction exactly and rounds once into the f32 accumulator. The order and intermediate precision inside
  the tensor core are not documented, so the last bit may differ from hardware when terms cancel. Integer `mma` is exact.
- cuBLAS results are those of a plain f32 GEMM, not bit identical to NVIDIA's kernels.
- Memory is sequentially consistent apart from what the host CPU reorders. A missing fence, `volatile` or release/acquire is usually **not** found.
  Review those by hand.
- The order of warps within a block is legal but not the hardware's. Run `EMU_RACE=1` to find races instead of hoping for a bad order.
- Global memory accesses are not ordered in lockstep and not checked for races.
- `rand` stream order and random thread order sample the legal schedules. They do not prove anything about the ones not sampled.
- Caches, cache hints, prefetch, persisting L2 and priorities have no effect.
- Not supported (hard error): `.func` definitions (inline them), textures and surfaces, dynamic allocation in kernels, add with carry,
  `cudaDeviceGetAttribute` values other than those in `emu_cuda.cpp`, RDMA operations other than write, verbs parent domains (the mesh falls back
  to a normal protection domain). Ranks that are separate processes write into each other with `process_vm_writev`.
