# Setting up ArcFlash Mistral 5 Flash with an AI agent

Run commands from the repository root on the **head Spark (rank 0)**. Its scripts manage the **worker (rank 1)** over SSH. See the [Quick Start](README.md#quick-start-2x-dgx-spark) and [`arcflash/guide/INSTALL.md`](arcflash/guide/INSTALL.md) for download and cabling details.

For a review, code change, or documentation task, skip installation. Keep checks local unless the user asks for a live test.

## 1. Check the pair before changing anything

- Confirm the two hostnames and which Spark will serve the API. Check `git status --short --branch` and `git rev-parse --short HEAD`. Preserve local edits. Review `arcflash/local.sh` before running scripts that source it as Bash.
- On **both Sparks**, check `nvidia-smi -L`, `docker info`, `docker ps -a`, `free -h`, and `df -h`. Expect one GB10 per host, 128 GB of unified memory per Spark, and Docker with NVIDIA GPU support. Identify existing workloads (for example `dsv41-1017-exl3-tf` from `ArcFlash-DSV41`) and anything listening on the requested API port (default `8888`).
- **Memory headroom:** Keep at least `3.0 GiB` free on both ranks while serving. Running headless (no desktop GUI) is strongly recommended when serving `4,194,304` tokens (`AF_KV_SPLIT=2`) with all optional weight copies.
- Check for Bash 4.4+ (Bash 5+ on Sparks), Python 3, Git, curl, and passwordless SSH from head to worker.
- Verify the ConnectX-7 200 GbE RoCE v2 link between both Sparks (`ibv_devinfo`, MTU 9000, active fabric route) and confirm NFSv4.2 or mirrored storage for the ~170 GiB FITQ2 checkpoint.

**Before proceeding**, summarize what is running, available disk/RAM, expected downloads or builds, and downtime. Unless already authorized, ask before stopping another serving model, starting large downloads, changing host/network settings, or exposing the API beyond localhost.

## 2. Pick a preset

`AF_PROFILE` selects a preset from [`arcflash/presets/`](arcflash/presets/). See [`arcflash/guide/PRESETS.md`](arcflash/guide/PRESETS.md) for every knob and tradeoff.

| Goal | Preset | KV Pool / Slots | Notes |
|---|---|---:|---|
| Fastest verified serving | `max` | `4.19M` / `8` | `+20.2%` 128K prefill (`3,665 tok/s`, `SAME_BITS` prefill kernels), `+26%` to `+88%` group delivery, streamed vision, `>= 3.01 GiB` free RAM verified across `h2h-f`, `checks-f`, and `fill-a`. |
| Daily 4M pool without speed knobs | `turbo` | `4.19M` / `8` | **Caveat:** pre-fix `turbo` dipped to `2.0 GiB` free; add `AF_VISION_RESIDENCY=stream` + arena knobs (or use `max`) until `turbo` inherits `max` memory settings. |
| Shared long prefixes across agents | `agents` | `4.19M` / `8` | Extra prefix checkpoints in memory. |
| Strict token parity on 4M pool | `quality` | `4.19M` / `8` | Refuses speed knobs that can change tokens beyond split KV. |
| Replicated KV (no split exchange) | `sprint` | `1.64M` / `4` | Replicated KV baseline; used for `AF_STRICT_SUMS=1` proofs. |
| Mia upstream baseline | `upstream` | `1.64M` / `4` | Upstream settings for paired A/B runs (`--neutral` disables all `AF_*` knobs). |

## 3. Configure and build

**Existing installation?** If ArcFlash is already running and only needs verification, [skip to the checks](#5-verify-and-hand-off). If another model (such as `ArcFlash-DSV41`) owns port `8888`, coordinate cleanly via `arcflash/swap.sh` or get approval before stopping it.

Create `arcflash/local.sh` from [`arcflash/local.sh.example`](arcflash/local.sh.example) only if missing. Keep `arcflash/local.sh` private (gitignored).

- Set `AF_WORKER` to the worker SSH alias or `user@host`, `AF_MODEL_DIR` to the `NemoChonk-Flash-422B-A24B-Preview-FITQ2` directory, and `AF_PROFILE` (recommended: `max`).
- For local-only use or benchmarking, bind `AF_HOST=127.0.0.1` (and use an alternate port like `8890` if testing beside another service). Never commit or print API keys.
- Run a read-only preflight before building or starting:

```bash
./start-arcflash.sh --check
./start-arcflash.sh --dry-run
python3 arcflash/fleet-doctor.py
```

Expect both ranks in the fleet doctor output with healthy RoCE links and matching settings.

## 4. Build, ship, and start

1. **Build engine and runtime image** (on rank 0 while stopped, or on an arm64 build host such as a MacBook/Mac mini with Podman/Docker):
   ```bash
   arcflash/build.sh
   ```
   After a local Docker build on a Spark, restart Docker while stopped (`sudo systemctl restart docker`) so `dockerd` releases BuildKit RSS before serving `4.19M` KV.
2. **Ship to worker** (and to rank 0 if built remotely):
   ```bash
   arcflash/ship.sh
   ```
3. **Start the pair:**
   ```bash
   ./start-arcflash.sh AF_PROFILE=max
   ```
   Wait for both ranks to confirm identical knob digests (`AF_LOG_KNOBS`), symmetric optional copies, and HTTP `/health` `200 OK`.

## 5. Verify and hand off

Run read-only status and smoke checks after startup:

```bash
arcflash/status.sh
python3 arcflash/fleet-doctor.py
curl -sf http://127.0.0.1:8888/health
```

- Confirm both ranks run the same engine ID, zero containers errored, and lowest free RAM stays `>= 3.0 GiB` on both Sparks.
- For hardware qualification of a new build or knob, follow [`arcflash/guide/FIRST_DAY.md`](arcflash/guide/FIRST_DAY.md) and [`arcflash/guide/CLUSTER_DAY.md`](arcflash/guide/CLUSTER_DAY.md) using `arcflash/bench/ab.py` (always run `ab.py plan` before launching a live matrix). Keep NVMe / disk-backed KV caching disabled (`AF_SESSION_DISK=0`) during speed, quality, and leaderboard benchmarks so disk I/O and cross-restart cache hits never contaminate results (enable it only for dedicated disk-tier session tests).
- **If startup fails**, inspect `arcflash/status.sh`, the archive directory printed by the launcher, or run `arcflash/hang-capture.sh` before restarting. Never run unbounded streaming logs (`docker logs -f`, `tail -f`).
- **Safe stop:** `./stop-arcflash.sh` cleanly stops both ranks and confirms 0 `arcflash-m5` containers remain on either Spark.

Give the user the served URL ending in `/v1`, engine ID, preset, lowest free RAM on both ranks, checks passed/skipped, and the stop command (`./stop-arcflash.sh`).
