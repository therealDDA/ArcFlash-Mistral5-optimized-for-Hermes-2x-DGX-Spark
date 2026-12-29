# Install

Rank 0 is the Spark that you log in to. It runs half of the model, the HTTP server and all scripts. Rank 1 is the other Spark.
Nothing has to be installed on rank 1 except Docker.

## 1. Two nodes

- Connect both ConnectX-7 ports of one Spark with the ports of the other. Give each cable its own subnet (for example 192.0.2.0/30 and
  192.0.2.4/30) and use an MTU of 9000. The launcher finds the ports by comparing the subnets of both nodes, so it does not
  matter which port is cabled to which.
- `ssh user@spark-2 true` has to work from rank 0 without a question. Use a key.
- Docker has to work without `sudo` on both nodes, with the NVIDIA runtime.
- Stop other GPU programs. The launcher refuses to start next to a GPU container of another recipe.

`arcflash/fleet-doctor.py` shows both nodes side by side: driver, kernel, links, speed, MTU, memory, disk, clocks.

## 2. Weights

About 170 GiB per node. Rank 1 can read them from rank 0 over NFS, but its own copy makes a start faster and less dependent.

`arcflash/download.sh` handles downloading with `HF_HUB_DISABLE_XET=1`, verifying `fitq_manifest.json.sha256` when present, building
`nc_pca256.bin` via `tools/af_pca.py` when missing, capping memory (`MemoryMax=1500M`) if `arcflash-m5` is currently serving, and
optionally mirroring to rank 1 (`--sync-worker`, or automatically when `AF_WORKER_WEIGHTS=local` in `arcflash/local.sh`):

```bash
arcflash/download.sh --dry-run                       # Preview FITQ2 (default)
arcflash/download.sh --derisk --dry-run              # Derisked FITQ2
arcflash/download.sh --derisk --sync-worker          # download Derisked, build nc_pca256.bin, rsync to rank 1
```

Or manually with `hf` and `rsync`:

```bash
hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw \
  --revision 382e7a98a2a53b4e49c1c2e84782aa638bafaaef --local-dir ~/models/NemoChonk-Flash-422B-FITQ2
rsync -a ~/models/NemoChonk-Flash-422B-FITQ2/ user@spark-2:models/NemoChonk-Flash-422B-FITQ2/
```

A download can fill the memory of a Spark with page cache. Do it before the engine runs, not next to it.
`./start-arcflash.sh --verify-weights` hashes every file on both nodes and compares them.

### Draft head sidecar

The engine can use a small file, `nc_pca256.bin` (66.5 MiB), that speeds up drafting. The Derisked FITQ2 checkpoint omits it, so
`arcflash/download.sh` builds it automatically from the FITQ2 checkpoint with `tools/af_pca.py` (pass `--skip-pca` to opt out).
Without it each rank needs about 339 MiB more and drafting uses a slower path. You can also build it from one shard of the original
model (17 GiB), which can be deleted afterwards:

```bash
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview consolidated-00013-of-00013.safetensors --local-dir ~/models/head
.venv/bin/python scripts/build_pca_head.py --model-dir ~/models/head \
  --out ~/models/NemoChonk-Flash-422B-FITQ2/nc_pca256.bin --rank 256
```

Copy the result to rank 1 as well if it has its own copy of the weights.

### Derisked checkpoint and weight overlays

Pass `--derisk` (or set `AF_DERISK=1` in `arcflash/local.sh`) to serve `Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw`
from `$HOME/models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw` under model name `NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw`.
`--derisk` overrides a Preview `AF_MODEL_DIR` in `arcflash/local.sh` cleanly unless you also pass `AF_MODEL_DIR=...` on the command line.

```bash
./start-arcflash.sh --derisk --download max          # download, build nc_pca256.bin, and boot max preset
./start-arcflash.sh --derisk max                     # boot an already-downloaded Derisked checkpoint
```

To apply a weight overlay (`.safetensors` file or folder containing `overlay.safetensors`), pass `--weight-overlay` or set
`AF_WEIGHT_OVERLAY` in `arcflash/local.sh`. The launcher mounts it read-only at `/overlay` on both ranks, verifies readability on both
nodes during preflight, and passes `--weight-overlay /overlay` to `nemochonk_engine`:

```bash
./start-arcflash.sh --weight-overlay /data/overlay.safetensors --dry-run
```

## 3. Python for the HTTP server

On rank 0, in this folder:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pillow 'mistral-common[opencv]>=1.13.1' huggingface_hub
```

Keep the version number: with the newest numpy, `pip` otherwise picks 1.9.1, which cannot read this model's tokenizer. The start checks it with a
short chat, and the HTTP server does not run without the official tokenizer.

Another environment works too, set `AF_PYTHON` in `arcflash/local.sh`.

## 4. Settings

```bash
cp arcflash/local.sh.example arcflash/local.sh
```

Fill in `AF_WORKER` (rank 1) and `AF_MODEL_DIR`. `arcflash/local.sh.two-aliases.example` is ready for two nodes that are named `spark-a` and
`spark-b` in `~/.ssh/config`. `arcflash/config.sh` prints every setting and where its value came from.

## 5. The engine

The engine and the runtime image are separate. An engine build is a folder named after its hash with a manifest. The start copies it to
rank 1 when it is missing there and checks every hash on both nodes. The runtime image holds CUDA 13.3.1, NCCL and the RDMA user space.

**On rank 0:**

```bash
arcflash/build.sh
```

Do this while no engine is running, because compiling next to a loaded model can exhaust the memory. After building an image, restart Docker
before the first start (`sudo systemctl restart docker`), so that it gives back the memory of the build.

**On another arm64 machine**, for example a Mac with Podman or Docker, in a clone of this repository:

```bash
arcflash/build.sh --save runtime.tar                                  # engine and image
AF_ALLOW_REMOTE=1 arcflash/ship.sh --dry-run --image runtime.tar user@spark-1 user@spark-2
AF_ALLOW_REMOTE=1 arcflash/ship.sh --image runtime.tar user@spark-1 user@spark-2
```

`AF_ALLOW_REMOTE=1` is needed because the scripts never contact another host from a machine that is not a DGX Spark. The clone
on rank 0 must have the same sources as the build. Otherwise name the build: `AF_ENGINE=<id>`. `arcflash/build.sh --list` shows the ids.

## 6. Start

```bash
./start-arcflash.sh --dry-run      # settings, memory plan and commands
./start-arcflash.sh --check        # every check on both nodes
./start-arcflash.sh
```

The start waits until both ranks are ready, reads their logs (RDMA active, two rails, pool size, equal settings on both ranks), starts the HTTP
server and sends a few requests. The first start takes the longest, because the weights are read from disk.

### Clients

The address is `http://<rank 0>:<AF_PORT>/v1`, the name of the model is `AF_MODEL_NAME`. A follow-up is fast when the client sends the conversation back as it was,
because then the engine only reads what is new. Three things help with that:

- **Send the reasoning back.** The server returns it as `reasoning_content` and expects it there again. It stays in the prompt, also that of earlier turns,
  and it **counts against the context**. `NC_DROP_OLD_REASONING=1` in `arcflash/local.sh` leaves out the reasoning before the last question, as the original
  server does. That saves context, but with every new question the last answer is read again, with all its tool calls. Only the exact value `1` counts.
  `--neutral` and the preset `upstream` set it by themselves, and the start says so.
- **Keep one reasoning effort per conversation.** It stands in the prompt between the tools and the first question. After a change the whole conversation is usually
  read again, system prompt and tools included. Two clients with different default efforts share nothing for the same reason.
- **Hermes** removes the reasoning before it sends a conversation, unless its configuration has this line:

  ```yaml
  model:
    reasoning_echo: true
  ```

  The line is not tied to one provider. After a switch to another model it still sends the reasoning, and a strict provider can refuse
  that with HTTP 400 or 422. Take the line out for such a model.

What still cannot be found again is listed in [TROUBLESHOOTING.md](TROUBLESHOOTING.md#a-follow-up-is-read-again).

## 7. Start at boot

`arcflash/systemd/arcflash-m5.service` is a user unit. Its first lines are the commands to install it. It starts the pair, watches it, and
restarts both ranks when one of them dies or the engine stops making progress. It does not retry when a check fails.

## 8. Two models on one port

When the two Sparks normally serve another model, `arcflash/swap.sh` lets both take turns on the same address. Clients only change the model name.

```bash
arcflash/swap.sh status              # what serves, what runs on both nodes, how the last swap ended
arcflash/swap.sh mistral --dry-run   # every check and every step, changes nothing
arcflash/swap.sh mistral             # the other model leaves, ArcFlash comes
arcflash/swap.sh other               # and back
```

The other model is described by the `AF_OTHER_` lines in `arcflash/local.sh`: the commands that start and stop it, its health address, its name in the API, its
containers, images and files. The example file has values for a DeepSeek recipe. Confirm each one on the machine, [CLUSTER_DAY.md](CLUSTER_DAY.md) has the
commands. `AF_PORT` has to be the port of the other model.

- **Swap only to an engine and a preset that have passed `./start-arcflash.sh` on these machines before.** The checks cannot see a combination of settings that
  the engine refuses after it has loaded the weights. The swap would then stop the running model, fail, and bring it back.
- **Before the running model is touched**, both nodes are checked: every weight file complete and on the internal NVMe disk, engine and images present, settings,
  memory plan, ssh, `sudo`. The check also covers what the way back needs. Weights are never copied, moved or deleted.
- **Requests in flight** get 60 seconds (`--drain SECONDS`). If some are left then, the swap stops there. `--force` cuts them off. Before the stop, no
  request may be in flight for 15 seconds (`AF_SWAP_QUIET`), because a benchmark pauses between its requests. It looks once
  a second. A request that is shorter than that is noticed when the health reply has `prompt_tokens_total` or `generation_tokens_total`, as the one of
  ArcFlash has. **A request that arrives between the last look and the stop is cut off**, and its client gets a connection error: neither server is told to
  take no more requests.
- **A benchmark on the other model** is noticed by `AF_OTHER_BUSY`, a command that ends with 0 while one runs. The swap then refuses, also with `--force`.
  Only `--ignore-busy` goes on. The command sees programs on rank 0. For a benchmark that runs on another machine it needs a sign of its own, such as a file.
- **From the stop on**, the swap runs without the terminal. Ctrl-C or a lost connection only end the display.
- **The new model counts as up** when health, `/v1/models` and one short request work. If not, it is stopped on both nodes and the old model is started again.
- **At boot** nothing changes: the model that started at boot before still does. Do not enable `arcflash-m5.service` next to it.
- **After a swap to ArcFlash** the watchdog stops both ranks when one dies, but nothing starts a model again. Run `arcflash/swap.sh other`, or start one by hand.
- **The saved sessions** in `~/.cache/tensorfold-spill` and `~/.cache/dsv41-tensorfold-spill` are deleted on both nodes, except their dotfiles. A line before
  the stop, also in a dry run, says how large they are. The first request of a long session then reads its whole prompt again.

A request with another model name gets a 404 that names the loaded model. `AF_MODEL_CHECK=0` turns this off, and the preset `upstream` never has it.

## 9. Session files

Off by default. With `AF_SESSION_DISK=1` the engine writes finished prefixes to `AF_SESSION_HOST_DIR` (default `~/.cache/arcflash-m5/sessions`) on both nodes and reads
them back after a restart instead of computing the prompt again.

- **The files hold the text of the conversations, not encrypted.** Only the user that runs the engine can read them (folders 0700, files 0600).
- They take up to `AF_SESSION_DISK_GIB` (64) per node and leave `AF_SESSION_DISK_FLOOR_GIB` (8) free. The oldest go first.
- `clear_prefixes` empties the memory, not these files. To delete them, stop the engine and empty the folder on both nodes.
- For a benchmark of cold prompts set `AF_SESSION_DISK=0`, or a prompt may come from the disk.
- After a failed write nothing is written for 30 seconds, and an idle engine goes on only with the next request.

## Remove

`./stop-arcflash.sh --all` removes the containers, the NFS helper and its volume. What stays: `~/.cache/arcflash-m5` on both nodes (engines
and session files), `arcflash/dist`, `arcflash/state`, `arcflash/archive`, and the images named `arcflash-m5-*`.
