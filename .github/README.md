# ArcFlash: Mistral 5 Flash on two DGX Sparks

`NemoChonk-Flash-422B-A24B` (FITQ2, 3.5 bits per weight) on a pair of DGX Sparks, with a shared pool of **4,194,304 tokens** of
conversation memory, eight sessions, a context window of 1,048,576 tokens, images, and an API that speaks OpenAI and Anthropic.

ArcFlash is an edition of [NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) by MiaAI-Lab, which did the hard part.
Their documentation is in [README.md](../README.md) and describes the engine, its kernels and its settings.

> **Status: not measured yet.** The code compiles and its tests pass, but no ArcFlash configuration has a benchmark receipt.
> Every speed or memory number in this project is either upstream's own or marked as an estimate until it appears in
> [RESULTS.md](../arcflash/guide/RESULTS.md).

## What is different

| | NemoChonk-Engine on two Sparks | ArcFlash `turbo` |
|---|---|---|
| Shared KV pool | 1,638,400 tokens, a full copy on each rank | 4,194,304 tokens, each rank stores half (`AF_KV_SPLIT=2`) |
| Sessions | 4 | 8 |
| Memory for the pool | 13.09 GiB per rank | 16.76 GiB per rank (arithmetic) |
| Fixes | | on by default, each with its own switch |
| New kernels and schedules | | off by default until they win on hardware, all on in the preset `max` |

Every change has a switch in [`include/af_knobs.def`](../include/af_knobs.def), and its off value is upstream's behaviour.
`./start-arcflash.sh --neutral` turns all of them off at once.

## Start

You need two DGX Sparks (or GB10 machines of other brands) with both ConnectX-7 ports cabled to each other, Docker on both, and ssh from the
first to the second without a password. [INSTALL.md](../arcflash/guide/INSTALL.md) has the details, including the download of about
170 GiB of weights.

```bash
# on the first Spark (rank 0)
cp arcflash/local.sh.example arcflash/local.sh      # then fill in AF_WORKER and AF_MODEL_DIR
arcflash/build.sh                                   # engine and runtime image, or ship a build made elsewhere
./start-arcflash.sh --check                         # looks at both nodes, changes nothing
./start-arcflash.sh
```

The API answers on port 8888. `./start-arcflash.sh --dry-run` prints the exact commands of both ranks without running them.

```bash
arcflash/status.sh            # both ranks, memory, engine, HTTP
arcflash/switch.sh agents     # another preset
arcflash/fleet-doctor.py      # compares the two nodes
arcflash/swap.sh status       # another model takes turns with this one on the same port
./stop-arcflash.sh
```

## Presets

| Preset | Pool | For |
|---|---|---|
| `turbo` (default) | 4,194,304 | daily use |
| `agents` | 4,194,304 | many clients that share long prompts: more prefix checkpoints in memory |
| `quality` | 4,194,304 | refuses every other switch that could change a token |
| `sprint` | 1,638,400 | no exchange of KV rows between the ranks |
| `max` | 4,194,304 | **unmeasured**: all recommended speed switches at once |
| `upstream` | 1,638,400 | upstream's settings, for comparisons |

[PRESETS.md](../arcflash/guide/PRESETS.md) lists every value and how to change one.

## Documentation

| | |
|---|---|
| [INSTALL.md](../arcflash/guide/INSTALL.md) | cables, weights, building on a Spark or elsewhere, systemd, two models on one port |
| [PRESETS.md](../arcflash/guide/PRESETS.md) | settings, presets, single-switch runs |
| [FIRST_DAY.md](../arcflash/guide/FIRST_DAY.md) | the order in which to try a new build on hardware |
| [CLUSTER_DAY.md](../arcflash/guide/CLUSTER_DAY.md) | benchmark day on a pair that serves another model: commands, gates, the way back, reading A/B results |
| [TROUBLESHOOTING.md](../arcflash/guide/TROUBLESHOOTING.md) | exit codes, common failures, hang capture |
| [RESULTS.md](../arcflash/guide/RESULTS.md) | what has been measured |
| [CREDITS.md](../CREDITS.md), [NOTICE](../NOTICE) | who made what |

## License

Apache License 2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE). The model weights are not part of this repository and have their own
license, the Mistral 5 Ecosystem Open-Weight License.
