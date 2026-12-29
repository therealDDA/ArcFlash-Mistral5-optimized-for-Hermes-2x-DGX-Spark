# ArcFlash: Mistral 5 Flash on two DGX Sparks

`NemoChonk-Flash-422B-A24B` (FITQ2, 3.5 bits per weight) on a pair of DGX Sparks, with a shared pool of **4,194,304 tokens** of
conversation memory, eight sessions, a context window of 1,048,576 tokens, images, and an API that speaks OpenAI and Anthropic.

ArcFlash is an edition of [NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) by MiaAI-Lab, which did the hard part.
Their documentation is in [README.md](../README.md) and describes the engine, its kernels and its settings.

> **Status: measured on one pair of Sparks, on December 28 and 29, 2026.** The preset `max` reads long prompts about 18% faster than the
> same engine with upstream's settings. No gain could be shown for writing to one client. Some checks of the final build are still open, and
> there has been no long test under load. [RESULTS.md](../arcflash/guide/RESULTS.md) has every number, how it was measured, and what is not
> known.

## What was measured

Preset `max` against upstream's settings (preset `upstream`). Both ran on our build, on the same two machines, in the order upstream, `max`, `max`, upstream.

| Test | Upstream's settings | `max` | Change |
|---|---:|---:|---:|
| Read a prompt of 32,768 tokens | 3,174 tok/s | 3,737 tok/s | +17.7% |
| Read a prompt of 131,072 tokens | 3,048 tok/s | 3,612 tok/s | +18.4% |
| Write for one client | 46.4 tok/s | 46.8 tok/s | too small to tell from chance |
| Write for four clients at once, total | 102.4 tok/s | 107.3 tok/s | +5.1% |
| Four clients: the last one gets its first word after | 9.0 s | 1.6 s | |
| Eight clients, all tokens from the first request to the last token, upstream's settings raised from 4 to 8 sessions | 93.4 tok/s | 135.6 tok/s | +45.1% |
| Lowest free memory on the first / second Spark, speed tests with one and four clients | 7.39 / 5.33 GiB | 4.08 / 5.00 GiB | |

tok/s means tokens per second, and a token is a short word or a piece of one. The row with eight clients comes from a second run.

**The benchmark marks both runs as `OPEN`: it gives no final verdict.** The engine keeps optional copies of some weights in memory, and their number was not
the same in every start. [RESULTS.md](../arcflash/guide/RESULTS.md#preset-max-against-upstreams-settings) has the details.

The final build has run once without a comparison and was in the same range: 3,789 and 3,661 tok/s for the two prompts. The large pool starts and serves,
but no test has filled it yet.

The default preset `turbo` has the large pool without the speed switches. In a run with an earlier build and an earlier `turbo` it read and wrote about as
fast as upstream's settings. Its lowest free memory was below the 3 GiB that we want to keep free, on both machines, see
[RESULTS.md](../arcflash/guide/RESULTS.md#memory).

## What is different

| | NemoChonk-Engine on two Sparks | ArcFlash `turbo` |
|---|---|---|
| Shared KV pool | 1,638,400 tokens, a full copy on each rank | 4,194,304 tokens, each rank stores half (`AF_KV_SPLIT=2`) |
| Sessions | 4 | 8 |
| Memory for the pool | 13.09 GiB per rank | 16.76 GiB per rank |
| Fixes | | on by default, each with its own switch |
| New kernels and schedules | | off by default, those that stayed after the measurements are on in the preset `max` |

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
| `max` | 4,194,304 | the fastest one: all speed switches that stayed after the measurements. They can change the rounding of an answer |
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
| [RESULTS.md](../arcflash/guide/RESULTS.md) | what was measured, with the conditions and the open points |
| [CREDITS.md](../CREDITS.md), [NOTICE](../NOTICE) | who made what |

## License

Apache License 2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE). The model weights are not part of this repository and have their own
license, the Mistral 5 Ecosystem Open-Weight License.
