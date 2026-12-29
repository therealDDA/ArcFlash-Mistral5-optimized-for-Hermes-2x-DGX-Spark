# ArcFlash: Mistral 5 Flash on two DGX Sparks

`NemoChonk-Flash-422B-A24B` (FITQ2, 3.5 bits per weight) on a pair of DGX Sparks, with a shared pool of **4,194,304 tokens** of
conversation memory, eight sessions, a context window of 1,048,576 tokens, images, and an API that speaks OpenAI and Anthropic.

ArcFlash is an edition of [NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) by MiaAI-Lab, which did the hard part.
Their documentation is in [README.md](../README.md) and describes the engine, its kernels and its settings.

> **Status: measured on one pair of Sparks, on December 28 and 29, 2026.** The preset `max` reads long prompts 19 to 20% faster than the
> same engine with upstream's settings. No gain is shown for the writing rate, neither with one client nor with four. The quality checks of the
> final build passed. There has been no long test under load. [RESULTS.md](../arcflash/guide/RESULTS.md) has every number, how it was measured,
> and what is not known.

## What was measured

Preset `max` against upstream's settings (preset `upstream`). Both ran on our final build, on the same two machines, in the order upstream, `max`, `max`,
upstream.

| Test | Upstream's settings | `max` | Change |
|---|---:|---:|---:|
| Read a prompt of 32,768 tokens | 3,175 tok/s | 3,791 tok/s | +19.4% |
| Read a prompt of 131,072 tokens | 3,049 tok/s | 3,665 tok/s | +20.2% |
| Write for one client | 43.5 tok/s | 48.3 tok/s | not shown, too close to chance |
| Write for four clients at once, total | 103.5 tok/s | 108.2 tok/s | not shown, too close to chance |
| Four clients: the last one gets its first word after | 9.0 s | 1.6 s | |
| Four clients, all tokens from the first request to the last token | 77.1 tok/s | 97.3 tok/s | +26.2% |
| Eight clients, the same, upstream's settings raised from 4 to 8 sessions | 93.4 tok/s | 135.6 tok/s | +45.1% |
| Lowest free memory on the first / second Spark, speed tests with one and four clients | 7.71 / 5.53 GiB | 4.30 / 4.97 GiB | |

tok/s means tokens per second, and a token is a short word or a piece of one.

"Not shown" means: runs with the same settings differ so much that this difference can be chance. For one client only a change above 17.2% would count, for
four clients above 12.8%.

The row with eight clients comes from another run, with an older build. The benchmark gives that run no final verdict (`OPEN`), because upstream's side lacked
a few optional copies of weights in one visit. [RESULTS.md](../arcflash/guide/RESULTS.md#preset-max-against-upstreams-settings) has the details.

**Memory is tight.** In the quality checks `max` had only 3.01 GiB of free memory left on the first Spark at the lowest moment. We want to keep 3 GiB free.
In the other three runs of the final build more stayed free.

**The large pool works, but it was never full.** In the largest test eight clients sent a prompt of 300,000 tokens each. Then 2,408,448 tokens were in use at
once. That is 57% of the pool, and more than upstream's whole pool of 1,638,400 tokens. All replies came, but these prompts have no known answer, so nobody can
say whether the replies were right. Just before, `max` had read one prompt of 600,125 tokens and found all four codes hidden in it. This test ran once and had
nothing to compare with, so it shows no gain in speed. [RESULTS.md](../arcflash/guide/RESULTS.md#more-than-half-of-the-pool-in-use) has the details.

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
