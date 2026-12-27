# Results

## Measured with ArcFlash

Nothing yet. A row is added only with a receipt from hardware: the engine id and preset, the settings of both ranks, the date, the runs in the
order in which they were made, and the lowest free memory on both nodes.

| Date | Engine id | Preset and changes | Test | Result | Compared with | Lowest free memory, rank 0 / rank 1 | Receipt |
|---|---|---|---|---|---|---|---|

## Goals

These are targets, not results.

| Test | Upstream, published in its README | Goal |
|---|---:|---:|
| Shared KV pool | 1,638,400 tokens | 4,194,304 tokens |
| Cold prefill, 131,105 tokens | 2,877.0 tok/s | 3,500 tok/s |
| Decode, one client, prose | 50.2 tok/s | 58 tok/s |
| Decode, four clients, prose, total | 111.7 tok/s | 140 tok/s |
| Decode, eight clients, prose, total | not published | 160 tok/s |

## Rules

1. Measure upstream first, on the same two machines and the same day. All later numbers are compared with that run, not with the published one.
2. Change one thing at a time, alternate the order (A, B, B, A) and repeat. `arcflash/bench/ab.py` does this, and its folder is the receipt.
3. A `SAME_BITS` switch has to give the same tokens at temperature 0. If it does not, it is wrong, however fast it is.
4. A speed switch goes from `max.conf` into the other presets only when its row is in this file.
