# Warm prefix replay on two Sparks

Source audit of NemoChonk Flash (NCF) at `caa03d0` and ArcFlash-DSV41-1214 at `36bad31`.
Patch line numbers refer to files under `zig/patches-upstream/` in the latter repository.
This is a control-flow check. No GPU timings or token comparisons were taken.

## 0264 is a transport optimization with no matching exchange here

In `0264-dsv41-kv-bulk-prefix.patch:456-488`, the window must have two ranks, 4 to 64 rows,
512 selections per row and 584 bytes per selected row. The ranks exchange selections and deduplicate.
A disagreement restores the dense payload (lines 41-54). The two lengths bound the bytes sent from
each packed buffer (lines 106-119). “Prefix” refers to those leading bytes.

NCF splits ownership in 256-token pages (`include/af_kv_split.h:2-9`). Its normal decode exchanges
queries, top-2048 ordinals and partial softmax states (`src/af/af_kvs_decode.cu:1-10`).
The history gather uses complete KV and index pages, sized from the number of bundles
(`src/af/af_kv_split.cu:175-201`, `include/nc_types.h:28-43`). The two row sizes are 528 and 132 bytes.

**Prune the direct port.** Reopen if a path sends fixed-capacity selected-row buffers with agreed
shorter valid lengths. Neither exchange above has that payload. A partial prompt hit can still pay
for a history gather.

## 0274 skips a terminal replay that NCF already avoids

In `0274-dsv41-opt-in-device-side-CED-terminal-ring-reuse-for.patch:64-80,187-218,248-269,312-318`,
an exact match can restore 127 positions of decoder and draft rings. The isolated text request
and unsampled replay checks are at lines 39-56 and 631-655. A successful restore replaces
`finishPrompt()` and `handTaps()`. The request still needs its final output decision.

NCF already saves GDP convolution and recurrent state, the last hidden row and MTP validity
(`src/engine.cu:266-315,13709-13724`). Admission accounts for the match and protects its pages
(`src/af/af_session.cu:136-152`). The scheduler checks token IDs, image spans and numeric mode,
selects the longest hit, references its pages, handles copy-on-write and restores both ranks
(`src/engine.cu:11652-11674,12982-12990,13058-13105,17006-17016`). The optional disk tier can
populate that same checkpoint (`src/af/af_session_disk.cu:33-36,479-495`).

**Covered for a successful full hit.** With `cached_tokens == prompt_tokens`, the remaining length
is zero (`src/engine.cu:14349-14351`). The scheduler skips `forward_trunk` and finishes a zero-row
chunk (lines 14668-14685, 14702-14704). The LM head uses the restored hidden row and samples afresh
(lines 13725-13742). A trace showing a nonempty prompt trunk or terminal draft replay for that same
request after a successful full restore would falsify this verdict. Eviction, a failed page copy,
or a match ending before a transient suffix does not qualify.

For edited turns, `AF_TURN_CKPT` publishes stable and instruction boundaries. `AF_TURN_EXACT`
retains additional cuts and prevents a packed pass from crossing a pending boundary
(`src/engine.cu:13140-13167,13667-13690,14032-14039`). It can change prefill arithmetic
(`include/af_knobs.def:241`) and stays off. No new switch or numeric-mode bit is needed.
