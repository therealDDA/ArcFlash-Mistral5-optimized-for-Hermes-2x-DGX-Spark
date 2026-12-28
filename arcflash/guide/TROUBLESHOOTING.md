# Troubleshooting

Start with `arcflash/status.sh`, then `arcflash/fleet-doctor.py`. Both only read.

## Exit codes of start-arcflash.sh

| Code | Meaning | What to do |
|---|---|---|
| 0 | done | |
| 1 | `--dry-run` or `--check` found a problem | read the lines marked `FAIL` |
| 2 | settings or checks failed, nothing was touched | same |
| 3 | another start or stop is running | wait for it |
| 4 | the GPU is used by a container of another recipe | stop that one first, or set `AF_ALLOW_FOREIGN=1` if you are sure |
| 5 | the old pair did not stop, too little memory is free, or the memory guard did not start | `./stop-arcflash.sh --now`, then look at free memory with `fleet-doctor.py` |
| 6 | the engine did not start | the reason and the last log lines are printed. Both logs are in `arcflash/state` |
| 7 | the HTTP server did not start | its last lines are printed, its log is in `arcflash/state`. Often a missing or too old Python package |
| 8 | the pair is up but the smoke test failed | try a request by hand before you trust it |
| 130 | Ctrl-C, a lost terminal or a stop by systemd | what this start had begun was stopped on both nodes, and nothing serves if the old pair was down already |

The systemd unit does not retry after 2, 3 and 4.

## Exit codes of swap.sh

| Code | Meaning | What to do |
|---|---|---|
| 0 | the wanted model serves | |
| 2 | refused, nothing was touched | read the lines marked `FAIL` |
| 10 | the new model failed, the old one serves again | the reason is in the last lines and in `arcflash/state/swap.txt` |
| 20 | the new model failed, the old one did not come back: **no model serves** | run the printed commands. `arcflash/swap.sh status` prints them again until a model serves |
| 130 | Ctrl-C or a lost terminal after the stop | the swap goes on, look at `arcflash/swap.sh status` |

`status` ends with 0 when a model serves and with 1 when none does. `INTERRUPTED` means that the swap itself was ended, for example by a power loss.

## Exit codes of the engine

One rank cannot serve without the other. Whatever ended one of them, both are started again: `./start-arcflash.sh` does that, and so does systemd.
`arcflash/status.sh` shows how each rank ended, the last lines of the watchdog say which one was first, and `arcflash/state/last-stop.txt` keeps the last stop.

| Code | Meaning | What to do |
|---|---|---|
| 0 | a stop that was asked for, everything was written | |
| 75 | this rank lost the other one and ended by itself (`AF_PEER_WATCH`) | the reason is in the log of the **other** rank. If both ended with 75, neither failed: look at the link with `./start-arcflash.sh --check` |
| 134, 139 | the engine crashed | read its last lines in the capture |
| 137 | it was killed | lack of memory (`arcflash/state/memguard.txt`, `dmesg`), `docker kill`, or a stop that took longer than `AF_STOP_WAIT` |
| 143 | the stop signal ended it before it was done, because rank 1 was gone or the stop took longer than `AF_STOP_SEC` | nothing is damaged. Prefixes that were not written to disk yet are computed again |

## Common failures

| Message | Cause |
|---|---|
| `this machine is not a DGX Spark` | the scripts were run elsewhere. They then contact nothing. `AF_ALLOW_REMOTE=1` allows it |
| one rail found, two expected | a cable, a port that is down, or an address missing on one side. `AF_RAILS=1` accepts one cable, at a lower speed |
| `RDMA is off, the engine fell back to NCCL` | the pair would run, but slowly, so the start fails. Look at link state and GIDs with `fleet-doctor.py` |
| `different ArcFlash knobs` | the ranks got different settings. That is a defect in the launcher, please report it with a capture |
| `rank 1 needs N GiB with a large image` | something else uses memory on that node, or the preset is too large. As a warning the start goes on, because one part of the plan is an estimate until the first good start has measured it (saved in `arcflash/state/memory-plan.json`). As an error it stops before anything is touched |
| `made no memory plan` | the planner failed, so nobody knows whether the preset fits, and the start ends before anything is touched. The line above it has the reason. `AF_MEM_CHECK=0` starts without a plan |
| `Docker does not answer` during a stop | the Docker daemon of that node is down or restarting. The engine may still run and hold its memory. Look at `systemctl status docker` there, then stop again |
| `arcflash/local.sh failed ... Going on without it` | an error in that file. Commands that look at or stop the recorded pair still work, a start does not |
| `foreign GPU container NAME` | a container that computes on the GPU or holds more than 8 GiB. Dashboards that only read the GPU are listed, but do not block a start |
| `The model ... is not loaded. This server has ...` (404) | the client asks for another model. Change the name in the client, or `arcflash/swap.sh` changes the model. `AF_MODEL_CHECK=0` answers any name |
| `AF_OTHER_BUSY says that NAME is needed now` | a benchmark or another job uses the model that would leave. Wait for it, or add `--ignore-busy` |
| `something started NAME during the swap` | a unit, a timer or a watchdog of the other model. Find it with `systemctl list-units` and stop it in `AF_OTHER_HOLD` |
| `cannot read .../tekken.json`, `leaves out ... of a chat`, `the official tokenizer of ... did not load` | the Python package mistral-common is missing or too old, see [INSTALL.md](INSTALL.md#3-python-for-the-http-server). The server would go on with a simple replacement: other prompts, no tools, no reasoning effort. So it ends with code 78, in neutral mode too and also under the original launchers. `NC_ALLOW_FALLBACK_TOKENIZER=1` allows the replacement, and the answers get worse |
| `the check of the tokenizer was not done after 90 s` | the disk or the machine is very busy. It says nothing about the package, so the start goes on. If the tokenizer does not load, the HTTP server ends and the start with it |
| `every request with a picture will fail` | OpenCV is missing. Install `mistral-common[opencv]`. Text works without it |
| `unknown setting AF_...` | a typing error, or a switch that this engine build does not have |
| memory guard lines `trigger=hard` or `sustained` | free memory went below the floor and the guard stopped the engine before the whole machine would freeze. Use a smaller pool, fewer prefix entries, or a larger `AF_RESERVE_GIB` |

## A follow-up is read again

`prompt_tokens_details.cached_tokens` in the `usage` of a reply says how much of the prompt was found again. In a conversation this should be the last prompt and the
last answer. When it is less, the engine reads a part again. **The answer is not wrong, it only starts later.** The first two points to check are in
[INSTALL.md](INSTALL.md#clients): the client has to send the reasoning back, and the reasoning effort has to stay the same.

These answers cannot be matched, because the copy that a client sends back gives other tokens:

| Answer | What is read again |
|---|---|
| a tool call with a number like `1.0`, with JSON without spaces, or with `\u` escapes: the arguments are parsed and written again | the answer |
| a tool call whose client sorts the arguments, as Hermes does, when the model did not | the answer |
| an empty reasoning block, white space before a tool call, white space at the end of an answer without reasoning | the answer |
| white space around the text, when the request was not streamed | the answer |
| an answer without reasoning (`reasoning_effort: "none"`, in Pi the thinking level `off`) | always the answer |
| only reasoning and no text, because the length limit cut it, or an answer that was aborted right after a question. Clients leave it out, and the two questions around it become one | the last question too, everything before it is found (`AF_TURN_CKPT`). In a loop of tool calls the last prompt is still found |

This list comes from reading the code and from the tokenizer. How often the model writes such answers has not been measured.

## It hangs

```bash
arcflash/hang-capture.sh
```

It collects stacks, logs, counters, GPU state and settings of both nodes at the same time in one folder under `arcflash/archive`. It
changes nothing. Do it before a restart, because a restart destroys the evidence. Look through the folder before you share it: it contains host names and addresses.
Prompts are not collected.

With the watchdog on (`AF_WATCHDOG=1`, default) this happens by itself: when a rank ends or the engine makes no progress for
`AF_STALL_SEC` seconds, it writes a capture and stops both ranks. Under systemd the pair then starts again.

## Wrong or strange text

1. `./start-arcflash.sh --neutral AF_MULTI_K4_ROWFIX=1` starts with every other ArcFlash switch off, and with upstream's pool of 1,638,400 tokens when
   the preset needs the split pool. If the problem stays, it is in the original engine or in the weights. Leave `AF_MULTI_K4_ROWFIX` on: without it the
   original engine's own defect (its issue 49) can put wrong text into replies that run together.
2. `./start-arcflash.sh --verify-weights` compares every weight file on both nodes.
3. If neutral is right, turn switches back on in halves.

A reply that ends with the error `numeric_fault` was stopped on purpose. The model state behind its next token was damaged (NaN), and the engine would
have gone on with meaningless tokens. Only that request ends, and nothing that was stored for its text is used again. The log of rank 0 has the slot, the
position and the row (`NaN guard:`). Send the request again. If the error comes back, or often, do the three steps above and report it with the log lines.
