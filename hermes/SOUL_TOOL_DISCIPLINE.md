# Hermes Prompt & Tool Discipline for Mistral 5 Flash

Mistral 5 Flash (`NemoChonk-Flash-422B-A24B`) is a strong agentic tool caller, which also means unguided sessions can occasionally over-invest in parallel tool fan-outs, redundant file reads, or spontaneous subagent delegation on simple questions. Combining server-side `thinking_budget` caps with concise prompt rules in `SOUL.md` keeps replies fast, accurate, and light on KV pool slots.

## 1. Add `## Tool discipline` to `SOUL.md`

Add this block to your default and coding profile `SOUL.md` files (and avoid open-ended prompts like `"Think as long as you need"` in favor of `"Keep reasoning and tool calls proportionate to the question."`):

```markdown
## Tool discipline
- Match effort to the question: default to the fewest tool calls needed (1 to 3 for simple questions) and stop as soon as you have enough to answer accurately.
- Do not fan out parallel searches or read extra files just to be thorough once the answer or a decisive blocker is clear.
- Never spawn subagents (`delegate_task`) or start formal audits unless the user explicitly asks for them.
- For quick questions, give the direct answer first and offer to go deeper only if needed.
```

## 2. Coding Profile Read-Only Inspection Note (`USER.md`)

If your coding profile has a blanket `"Always ask permission before terminal commands"` rule in `USER.md`, Mistral 5 Flash will often work around it by issuing 15 to 25 slow `search_files` / `read_file` tool calls instead of a single read-only check. Clarify the boundary:

```markdown
- Always ask permission before mutating terminal commands or system changes (read-only inspection commands like `ls`, `grep`, `curl`, and `git status` are allowed without asking).
```

## 3. Recommended Per-Profile `thinking_budget` Tiers

ArcFlash supports exact server-side `thinking_budget` enforcement on `/v1/chat/completions` (`extra_body.thinking_budget` in Hermes `config.yaml`). When the budget is reached, the engine cleanly closes `[/THINK]` and emits the final answer without wasting KV or wall time:

| Profile Role | Suggested `thinking_budget` | Suggested `context_length` | Notes |
|---|---:|---:|---|
| General assistant / chat | `4096` | `131072` | Fast interactive turns with room for multi-step tool planning |
| Domain / ops / finance agents | `6144` - `8192` | `131072` | Balanced depth without runaway reasoning loops |
| Deep coder / architect / research | `12288` - `16384` | `262144` | Deep multi-file debugging while sharing the 4.19M KV pool across 8 slots |
| Quick auxiliary helpers | Offload to Nano (`reasoning_effort: none` or `low`) | `262144` | Pair with a 3rd Spark running [NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark](https://github.com/therealDDA/NemoChonk-Nano-optimized-for-Hermes-1x-DGX-Spark) |

Start a fresh Hermes session after editing `SOUL.md` or `USER.md` for prompt updates to take effect.
