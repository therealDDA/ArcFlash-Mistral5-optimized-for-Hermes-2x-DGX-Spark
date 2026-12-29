#!/usr/bin/env python3
"""Generate 2x-retina publication charts for ArcFlash-Mistral5-4M-2x-Spark.

Run with:
    uv run --with matplotlib --with numpy python3 tools/generate_charts.py

All numbers come directly from archived paired ABBA and quality verification logs:
- h2h-f (h2h-20261229-103054, engine 2bc2a5b75db3, 47/47 symmetric copies)
- h2h8  (h2h8-20261229-081019, engine 12e4613f1ef4, 8 slots both sides)
- checks-f (engine 840f3ea47c2f), fill-a (engine 2bc2a5b75db3), fin (840f3ea47c2f)
- strict-k / strict-p / strict-f, gdp, proj, wave3a, w2-abba, kwin-a
- lab/notes/DECODE_TAX.md and lab/notes/qp-wave2.log (modeled headroom estimates)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"
OUT.mkdir(parents=True, exist_ok=True)

# Palette matching ArcFlash-DSV41-1214-4M-2x-Spark publication style
BG_FIG   = "#ffffff"
BG_AX    = "#f8fafc"
GRID_C   = "#e2e8f0"
SPINE_C  = "#cbd5e1"
TXT_DARK = "#0f172a"
TXT_MID  = "#475569"
C_MIA    = "#94a3b8"   # neutral slate for Mia upstream
C_AF     = "#0f766e"   # deep emerald/teal for ArcFlash verified SAME_BITS
C_BLUE   = "#2563eb"   # crisp blue for ArcFlash multi-client / throughput
C_SKY    = "#38bdf8"   # light blue for intermediate stages
C_TEAL   = "#0d9488"   # ready-to-test built candidates
C_GREEN  = "#15803d"   # pass / target / win accent
C_AMBER  = "#d97706"   # noisy / caution / tradeoff
C_RED    = "#dc2626"   # floor violation warning

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AX,
    "axes.edgecolor": SPINE_C,
    "axes.linewidth": 0.9,
    "axes.labelcolor": TXT_DARK,
    "xtick.color": TXT_MID,
    "ytick.color": TXT_MID,
    "text.color": TXT_DARK,
    "savefig.facecolor": BG_FIG,
    "savefig.dpi": 200,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, color=GRID_C, alpha=0.95)


# ---------------------------------------------------------------------------
# 1. Hero 4-panel Scorecard (images/scorecard.png)
# ---------------------------------------------------------------------------
def make_scorecard():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.suptitle(
        "ArcFlash Mistral 5 Flash (4.19M FP8 KV + SAME_BITS Prefill) on 2x DGX Spark",
        fontsize=15.5, fontweight="bold", y=0.975, color=TXT_DARK,
    )
    fig.text(
        0.5, 0.938,
        "Engine 2bc2a5b75db3 (paired ABBA h2h-f, 47/47 symmetric copies) & 12e4613f1ef4 (h2h8) | Solid = Verified ABBA Win, Hatched = Mixed/Noisy or Opens",
        ha="center", fontsize=10, color=TXT_MID,
    )

    # Panel A: Cold Prefill (32K & 128K)
    ax = axes[0, 0]
    style_ax(ax, "y")
    labels = ["32K Cold Prefill", "128K Cold Prefill"]
    mia_v = [3175.0, 3049.3]
    af_v  = [3790.8, 3665.0]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w/2, mia_v, w, color=C_MIA, label="Mia upstream (1.64M KV, 4 slots)")
    b2 = ax.bar(x + w/2, af_v,  w, color=C_AF,  label="ArcFlash max (4.19M KV, 8 slots, SAME_BITS)")
    ax.set_title("A. Cold Prefill Throughput (+19.4% / +20.2% WIN)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Throughput (tok/s, higher is better)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(2400, 4250)
    for rect, v in zip(b1, mia_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 35, f"{v:,.0f}", ha="center", va="bottom", fontsize=9.5, color=TXT_MID, fontweight="bold")
    for rect, v, pct in zip(b2, af_v, ["+19.4%", "+20.2%"]):
        ax.text(rect.get_x() + rect.get_width()/2, v + 35, f"{v:,.0f}\n({pct})", ha="center", va="bottom", fontsize=9.5, color=C_AF, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92, edgecolor=SPINE_C)

    # Panel B: End-to-End Group Delivery (whole_tok_s)
    ax = axes[0, 1]
    style_ax(ax, "y")
    labels_b = ["C1\n(h2h-f)", "C4\n(h2h-f)", "C8\n(h2h8)", "C8+sys\n(h2h8)"]
    mia_b = [41.6, 77.1, 93.4, 56.2]
    af_b  = [46.1, 97.3, 135.6, 105.9]
    x = np.arange(len(labels_b))
    b1 = ax.bar(x - w/2, mia_b, w, color=C_MIA, label="Mia upstream")
    b2 = ax.bar(x + w/2, af_b,  w, color=C_BLUE, label="ArcFlash max")
    # Hatch C1 since it is NOISY
    b2[0].set_hatch("///")
    b2[0].set_edgecolor("#ffffff")
    ax.set_title("B. Multi-Client Group Delivery (whole_tok_s)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("End-to-End Group Rate (tok/s)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 168)
    for rect, v in zip(b1, mia_b):
        ax.text(rect.get_x() + rect.get_width()/2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, color=TXT_MID, fontweight="bold")
    deltas_b = ["+10.6%\nnoisy", "+26.2%", "+45.1%", "+88.4%"]
    colors_b = [C_AMBER, C_BLUE, C_BLUE, C_BLUE]
    for rect, v, d, col in zip(b2, af_b, deltas_b, colors_b):
        ax.text(rect.get_x() + rect.get_width()/2, v + 2.5, f"{v:.1f}\n({d})", ha="center", va="bottom", fontsize=8.5, color=col, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(color=C_MIA, label="Mia upstream"),
        mpatches.Patch(color=C_BLUE, label="ArcFlash max (hatched = noisy)"),
    ], loc="upper left", fontsize=8.3, framealpha=0.92, edgecolor=SPINE_C)

    # Panel C: Last-Client TTFT (lower is better)
    ax = axes[1, 0]
    style_ax(ax, "y")
    labels_c = ["C4 (4 clients)", "C8 (8 clients)", "C8+system"]
    mia_c = [9.03, 24.20, 27.37]
    af_c  = [1.55,  2.81,  6.12]
    x = np.arange(len(labels_c))
    b1 = ax.bar(x - w/2, mia_c, w, color=C_MIA, label="Mia upstream")
    b2 = ax.bar(x + w/2, af_c,  w, color=C_TEAL, label="ArcFlash max (burst hold + 4K pack)")
    ax.set_title("C. Last-Client Time to First Token (lower is better)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("Last-Client TTFT (seconds)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 32.5)
    for rect, v in zip(b1, mia_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.5, f"{v:.2f} s", ha="center", va="bottom", fontsize=9, color=TXT_MID, fontweight="bold")
    for rect, v, mult in zip(b2, af_c, ["5.8x", "8.6x", "4.5x"]):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.5, f"{v:.2f} s\n({mult})", ha="center", va="bottom", fontsize=9, color=C_AF, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(color=C_MIA, label="Mia upstream"),
        mpatches.Patch(color=C_AF, label="ArcFlash max"),
    ], loc="upper left", fontsize=8.3, framealpha=0.92, edgecolor=SPINE_C)

    # Panel D: Verification & Quality Gates
    ax = axes[1, 1]
    ax.set_facecolor(BG_FIG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("D. Verification, Exactness & Memory Gates", fontsize=11.5, fontweight="bold", pad=10)
    gates = [
        ("[PASS] h2h-f Clean ABBA:", "3,791 32K / 3,665 128K (47/47 @ 1.17 GiB, 0.3% spread)"),
        ("[PASS] SAME_BITS Prefill:", "15/15 PROVEN bit-exact (WY3, OPTC-T8, Wave 3, A8-SUM16)"),
        ("[PASS] Score & Agree:",     "score/65536 -0.00031, 16K@3 -0.00105, agree/8 96.83%"),
        ("[PASS] Sampled Tokens:",    "0 / 11,264 forbidden tokens (C1, C4, C8 within 3 sigma)"),
        ("[PASS] Needle & Xtalk:",    "8/8 needles (32K/128K), 236/236 crosstalk, paused clean"),
        ("[PASS] 600K Pool Test:",    "fill-a 600K 4/4 codes, 2.41M KV used, 3.59/4.64 GiB free"),
        ("[PASS] Free RAM (max):",    "4.30 / 4.97 GiB (h2h-f), 3.01 GiB min in checks-f (>=3 GiB)"),
        ("[NOTE] Open / Deferred:",   "turbo dipped to 2.0 GiB; AF_QP_SMQA & EVEN2 staged in v2"),
    ]
    y0 = 0.90
    for tag, desc in gates:
        is_note = tag.startswith("[NOTE]")
        ax.text(0.01, y0, tag, fontsize=9.1, fontweight="bold", fontfamily="DejaVu Sans Mono",
                color=C_AMBER if is_note else C_GREEN, va="top", transform=ax.transAxes)
        ax.text(0.41, y0, desc, fontsize=8.9, color=TXT_DARK, va="top", transform=ax.transAxes)
        y0 -= 0.115

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "scorecard.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Cold Prefill + Overnight 128K Climb (images/cold_prefill.png)
# ---------------------------------------------------------------------------
def make_cold_prefill():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.suptitle(
        "Cold Prefill Throughput & Overnight 128K Climb on 2x DGX Spark (TP=2)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "16,384-row chunks | 4.19M shared FP8 KV pool vs Mia 1.64M | 100% PROVEN SAME_BITS prefill kernels in final h2h-f",
        ha="center", fontsize=9.8, color=TXT_MID,
    )

    # Left: Paired 32K / 128K
    style_ax(ax1, "y")
    x = np.arange(2)
    w = 0.34
    mia = [3175.0, 3049.3]
    af  = [3790.8, 3665.0]
    b1 = ax1.bar(x - w/2, mia, w, color=C_MIA, label="Mia upstream (h2h-f)")
    b2 = ax1.bar(x + w/2, af,  w, color=C_AF,  label="ArcFlash max (h2h-f)")
    ax1.set_title("Paired h2h-f (47/47 Symmetric Copies)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Cold Prefill (tok/s, higher is better)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["32,768 tok", "131,072 tok"], fontsize=10, fontweight="bold")
    ax1.set_ylim(2500, 4200)
    for r, v in zip(b1, mia):
        ax1.text(r.get_x() + r.get_width()/2, v + 30, f"{v:,.0f}", ha="center", va="bottom", fontsize=9.5, color=TXT_MID, fontweight="bold")
    for r, v, p in zip(b2, af, ["+19.4%", "+20.2%"]):
        ax1.text(r.get_x() + r.get_width()/2, v + 30, f"{v:,.0f}\n{p}", ha="center", va="bottom", fontsize=9.5, color=C_AF, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.92, edgecolor=SPINE_C)

    # Right: Overnight 128K Progression
    style_ax(ax2, "both")
    stages = ["Mia\nupstream", "Wave 1\nA8/KHoist", "Wave 2\nLDSM/BF16", "Wave 3*\nSMQA/Pipe", "WY3*\nring4", "OPTC*\ntile 8", "Final\nh2h-f"]
    vals   = [3049.3, 3389.0, 3496.0, 3516.0, 3573.0, 3623.2, 3665.0]
    xs = np.arange(len(stages))
    ax2.axhline(3500, color=C_GREEN, linestyle="--", linewidth=1.3, label="3,500 tok/s target")
    ax2.plot(xs, vals, color=C_BLUE, linewidth=2.5, marker="o", markersize=7.5, markerfacecolor="#ffffff", markeredgewidth=2.2, zorder=4)
    ax2.fill_between(xs, 2950, vals, color=C_BLUE, alpha=0.08, zorder=2)
    ax2.scatter([0], [vals[0]], color=C_MIA, s=70, zorder=5)
    ax2.scatter([6], [vals[6]], color=C_AF, s=90, zorder=5)
    ax2.set_title("128K Cold Prefill Progression (+616 tok/s Overnight)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_ylabel("128K Cold Prefill (tok/s)", fontsize=9.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(stages, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(2950, 3820)
    offsets = [(-4, 16), (0, -24), (0, 14), (0, 14), (0, 14), (0, 14), (0, 14)]
    for i, (xv, yv, (dx, dy)) in enumerate(zip(xs, vals, offsets)):
        lbl = f"{yv:,.0f}" + ("*" if i in (3, 4, 5) else "")
        col = C_AF if i == 6 else (TXT_MID if i == 0 else TXT_DARK)
        ax2.annotate(lbl, (xv, yv), xytext=(dx, dy), textcoords="offset points",
                     ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
    ax2.text(6.15, 3478, "3,500 target", ha="right", va="top", fontsize=8.5, fontweight="bold", color=C_GREEN)

    fig.text(
        0.5, 0.015,
        "*Intermediate kernel isolations (wave3a, gdp, proj) ran with optional shadows OFF; final h2h-f (3,665 tok/s) runs with 47/47 shadows ON & 100% PROVEN SAME_BITS prefill kernels.",
        ha="center", fontsize=8.3, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "cold_prefill.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Group Delivery & Last-Client TTFT (images/group_delivery_ttft.png)
# ---------------------------------------------------------------------------
def make_group_delivery():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle(
        "Multi-Client Serving: Group Delivery Throughput & Tail Wait (Mia vs ArcFlash max)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Burst hold + short-prompt packing lifts C4 all-4 overlap from 35.2% to 84.1% and eliminates Mia's 24-27s C8 startup stalls",
        ha="center", fontsize=9.8, color=TXT_MID,
    )

    # Left: whole_tok_s
    style_ax(ax1, "y")
    cats = ["C1\n(h2h-f)", "C4\n(h2h-f)", "C8\n(h2h8)", "C8+system\n(h2h8)"]
    mia = [41.6, 77.1, 93.4, 56.2]
    af  = [46.1, 97.3, 135.6, 105.9]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax1.bar(x - w/2, mia, w, color=C_MIA, label="Mia upstream")
    b2 = ax1.bar(x + w/2, af,  w, color=C_BLUE, label="ArcFlash max (4.19M KV)")
    b2[0].set_hatch("///")
    b2[0].set_edgecolor("#ffffff")
    ax1.set_title("End-to-End Group Delivery (whole_tok_s)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Tokens / sec (request start to last token)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 165)
    for r, v in zip(b1, mia):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TXT_MID, fontweight="bold")
    for r, v, d, c in zip(b2, af, ["+10.6%\nnoisy", "+26.2%\nWIN", "+45.1%\nWIN", "+88.4%\nWIN"], [C_AMBER, C_AF, C_AF, C_AF]):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}\n{d}", ha="center", va="bottom", fontsize=8.5, color=c, fontweight="bold")
    ax1.legend(handles=[
        mpatches.Patch(color=C_MIA, label="Mia upstream"),
        mpatches.Patch(color=C_BLUE, label="ArcFlash max (hatched = noisy)"),
    ], loc="upper left", fontsize=8.5, framealpha=0.92, edgecolor=SPINE_C)

    # Right: Last-client TTFT (horizontal)
    style_ax(ax2, "x")
    cats2 = ["C8+system\n(h2h8)", "C8 plain\n(h2h8)", "C4 plain\n(h2h-f)"]
    mia2 = [27.37, 24.20, 9.03]
    af2  = [ 6.12,  2.81, 1.55]
    y = np.arange(len(cats2))
    h = 0.34
    r1 = ax2.barh(y + h/2, mia2, h, color=C_MIA, label="Mia upstream")
    r2 = ax2.barh(y - h/2, af2,  h, color=C_TEAL, label="ArcFlash max")
    ax2.set_title("Last-Client Wait Time (TTFT, lower is better)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Seconds until last client sees first token", fontsize=9.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats2, fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 33.5)
    for r, v in zip(r1, mia2):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s", va="center", ha="left", fontsize=9.2, color=TXT_MID, fontweight="bold")
    for r, v, m in zip(r2, af2, ["4.5x faster", "8.6x faster", "5.8x faster"]):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s ({m})", va="center", ha="left", fontsize=9.2, color=C_AF, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.92, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "Honest tradeoff: simultaneous C8 streaming lowers median per-writer rate (18.8 vs 21.3 tok/s) because all 8 clients overlap instead of finishing serially (Mia had 0 valid C8 overlaps). C4 packing raises typical TTFT 1.43 -> 1.67 s.",
        ha="center", fontsize=8.3, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "group_delivery_ttft.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. KV Pool Capacity & Free RAM Headroom (images/kv_memory_headroom.png)
# ---------------------------------------------------------------------------
def make_kv_memory():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.suptitle(
        "Shared FP8 KV Pool Capacity (4.19M) & Unified RAM Headroom on 2x DGX Spark",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "2-rank split KV (AF_KV_SPLIT=2) + scratch arena + streamed vision hold 2.56x larger KV pool above the 3.0 GiB floor",
        ha="center", fontsize=9.8, color=TXT_MID,
    )

    # Left: KV Pool tokens
    style_ax(ax1, "y")
    modes = ["Mia upstream\n(replicated, 4 slots)", "ArcFlash max\n(split KV, 8 slots)"]
    pools = [1.6384, 4.194304]
    bars = ax1.bar(modes, pools, width=0.48, color=[C_MIA, C_AF])
    ax1.set_title("Shared FP8 KV + DSA Indexer Pool", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Million Tokens in Shared Pool", fontsize=9.5)
    ax1.set_ylim(0, 5.05)
    ax1.text(0, pools[0] + 0.12, "1.64M tok\n(13.09 GiB/rank)", ha="center", va="bottom", fontsize=9.5, color=TXT_MID, fontweight="bold")
    ax1.text(1, pools[1] + 0.12, "4.19M tok (2.56x)\n(16.76 GiB/rank)", ha="center", va="bottom", fontsize=9.5, color=C_AF, fontweight="bold")

    # Right: Lowest observed free RAM across runs (Rank 0 vs Rank 1)
    style_ax(ax2, "y")
    runs = ["Mia\nh2h-f", "max\nh2h-f", "max\nh2h8", "max\nfin", "max\nfill-a 600K", "max\nchecks-f*", "turbo\n(pre-fix)"]
    r0   = [7.71, 4.30, 4.23, 3.69, 3.59, 3.01, 2.00]
    r1   = [5.53, 4.97, 4.92, 4.33, 4.64, 5.00, 2.10]
    x = np.arange(len(runs))
    w = 0.35
    b0 = ax2.bar(x - w/2, r0, w, color=C_BLUE, label="Rank 0 (primary, API head)")
    b1 = ax2.bar(x + w/2, r1, w, color=C_TEAL, label="Rank 1 (worker)")
    # Highlight turbo pre-fix warning
    b0[-1].set_color(C_RED); b0[-1].set_hatch("///"); b0[-1].set_edgecolor("#ffffff")
    b1[-1].set_color(C_AMBER); b1[-1].set_hatch("///"); b1[-1].set_edgecolor("#ffffff")
    b0[0].set_color(C_MIA); b1[0].set_color("#cbd5e1")
    ax2.axhline(3.0, color=C_RED, linestyle="--", linewidth=1.3, label="3.0 GiB serving floor")
    ax2.set_title("Lowest Observed Free RAM by Run (GiB)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_ylabel("Minimum MemAvailable (GiB)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 8.8)
    for r, v in zip(b0, r0):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, color=TXT_DARK, fontweight="bold")
    for r, v in zip(b1, r1):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, color=TXT_MID, fontweight="bold")
    ax2.legend(handles=[
        mpatches.Patch(color=C_BLUE, label="ArcFlash Rank 0 (primary)"),
        mpatches.Patch(color=C_TEAL, label="ArcFlash Rank 1 (worker)"),
        mpatches.Patch(color=C_MIA,  label="Mia baseline (R0 / R1)"),
        plt.Line2D([0], [0], color=C_RED, linestyle="--", linewidth=1.3, label="3.0 GiB serving floor"),
    ], loc="upper right", fontsize=8.1, framealpha=0.92, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "*checks-f Rank 0 dipped to 3.01 GiB during 24-client crosstalk (above 3.0 GiB floor); turbo (pre-fix) dipped to 2.00 GiB and needs max memory knobs (AF_VISION_RESIDENCY=stream + arena).",
        ha="center", fontsize=8.2, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "kv_memory_headroom.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Quality, Likelihood & Bit-Exactness Summary (images/quality_verification.png)
# ---------------------------------------------------------------------------
def make_quality():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Quality Verification: NLL Drift & Prefill-Decode Agreement (checks-f, 840f3ea47c2f)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.92,
        "Negative Delta-NLL means lower loss than control | 0/11,264 forbidden sampled tokens | 236/236 crosstalk | 15/15 SAME_BITS prefill arms PROVEN",
        ha="center", fontsize=9.6, color=TXT_MID,
    )

    # Left: Delta NLL (nats/tok)
    style_ax(ax1, "x")
    tests = ["paused/32768\n(interleaved)", "paused/131072\n(interleaved)", "score/65536\n(long text)", "score/16384@3\n(multi-turn)"]
    deltas = [0.000973, -0.000150, -0.000312, -0.001045]
    colors = [C_AMBER if d > 0 else C_AF for d in deltas]
    y = np.arange(len(tests))
    bars = ax1.barh(y, [d * 1000 for d in deltas], height=0.52, color=colors)
    ax1.axvline(0, color=TXT_DARK, linewidth=1.0)
    ax1.set_title("Delta NLL vs Control (millinats/token, lower is better)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_xlabel("Delta NLL (millinats / token)", fontsize=9.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(tests, fontsize=9.3, fontweight="bold")
    ax1.set_xlim(-1.55, 1.55)
    for r, d in zip(bars, deltas):
        val = d * 1000
        ha = "left" if val >= 0 else "right"
        pad = 0.05 if val >= 0 else -0.05
        ax1.text(val + pad, r.get_y() + r.get_height()/2, f"{d:+.6f}", va="center", ha=ha, fontsize=9.0, fontweight="bold", color=TXT_DARK)

    # Right: Prefill-Decode top-1 agreement (%)
    style_ax(ax2, "y")
    modes = ["agree/1\n(1 client)", "agree/8\n(8 clients)"]
    ctrl_a = [97.27, 96.78]
    max_a  = [97.66, 96.83]
    x = np.arange(len(modes))
    w = 0.34
    b1 = ax2.bar(x - w/2, ctrl_a, w, color=C_MIA, label="Control")
    b2 = ax2.bar(x + w/2, max_a,  w, color=C_AF,  label="ArcFlash max")
    ax2.set_title("Decode-vs-Prefill Top-1 Agreement (%)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.set_ylabel("Top-1 Token Match (%)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=10, fontweight="bold")
    ax2.set_ylim(95.0, 99.0)
    for r, v in zip(b1, ctrl_a):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.3, color=TXT_MID, fontweight="bold")
    for r, v in zip(b2, max_a):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.3, color=C_AF, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.92, edgecolor=SPINE_C)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(OUT / "quality_verification.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Measured Gains vs Staged & Frontier Headroom (images/decode_headroom.png)
# ---------------------------------------------------------------------------
def make_headroom():
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    style_ax(ax, "x")
    fig.suptitle(
        "ArcFlash Mistral 5 Flash: Measured vs Staged (feat/v2-stage) & Frontier Roofline",
        fontsize=14, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.915,
        "Normalized to each workload's roofline ceiling | Solid = Measured ABBA, Hatched = Modeled Estimates (DECODE_TAX.md & qp-wave2.log)",
        ha="center", fontsize=9.6, color=TXT_MID,
    )

    rows = [
        ("C8+System\nwhole_tok_s", 56.2,   105.9,  114.0,  140.0, 160.0, "Mia 56.2",    "105.9 (+88.4% WIN)", "~114 R17 | ~140 drafter"),
        ("C8 Plain\nwhole_tok_s",  93.4,   135.6,  143.0,  175.0, 190.0, "Mia 93.4",    "135.6 (+45.1% WIN)", "~143 R17 | ~175 drafter"),
        ("C4 Plain\nwhole_tok_s",  77.1,    97.3,  101.0,  135.0, 150.0, "Mia 77.1",    "97.3 (+26.2% WIN)",  "~101 EVEN2 | ~135 drafter"),
        ("C1 Decode\ntok/s",       43.5,    48.3,   51.5,   60.0,  65.0, "Mia 43.5",    "48.3 (+11% noisy)",  "~52 kernel | ~60 drafter"),
        ("128K Prefill\ntok/s",  3049.3,  3665.0, 3760.0, 3950.0, 4200.0,"Mia 3,049",   "3,665 (+20.2% WIN)", "~3.76k QP+26K | ~3.95k max"),
    ]
    y = np.arange(len(rows))
    h = 0.34
    for i, (name, mia, now, ready, front, cap, l_mia, l_now, l_est) in enumerate(rows):
        p_mia   = mia / cap * 100
        p_now   = now / cap * 100
        p_ready = (ready - now) / cap * 100
        p_front = (front - ready) / cap * 100
        ax.barh(i + h/2, p_mia, height=h, color=C_MIA)
        ax.barh(i - h/2, p_now, height=h, color=C_BLUE)
        ax.barh(i - h/2, p_ready, left=p_now, height=h, color=C_TEAL, hatch="///", edgecolor="#ffffff")
        ax.barh(i - h/2, p_front, left=p_now + p_ready, height=h, color="#bbf7d0", hatch="...", edgecolor=C_GREEN, linewidth=1.0)
        ax.text(p_mia + 1.2, i + h/2, l_mia, va="center", ha="left", fontsize=8.8, color=TXT_MID, fontweight="bold")
        ax.text(101.5, i + h/2 - 0.02, l_now, va="center", ha="left", fontsize=9.0, color=TXT_DARK, fontweight="bold")
        ax.text(101.5, i - h/2 - 0.02, l_est, va="center", ha="left", fontsize=8.5, color=C_AF, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 142)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100% of row ceiling"])

    handles = [
        mpatches.Patch(facecolor=C_MIA,  label="Mia upstream (measured)"),
        mpatches.Patch(facecolor=C_BLUE, label="ArcFlash max (measured)"),
        mpatches.Patch(facecolor=C_TEAL, hatch="///", edgecolor="#ffffff", label="Built / staged next (est.)"),
        mpatches.Patch(facecolor="#bbf7d0", hatch="...", edgecolor=C_GREEN, label="Frontier ceiling: drafter / low-bit / OWNER_FFN (est.)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=8.8, framealpha=0.95, edgecolor=SPINE_C)
    plt.tight_layout(rect=[0, 0.05, 1, 0.89])
    fig.savefig(OUT / "decode_headroom.png")
    plt.close(fig)


if __name__ == "__main__":
    make_scorecard()
    make_cold_prefill()
    make_group_delivery()
    make_kv_memory()
    make_quality()
    make_headroom()
    print("Generated 6 charts in", OUT)
