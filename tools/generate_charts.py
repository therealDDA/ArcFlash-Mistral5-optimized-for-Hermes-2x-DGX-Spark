#!/usr/bin/env python3
"""Generate 2x-retina publication charts for ArcFlash-Mistral5-4M-2x-Spark v0.9.0-beta.

Run with:
    uv run --with matplotlib --with numpy python3 tools/generate_charts.py

All paired numbers come directly from archived hardware runs on 2x NVIDIA DGX Spark (GB10, TP=2):
- h2h-v2     (h2h-20261229-231549): ArcFlash v0.9.0-beta max (dafb8c31d291) vs Mia 0febf4b (0a1db92b7709)
- h2h8-v2    (h2h8-20261229-211650): ArcFlash v0.9.0-beta max (5dc57182b22c) vs Mia upstream (8 slots)
- checks-v2  (checks-20261229-222628): ArcFlash v0.9.0-beta max (dafb8c31d291) vs sprint (PASSED)
- pf4k-owner (pf4k-owner-20261229-195629): Opt-in AF_KV_ATTIC=1 + AF_OWNER_FFN=1 + AF_CHUNK=26624 (4a390f7844a8)
- v2-wave2   (v2-wave2-20261229-201742): Opt-in AF_KV_ATTIC=1 FQ3P5 decode (4a390f7844a8)
- Published self-reported 2x Spark community numbers explicitly hatched and cited with source/date/quant.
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

# Clean editorial light theme
BG_FIG   = "#ffffff"
BG_AX    = "#f8fafc"
GRID_C   = "#e2e8f0"
SPINE_C  = "#cbd5e1"
TXT_DARK = "#0f172a"
TXT_MID  = "#475569"
C_MIA    = "#94a3b8"   # neutral slate for Mia upstream
C_AF     = "#0f766e"   # deep emerald/teal for ArcFlash portable max
C_ATTIC  = "#ea580c"   # vibrant amber-orange for ArcFlash + spark-attic opt-in
C_BLUE   = "#2563eb"   # crisp blue for multi-client / throughput
C_TEAL   = "#0d9488"   # secondary teal
C_GREEN  = "#15803d"   # pass / win accent
C_AMBER  = "#d97706"   # noisy / caution / tradeoff
C_RED    = "#dc2626"   # floor line
C_COMP   = "#cbd5e1"   # hatched self-reported community bars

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
# 1. Hero 4-panel Scorecard (images/scorecard.png) - Standalone ArcFlash v0.9.0-beta
# ---------------------------------------------------------------------------
def make_scorecard():
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.suptitle(
        "ArcFlash Mistral 5 Flash v0.9.0-beta: 2x DGX Spark (GB10 TP=2) Scorecard",
        fontsize=15.5, fontweight="bold", y=0.975, color=TXT_DARK,
    )
    fig.text(
        0.5, 0.938,
        "Engine dafb8c31d291 (portable max, AF_KV_ATTIC=0) & 4a390f7844a8 (opt-in AF_KV_ATTIC=1) | 4.19M FP8 KV | 8 Slots | 1M Context | Native Vision",
        ha="center", fontsize=9.8, color=TXT_MID,
    )

    # Panel A: Cold Prefill (32K & 128K)
    ax = axes[0, 0]
    style_ax(ax, "y")
    labels = ["32K Cold Prefill", "128K Cold Prefill"]
    port_v  = [3985.6, 3842.6]
    attic_v = [4096.6, 4002.5]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w/2, port_v,  w, color=C_AF,    label="Portable max (16K chunk, AF_KV_ATTIC=0)")
    b2 = ax.bar(x + w/2, attic_v, w, color=C_ATTIC, label="Opt-in spark-attic (26K chunk + OWNER_FFN)")
    ax.axhline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_title("A. Cold Prefill Throughput (Double-4K with Attic)", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("Throughput (tok/s, higher is better)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(3200, 4420)
    for rect, v in zip(b1, port_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 28, f"{v:,.0f}\ntok/s", ha="center", va="bottom", fontsize=9.2, color=C_AF, fontweight="bold")
    for rect, v in zip(b2, attic_v):
        ax.text(rect.get_x() + rect.get_width()/2, v + 28, f"{v:,.1f}\ntok/s", ha="center", va="bottom", fontsize=9.2, color=C_ATTIC, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.92, edgecolor=SPINE_C)

    # Panel B: Multi-Client Decode & Group Delivery
    ax = axes[0, 1]
    style_ax(ax, "y")
    labels_b = ["C1\nDecode", "C4\nWhole", "C4\nActive", "C8\nWhole", "C8\nActive"]
    port_b  = [46.6, 97.9, 108.3, 136.3, 159.5]
    attic_b = [52.2, 98.7, 110.8, 138.5, 170.6]
    x = np.arange(len(labels_b))
    b1 = ax.bar(x - w/2, port_b,  w, color=C_BLUE,  label="Portable max (AF_KV_ATTIC=0)")
    b2 = ax.bar(x + w/2, attic_b, w, color=C_ATTIC, label="Opt-in AF_KV_ATTIC=1 (FQ3P5)")
    ax.set_title("B. Decode & Concurrent Group Delivery (tok/s)", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("Tokens / sec (higher is better)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 200)
    for rect, v in zip(b1, port_b):
        ax.text(rect.get_x() + rect.get_width()/2 - 0.03, v + 2.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE, fontweight="bold")
    for rect, v in zip(b2, attic_b):
        ax.text(rect.get_x() + rect.get_width()/2 + 0.03, v + 2.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_ATTIC, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92, edgecolor=SPINE_C)

    # Panel C: Startup Lockstep & Tail TTFT (lower is better)
    ax = axes[1, 0]
    style_ax(ax, "y")
    labels_c = ["C1", "C4", "C8", "C8+system"]
    med_c  = [0.53, 1.53, 1.76, 3.03]
    last_c = [0.53, 1.53, 2.77, 6.06]
    x = np.arange(len(labels_c))
    b1 = ax.bar(x - w/2, med_c,  w, color=C_TEAL, label="Median client TTFT")
    b2 = ax.bar(x + w/2, last_c, w, color=C_AF,   label="Last client TTFT")
    ax.set_title("C. Concurrent Client Startup Latency (TTFT, lower is better)", fontsize=11.3, fontweight="bold", pad=10)
    ax.set_ylabel("Seconds to First Token", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 7.6)
    for rect, v in zip(b1, med_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.14, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.8, color=C_TEAL, fontweight="bold")
    for rect, v in zip(b2, last_c):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.14, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.8, color=C_AF, fontweight="bold")
    ax.text(1.0, 2.3, "7.3 ms C4\nlockstep!", ha="center", fontsize=8.4, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#a7f3d0"))
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.92, edgecolor=SPINE_C)

    # Panel D: Verification, Quality & Engineering Scale
    ax = axes[1, 1]
    ax.set_facecolor(BG_FIG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("D. Quality Gates & Engineering Scale (v0.9.0-beta)", fontsize=11.3, fontweight="bold", pad=10)
    gates = [
        ("[PASS] Quality Checks:",   "checks-v2 PASSED (dafb8c31d291, 47/47 + 16 FQ3P5)"),
        ("[PASS] Crosstalk:",        "236 / 236 (incl. 24/24 8+image, 72/72 C24, 27/27 queued)"),
        ("[PASS] Needles & Paused:", "8/8 needles (32K/128K), paused -0.00074 / -0.00020 nats"),
        ("[PASS] Score & Agree:",    "score/65536 +0.00026, 16K@3 -0.00163, agree 97.7/96.7%"),
        ("[PASS] Sampled Tokens:",   "0/1024 (C1), 0/4096 (C4), 1/6144 (C8) within 3 sigma"),
        ("[PASS] Free RAM (h2h):",   "3.93 / 4.71 GiB free (portable max, AF_RESERVE_GIB=5)"),
        ("[PASS] 600K Pool Proof:",  "fill-a 600K 4/4 codes, 2.41M active KV, 3.59/4.64 GiB free"),
        ("[INFO] Engineering:",      "710 commits, 72 CUDA files, 185 AF_* knobs, 123 tests"),
    ]
    y0 = 0.90
    for tag, desc in gates:
        is_info = tag.startswith("[INFO]")
        ax.text(0.01, y0, tag, fontsize=8.9, fontweight="bold", fontfamily="DejaVu Sans Mono",
                color=C_BLUE if is_info else C_GREEN, va="top", transform=ax.transAxes)
        ax.text(0.39, y0, desc, fontsize=8.8, color=TXT_DARK, va="top", transform=ax.transAxes)
        y0 -= 0.115

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT / "scorecard.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Cold Prefill Throughput & Prompt Time Saved (images/cold_prefill.png)
# ---------------------------------------------------------------------------
def make_cold_prefill():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle(
        "Cold Prefill Performance: Stock Mia 0febf4b vs ArcFlash v0.9.0-beta (2x DGX Spark TP=2)",
        fontsize=13.8, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "4.19M shared FP8 KV pool | Paired ABBA against stock latest Mia 0febf4b (Dec 29) + opt-in double-4K spark-attic track",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    # Left: Paired 32K / 128K Throughput (tok/s)
    style_ax(ax1, "y")
    x = np.arange(2)
    w = 0.26
    mia   = [3263.0, 3137.6]
    port  = [3985.6, 3842.6]
    attic = [4096.6, 4002.5]
    ax1.axhline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    b1 = ax1.bar(x - w, mia,   w, color=C_MIA,   label="Mia 0febf4b (Dec 29, 1.64M KV)", zorder=3)
    b2 = ax1.bar(x,     port,  w, color=C_AF,    label="ArcFlash v0.9 max (portable 16K)", zorder=3)
    b3 = ax1.bar(x + w, attic, w, color=C_ATTIC, label="ArcFlash v0.9 + attic (26K + OWNER)", zorder=3)
    ax1.set_title("A. Cold Prefill Throughput (tok/s, higher is better)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_ylabel("Cold Prefill (tok/s)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["32,768 tokens", "131,072 tokens"], fontsize=10, fontweight="bold")
    ax1.set_ylim(2600, 4520)
    for r, v in zip(b1, mia):
        ax1.text(r.get_x() + r.get_width()/2, v + 32, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.7, color=TXT_MID, fontweight="bold")
    for r, v, p in zip(b2, port, ["+22.1%", "+22.5%"]):
        ax1.text(r.get_x() + r.get_width()/2, v + 32, f"{v:,.0f}\n{p}", ha="center", va="bottom", fontsize=8.6, color=C_AF, fontweight="bold",
                 bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.6))
    for r, v, p in zip(b3, attic, ["+25.5%", "+27.6%"]):
        ax1.text(r.get_x() + r.get_width()/2, v + 32, f"{v:,.0f}\n{p}", ha="center", va="bottom", fontsize=8.6, color=C_ATTIC, fontweight="bold",
                 bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.6))
    ax1.legend(loc="lower right", fontsize=8.1, framealpha=0.94, edgecolor=SPINE_C)

    # Right: Wall-Clock Prompt Read Time (seconds, lower is better)
    style_ax(ax2, "y")
    t_mia   = [32768.0 / 3263.0, 131072.0 / 3137.6]   # 10.04s, 41.77s
    t_port  = [32768.0 / 3985.6, 131072.0 / 3842.6]   #  8.22s, 34.11s
    t_attic = [32768.0 / 4096.6, 131072.0 / 4002.5]   #  8.00s, 32.75s
    b1 = ax2.bar(x - w, t_mia,   w, color=C_MIA,   label="Mia 0febf4b (Dec 29)")
    b2 = ax2.bar(x,     t_port,  w, color=C_AF,    label="ArcFlash v0.9 max (portable)")
    b3 = ax2.bar(x + w, t_attic, w, color=C_ATTIC, label="ArcFlash v0.9 + attic (26K + OWNER)")
    ax2.set_title("B. Cold Prompt Wall Time (seconds, lower is better)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.set_ylabel("Seconds to Read Full Prompt", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["32,768 tokens", "131,072 tokens"], fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 49.5)
    for r, v in zip(b1, t_mia):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.65, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.7, color=TXT_MID, fontweight="bold")
    for r, v, s in zip(b2, t_port, [t_port[0] - t_mia[0], t_port[1] - t_mia[1]]):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.65, f"{v:.2f} s\n({s:.1f} s)", ha="center", va="bottom", fontsize=8.5, color=C_AF, fontweight="bold")
    for r, v, s in zip(b3, t_attic, [t_attic[0] - t_mia[0], t_attic[1] - t_mia[1]]):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.65, f"{v:.2f} s\n({s:.1f} s)", ha="center", va="bottom", fontsize=8.5, color=C_ATTIC, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.1, framealpha=0.94, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "Portable max (3,986 / 3,843 tok/s) runs out of the box with 0.0% control spread (h2h-20261229-231549). Attic 26K adds AF_KV_ATTIC=1 + AF_OWNER_FFN=1 + AF_QP_LOCAL_FFN=1 + AF_CHUNK=26624.",
        ha="center", fontsize=8.2, color=TXT_MID,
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
        "Multi-Client Serving: Group Delivery & Tail Wait (Mia vs ArcFlash v0.9.0-beta)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Paired h2h vs Mia 0febf4b (C1/C4, dafb8c31d291) & h2h8 (C8/C8+sys, 5dc57182b22c) | Burst hold + 4K packing eliminates 24-27s startup stalls",
        ha="center", fontsize=9.6, color=TXT_MID,
    )

    # Left: whole_tok_s
    style_ax(ax1, "y")
    cats = ["C1\n(h2h)", "C4\n(h2h)", "C8\n(h2h8)", "C8+system\n(h2h8)"]
    mia = [42.7, 76.7, 94.6, 56.7]
    af  = [44.5, 97.9, 136.3, 107.4]
    x = np.arange(len(cats))
    w = 0.35
    b1 = ax1.bar(x - w/2, mia, w, color=C_MIA, label="Mia upstream")
    b2 = ax1.bar(x + w/2, af,  w, color=C_BLUE, label="ArcFlash v0.9.0-beta max")
    b2[0].set_hatch("///")
    b2[0].set_edgecolor("#ffffff")
    ax1.set_title("End-to-End Group Delivery (whole_tok_s)", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Tokens / sec (request start to last token)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 188)
    for r, v in zip(b1, mia):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TXT_MID, fontweight="bold")
    for r, v, d, c in zip(b2, af, ["+5.0%\nnoisy", "+27.4%\nWIN", "+44.0%\nWIN", "+89.4%\nWIN"], [C_AMBER, C_AF, C_AF, C_AF]):
        ax1.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f}\n{d}", ha="center", va="bottom", fontsize=8.5, color=c, fontweight="bold")
    ax1.legend(handles=[
        mpatches.Patch(color=C_MIA, label="Mia upstream"),
        mpatches.Patch(color=C_BLUE, label="ArcFlash max (hatched = noisy; +9.7% C1 WIN w/ attic)"),
    ], loc="upper left", fontsize=8.2, framealpha=0.92, edgecolor=SPINE_C)

    # Right: Last-client TTFT (horizontal)
    style_ax(ax2, "x")
    cats2 = ["C8+system\n(h2h8)", "C8 plain\n(h2h8)", "C4 plain\n(h2h)"]
    mia2 = [27.05, 23.94, 9.09]
    af2  = [ 6.06,  2.77, 1.53]
    y = np.arange(len(cats2))
    h = 0.34
    r1 = ax2.barh(y + h/2, mia2, h, color=C_MIA, label="Mia upstream")
    r2 = ax2.barh(y - h/2, af2,  h, color=C_TEAL, label="ArcFlash max")
    ax2.set_title("Last-Client Wait Time (TTFT, lower is better)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Seconds until last client sees first token", fontsize=9.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats2, fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, 34.0)
    for r, v in zip(r1, mia2):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s", va="center", ha="left", fontsize=9.2, color=TXT_MID, fontweight="bold")
    for r, v, m in zip(r2, af2, ["4.5x faster", "8.7x faster", "5.9x faster"]):
        ax2.text(v + 0.45, r.get_y() + r.get_height()/2, f"{v:.2f} s ({m})", va="center", ha="left", fontsize=9.2, color=C_AF, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.92, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "Simultaneous C4 active decode is also an official ABBA WIN vs Mia 0febf4b: 102.2 -> 108.3 tok/s (+5.9%, peak 112.5). C8 Mia had 0 valid all-8 overlaps vs 159.5 tok/s active on ArcFlash.",
        ha="center", fontsize=8.2, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "group_delivery_ttft.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Smoothness, Lockstep Startup & Stability (images/smoothness_stability.png)
# ---------------------------------------------------------------------------
def make_smoothness_stability():
    fig = plt.figure(figsize=(13.5, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.28)
    fig.suptitle(
        "Smoothness, Lockstep Startup & Production Stability (Measured v0.9.0-beta)",
        fontsize=14.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.93,
        "Exact timestamps from h2h (vs Mia 0febf4b) & h2h8: dead startup wait vs simultaneous streaming window, startup spread, and run-to-run repeatability",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    # Top spanning panel: Request Timeline Anatomy (C4 & C8)
    ax_top = fig.add_subplot(gs[0, :])
    style_ax(ax_top, "x")
    # (label, wait_s, overlap_s, tail_s, total_s, note)
    rows = [
        ("C8 · ArcFlash max", 2.77, 19.88, 7.41, 30.06, "30.1 s total (-13.2 s, 2.77 s last TTFT)"),
        ("C8 · Mia upstream", 23.94, 0.0,  19.33, 43.27, "43.3 s total (0 valid all-8 overlaps)"),
        ("C4 · ArcFlash max", 1.53, 17.41, 1.98, 20.92, "20.9 s total (-5.8 s, 7.3 ms lockstep)"),
        ("C4 · Mia 0febf4b",  9.09,  9.56, 8.05, 26.70, "26.7 s total (4.71 s startup spread)"),
    ]
    ys = [0, 1, 2.4, 3.4]
    h = 0.62
    for y, (lbl, wait, ov, tail, tot, note) in zip(ys, rows):
        ax_top.barh(y, wait, height=h, left=0, color=C_AMBER, alpha=0.88)
        if ov > 0:
            ax_top.barh(y, ov, height=h, left=wait, color=C_TEAL, alpha=0.92)
        ax_top.barh(y, tail, height=h, left=wait + ov, color="#94a3b8", alpha=0.75)
        if wait >= 6.0:
            ax_top.text(wait / 2, y, f"wait {wait:.1f}s", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
        if ov >= 12.0:
            ax_top.text(wait + ov / 2, y, f"all streaming together: {ov:.1f}s", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#ffffff")
        elif ov >= 7.0:
            ax_top.text(wait + ov / 2, y, f"streaming: {ov:.1f}s", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#ffffff")
        col = C_AF if "ArcFlash" in lbl else TXT_MID
        ax_top.text(tot + 0.5, y, note, ha="left", va="center", fontsize=8.7, fontweight="bold", color=col)

    ax_top.set_yticks(ys)
    ax_top.set_yticklabels([r[0] for r in rows], fontsize=9.5, fontweight="bold")
    ax_top.set_xlim(0, 62.0)
    ax_top.set_xlabel("Elapsed Wall Time from Request Burst Start (seconds)", fontsize=9.3)
    ax_top.set_title("1. Multi-Client Timeline Anatomy: Startup Wait vs Synchronized Streaming Window", fontsize=11, fontweight="bold", pad=8)
    ax_top.legend(handles=[
        mpatches.Patch(color=C_AMBER, alpha=0.88, label="Staggered startup wait (0 -> last client TTFT)"),
        mpatches.Patch(color=C_TEAL,  alpha=0.92, label="All clients streaming simultaneously"),
        mpatches.Patch(color="#94a3b8", alpha=0.75, label="Tail drain (partial clients finishing)"),
    ], loc="upper right", fontsize=8.3, framealpha=0.95, edgecolor=SPINE_C)

    # Bottom Left: Startup Spread Dumbbell (Median -> Last TTFT)
    ax_bl = fig.add_subplot(gs[1, 0])
    style_ax(ax_bl, "x")
    db_rows = [
        ("C8 ArcFlash", 1.76, 2.77, C_AF,  "1.76 -> 2.77s (1.01s, 13x tighter)"),
        ("C8 Mia",     10.57, 23.94, C_MIA, "10.57 -> 23.94s (13.4s spread)"),
        ("C4 ArcFlash", 1.53, 1.53, C_AF,  "1.53 -> 1.53s (7.3 ms lockstep!)"),
        ("C4 Mia",      4.38,  9.09, C_MIA, "4.38 -> 9.09s (4.71s spread)"),
    ]
    for i, (lbl, m, l, col, txt) in enumerate(db_rows):
        ax_bl.plot([m, l], [i, i], color=col, linewidth=4.0, solid_capstyle="round", zorder=3)
        ax_bl.scatter([m], [i], color=col, s=55, zorder=4)
        ax_bl.scatter([l], [i], color=C_AMBER if col == C_MIA else C_GREEN, s=60, zorder=5)
        ax_bl.text(l + 0.9, i, txt, va="center", ha="left", fontsize=8.4,
                   fontweight="bold" if col == C_AF else "normal", color=C_AF if col == C_AF else TXT_MID)
    ax_bl.set_yticks(range(len(db_rows)))
    ax_bl.set_yticklabels([r[0] for r in db_rows], fontsize=9.2, fontweight="bold")
    ax_bl.set_xlim(0, 39.5)
    ax_bl.set_xlabel("Time to First Token (seconds)", fontsize=9.2)
    ax_bl.set_title("2. Client Startup Spread (Median -> Last TTFT)", fontsize=10.8, fontweight="bold", pad=8)

    # Bottom Right: Inter-Token Smoothness & Repeatability
    ax_br = fig.add_subplot(gs[1, 1])
    style_ax(ax_br, "y")
    g_lbls = ["C1 p95 Gap\n(h2h)", "C4 p95 Gap\n(h2h)", "Prefill 32K\nSpread (%)", "Prefill 128K\nSpread (%)"]
    mia_g = [55.8, 106.5, 0.0, 0.0]
    af_g  = [51.1,  97.0, 0.5, 0.2]
    # Plot p95 inter-token gaps cleanly on left axis, annotate spread on right
    ax_br.clear()
    style_ax(ax_br, "y")
    cats_g = ["C1 p95 Gap\n(ms, lower better)", "C4 p95 Gap\n(ms, lower better)"]
    x = np.arange(2)
    w = 0.34
    b1 = ax_br.bar(x - w/2, [55.8, 106.5], w, color=C_MIA, label="Mia 0febf4b")
    b2 = ax_br.bar(x + w/2, [51.1,  97.0], w, color=C_AF,  label="ArcFlash v0.9.0-beta max")
    ax_br.set_title("3. Steady Inter-Token p95 Gap (lower = smoother)", fontsize=10.8, fontweight="bold", pad=8)
    ax_br.set_ylabel("p95 Inter-Token Gap (ms)", fontsize=9.2)
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(cats_g, fontsize=9.2, fontweight="bold")
    ax_br.set_ylim(0, 148)
    for r, v in zip(b1, [55.8, 106.5]):
        ax_br.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, color=TXT_MID, fontweight="bold")
    for r, v, d in zip(b2, [51.1, 97.0], ["-8.4%", "-8.9%"]):
        ax_br.text(r.get_x() + r.get_width()/2, v + 2.5, f"{v:.1f} ms\n({d})", ha="center", va="bottom", fontsize=8.8, color=C_AF, fontweight="bold")
    ax_br.text(0.5, 0.94, "h2h prefill control spread: 0.0% / 0.0%  |  checks: 236/236 crosstalk, 0 OOMs",
               transform=ax_br.transAxes, ha="center", va="top", fontsize=8.0, fontweight="bold", color=C_GREEN,
               bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#a7f3d0"))
    ax_br.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), fontsize=8.2, framealpha=0.92, edgecolor=SPINE_C)

    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(OUT / "smoothness_stability.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. KV Pool Capacity & Free RAM Headroom (images/kv_memory_headroom.png)
# ---------------------------------------------------------------------------
def make_kv_memory():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.55]})
    fig.suptitle(
        "Shared FP8 KV Pool Capacity (4.19M) & Unified RAM Headroom on 2x DGX Spark",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "2-rank split KV (AF_KV_SPLIT=2) + slimmed QB arena (AF_ARENA_QB_SLIM=1) + streamed vision + 5 GiB reserve hold 2.56x KV safely above floor",
        ha="center", fontsize=9.5, color=TXT_MID,
    )

    # Left: KV Pool tokens
    style_ax(ax1, "y")
    modes = ["Mia upstream\n(replicated, 4 slots)", "ArcFlash v0.9.0-beta\n(split KV, 8 slots)"]
    pools = [1.6384, 4.194304]
    ax1.bar(modes, pools, width=0.48, color=[C_MIA, C_AF])
    ax1.set_title("Shared FP8 KV + DSA Indexer Pool", fontsize=11, fontweight="bold", pad=8)
    ax1.set_ylabel("Million Tokens in Shared Pool", fontsize=9.5)
    ax1.set_ylim(0, 5.05)
    ax1.text(0, pools[0] + 0.12, "1.64M tok\n(13.09 GiB/rank)", ha="center", va="bottom", fontsize=9.3, color=TXT_MID, fontweight="bold")
    ax1.text(1, pools[1] + 0.12, "4.19M tok (2.56x)\n(16.76 GiB/rank)", ha="center", va="bottom", fontsize=9.3, color=C_AF, fontweight="bold")

    # Right: Lowest observed free RAM across measured v0.9.0-beta runs
    style_ax(ax2, "y")
    runs = ["Mia\n0febf4b", "Portable max\nh2h (RES=5)", "Attic 26K\npf4k-owner", "Attic FQ3P5\nv2-wave2", "600K Context\n(fill-a)"]
    r0   = [7.81, 3.93, 4.01, 3.93, 3.59]
    r1   = [5.42, 4.71, 4.76, 4.32, 4.64]
    x = np.arange(len(runs))
    w = 0.35
    b0 = ax2.bar(x - w/2, r0, w, color=C_BLUE, label="Rank 0 (primary, API head)")
    b1 = ax2.bar(x + w/2, r1, w, color=C_TEAL, label="Rank 1 (worker)")
    b0[0].set_color(C_MIA); b1[0].set_color("#cbd5e1")
    ax2.axhline(3.0, color=C_RED, linestyle="--", linewidth=1.3, label="3.0 GiB serving floor")
    ax2.set_title("Lowest Observed Free RAM Across v0.9.0-beta Runs (GiB)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_ylabel("Minimum MemAvailable (GiB)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs, fontsize=8.9, fontweight="bold")
    ax2.set_ylim(0, 9.5)
    for r, v in zip(b0, r0):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=TXT_DARK, fontweight="bold")
    for r, v in zip(b1, r1):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=TXT_MID, fontweight="bold")
    ax2.legend(handles=[
        mpatches.Patch(color=C_BLUE, label="ArcFlash Rank 0 (measured)"),
        mpatches.Patch(color=C_TEAL, label="ArcFlash Rank 1 (measured)"),
        mpatches.Patch(color=C_MIA,  label="Mia 0febf4b baseline (R0 / R1)"),
        plt.Line2D([0], [0], color=C_RED, linestyle="--", linewidth=1.3, label="3.0 GiB serving floor"),
    ], loc="upper right", fontsize=8.1, framealpha=0.94, edgecolor=SPINE_C)

    fig.text(
        0.5, 0.015,
        "All bars show directly measured minimum Linux MemAvailable on 2x NVIDIA DGX Spark (128 GB UMA each). Portable max holds >= 3.93 GiB free on both ranks.",
        ha="center", fontsize=8.1, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "kv_memory_headroom.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Quality, Likelihood & Bit-Exactness Summary (images/quality_verification.png)
# ---------------------------------------------------------------------------
def make_quality():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.suptitle(
        "Quality Verification: NLL Drift & Prefill-Decode Agreement (checks-v2, dafb8c31d291)",
        fontsize=14, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.92,
        "Negative Delta-NLL means lower loss than sprint control | 236/236 crosstalk | 8/8 needles | 0/1024 C1, 0/4096 C4, 1/6144 C8 sampled (within 3 sigma)",
        ha="center", fontsize=9.4, color=TXT_MID,
    )

    # Left: Delta NLL (nats/tok) from checks-20261229-222628
    style_ax(ax1, "x")
    tests = ["paused/32768\n(interleaved)", "paused/131072\n(interleaved)", "score/65536\n(long text)", "score/16384@3\n(multi-turn)"]
    deltas = [-0.000735, -0.000202, 0.000255, -0.001629]
    colors = [C_AMBER if d > 0 else C_AF for d in deltas]
    y = np.arange(len(tests))
    bars = ax1.barh(y, [d * 1000 for d in deltas], height=0.52, color=colors)
    ax1.axvline(0, color=TXT_DARK, linewidth=1.0)
    ax1.set_title("Delta NLL vs Sprint Control (millinats/token, lower is better)", fontsize=10.6, fontweight="bold", pad=8)
    ax1.set_xlabel("Delta NLL (millinats / token)", fontsize=9.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(tests, fontsize=9.3, fontweight="bold")
    ax1.set_xlim(-2.35, 1.35)
    for r, d in zip(bars, deltas):
        val = d * 1000
        ha = "left" if val >= 0 else "right"
        pad = 0.06 if val >= 0 else -0.06
        ax1.text(val + pad, r.get_y() + r.get_height()/2, f"{d:+.6f}", va="center", ha=ha, fontsize=9.0, fontweight="bold", color=TXT_DARK)

    # Right: Prefill-Decode top-1 agreement (%)
    style_ax(ax2, "y")
    modes = ["agree/1\n(1 client)", "agree/8\n(8 clients)"]
    ctrl_a = [97.85, 97.22]
    max_a  = [97.66, 96.73]
    x = np.arange(len(modes))
    w = 0.34
    b1 = ax2.bar(x - w/2, ctrl_a, w, color=C_MIA, label="Sprint Control (FQ5, no split)")
    b2 = ax2.bar(x + w/2, max_a,  w, color=C_AF,  label="ArcFlash v0.9.0-beta max")
    ax2.set_title("Decode-vs-Prefill Top-1 Agreement (%)", fontsize=10.6, fontweight="bold", pad=8)
    ax2.set_ylabel("Top-1 Token Match (%)", fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=10, fontweight="bold")
    ax2.set_ylim(95.0, 99.2)
    for r, v in zip(b1, ctrl_a):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.3, color=TXT_MID, fontweight="bold")
    for r, v in zip(b2, max_a):
        ax2.text(r.get_x() + r.get_width()/2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.3, color=C_AF, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.92, edgecolor=SPINE_C)

    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(OUT / "quality_verification.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Dedicated 2x DGX Spark Competition Comparison (images/competition_comparison.png)
# ---------------------------------------------------------------------------
def make_competition_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.suptitle(
        "2x DGX Spark Ecosystem Comparison: NemoChonk-Flash-422B (TP=2)",
        fontsize=14.2, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.922,
        "Solid bars = Paired same-hardware measurements on our 2x DGX Sparks | Hatched bars = Self-reported published 2x Spark numbers (different prompts/quants)",
        ha="center", fontsize=9.3, color=TXT_MID,
    )

    # Left: Cold Prefill (32K / 128K)
    style_ax(ax1, "x")
    pf_labels = [
        "Warpgrid*\n(EXL3 3.0b, 16.5K)",
        "PlusTen-AI v1.0.16*\n(EXL3 3.5b, 32K)",
        "PlusTen-AI v1.0.16*\n(EXL3 3.5b, 128K)",
        "Mia 0febf4b\n(Dec 29, 128K)",
        "Mia 0febf4b\n(Dec 29, 32K)",
        "ArcFlash v0.9 max\n(Portable, 128K)",
        "ArcFlash v0.9 max\n(Portable, 32K)",
        "ArcFlash + attic\n(26K+OWN, 128K)",
        "ArcFlash + attic\n(26K+OWN, 32K)",
    ]
    pf_vals = [2534.0, 2826.0, 2837.0, 3137.6, 3263.0, 3842.6, 3985.6, 4002.5, 4096.6]
    pf_cols = [C_COMP, C_COMP, C_COMP, C_MIA, C_MIA, C_TEAL, C_AF, "#fb923c", C_ATTIC]
    pf_hatch = ["///", "///", "///", "", "", "", "", "", ""]
    y = np.arange(len(pf_labels))
    bars = ax1.barh(y, pf_vals, height=0.64, color=pf_cols, edgecolor="#64748b", linewidth=0.7)
    for b, ht in zip(bars, pf_hatch):
        if ht:
            b.set_hatch(ht)
            b.set_edgecolor("#475569")
        else:
            b.set_edgecolor("none")
    ax1.axvline(4000, color=C_GREEN, linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(pf_labels, fontsize=8.4, fontweight="bold")
    ax1.set_xlim(0, 4850)
    ax1.set_xlabel("Cold Prefill Throughput (tok/s, higher is better)", fontsize=9.3)
    ax1.set_title("A. Cold Prefill (32K & 128K Context)", fontsize=11, fontweight="bold", pad=8)
    for b, v, ht in zip(bars, pf_vals, pf_hatch):
        col = TXT_MID if ht else (C_ATTIC if v >= 4000 else (C_AF if v >= 3800 else TXT_DARK))
        ax1.text(v + 48, b.get_y() + b.get_height()/2, f"{v:,.0f} tok/s", va="center", ha="left",
                 fontsize=8.6, fontweight="bold", color=col,
                 bbox=dict(facecolor=BG_AX, edgecolor="none", pad=0.6))

    # Right: Decode Throughput (C1 & C4)
    style_ax(ax2, "x")
    dec_labels = [
        "Aktor Lab* (Dec 20, 3b)\nC1 decode",
        "PlusTen-AI* (EXL3)\nC1 prose / code",
        "Warpgrid* (EXL3 3.0b)\nC1 QA (MTP-3)",
        "Mia 0febf4b (Dec 29)\nC1 decode (paired)",
        "ArcFlash v0.9 max\nC1 portable (paired)",
        "ArcFlash + attic\nC1 FQ3P5 (paired)",
        "Warpgrid* (EXL3 3.0b)\nC4 aggregate",
        "PlusTen-AI* (EXL3)\nC4 prose / JSON",
        "Mia 0febf4b (Dec 29)\nC4 active (paired)",
        "ArcFlash v0.9 max\nC4 active (paired)",
        "ArcFlash + attic\nC4 FQ3P5 (paired)",
    ]
    dec_vals  = [27.6, 47.7, 44.8, 44.6, 46.6, 52.2, 69.9, 99.6, 102.2, 108.3, 110.8]
    dec_notes = ["27.6 (40.2 burst)", "36.9–47.7", "44.8", "44.6", "46.6 (pk 49.2)", "52.2 (pk 58.0)",
                 "69.9", "89.3–99.6", "102.2 (76.7 whole)", "108.3 (97.9 whole)", "110.8 (pk 121.7)"]
    dec_cols  = [C_COMP, C_COMP, C_COMP, C_MIA, C_AF, C_ATTIC, C_COMP, C_COMP, C_MIA, C_BLUE, C_ATTIC]
    dec_hatch = ["///", "///", "///", "", "", "", "///", "///", "", "", ""]
    y2 = np.arange(len(dec_labels))
    bars2 = ax2.barh(y2, dec_vals, height=0.64, color=dec_cols, edgecolor="#64748b", linewidth=0.7)
    for b, ht in zip(bars2, dec_hatch):
        if ht:
            b.set_hatch(ht)
            b.set_edgecolor("#475569")
        else:
            b.set_edgecolor("none")
    ax2.axhline(5.5, color=SPINE_C, linewidth=1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(dec_labels, fontsize=8.0, fontweight="bold")
    ax2.set_xlim(0, 152)
    ax2.set_xlabel("Decode Throughput (tok/s, higher is better)", fontsize=9.3)
    ax2.set_title("B. Single-User (C1) & 4-Client (C4) Decode", fontsize=11, fontweight="bold", pad=8)
    for b, v, note, ht in zip(bars2, dec_vals, dec_notes, dec_hatch):
        col = TXT_MID if ht else (C_ATTIC if v in (52.2, 110.8) else (C_AF if v in (46.6, 108.3) else TXT_DARK))
        ax2.text(v + 1.8, b.get_y() + b.get_height()/2, note, va="center", ha="left",
                 fontsize=8.2, fontweight="bold", color=col)

    fig.text(
        0.5, 0.012,
        "*Self-reported published numbers (not re-run on our harness): PlusTen-AI/Mistral-5-Flash-TP2 v1.0.16 (Dec 28), Warpgrid (Reddit EXL3 3.0b), Aktor Lab @lasse_ai (Dec 20, 3-bit). Mia 0febf4b & ArcFlash measured paired on the same 2x Sparks.",
        ha="center", fontsize=7.9, color=TXT_MID,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.89])
    fig.savefig(OUT / "competition_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Roofline & Headroom Summary (images/decode_headroom.png)
# ---------------------------------------------------------------------------
def make_headroom():
    fig, ax = plt.subplots(figsize=(12.8, 5.4))
    style_ax(ax, "x")
    fig.suptitle(
        "ArcFlash v0.9.0-beta: Measured Portable vs Opt-In Attic vs Physical GB10 Roofline",
        fontsize=14, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.915,
        "Normalized to physical 2x GB10 roofline (48 SMs/Spark, 240 GB/s LPDDR5X/Spark) | Solid = Measured Hardware, Hatched = Opt-In Attic / Remaining Theoretical Ceiling",
        ha="center", fontsize=9.3, color=TXT_MID,
    )

    rows = [
        ("C8+System\nwhole_tok_s", 56.7,  107.4, 112.0, 140.0, 155.0, "Mia 56.7",   "107.4 (+89.4% WIN)", "4.5x faster tail TTFT"),
        ("C8 Plain\nwhole_tok_s",  94.6,  136.3, 138.5, 170.0, 185.0, "Mia 94.6",   "136.3 (+44.0% WIN)", "170.6 active w/ attic"),
        ("C4 Plain\nwhole_tok_s",  76.7,   97.9,  98.7, 125.0, 140.0, "Mia 76.7",   "97.9 (+27.4% WIN)",  "110.8 active w/ attic"),
        ("C1 Decode\ntok/s",       44.6,   46.6,  52.2,  60.0,  65.0, "Mia 44.6",   "46.6 port / 52.2 attic", "pk 58.0 (LPDDR5X roof ~60)"),
        ("128K Prefill\ntok/s",  3137.6, 3842.6, 4002.5, 4200.0, 4400.0, "Mia 3,138", "3,843 port / 4,003 attic", "TC FP8 floor ~4,200"),
    ]
    y = np.arange(len(rows))
    h = 0.34
    for i, (name, mia, port, attic, roof, cap, l_mia, l_now, l_est) in enumerate(rows):
        p_mia   = mia / cap * 100
        p_port  = port / cap * 100
        p_attic = max(0.0, (attic - port) / cap * 100)
        p_roof  = max(0.0, (roof - max(port, attic)) / cap * 100)
        ax.barh(i + h/2, p_mia, height=h, color=C_MIA)
        ax.barh(i - h/2, p_port, height=h, color=C_BLUE)
        if p_attic > 0:
            ax.barh(i - h/2, p_attic, left=p_port, height=h, color=C_ATTIC)
        ax.barh(i - h/2, p_roof, left=p_port + p_attic, height=h, color="#bbf7d0", hatch="...", edgecolor=C_GREEN, linewidth=0.9)
        ax.text(p_mia + 1.2, i + h/2, l_mia, va="center", ha="left", fontsize=8.6, color=TXT_MID, fontweight="bold")
        ax.text(101.5, i + h/2 - 0.02, l_now, va="center", ha="left", fontsize=8.8, color=TXT_DARK, fontweight="bold")
        ax.text(101.5, i - h/2 - 0.02, l_est, va="center", ha="left", fontsize=8.3, color=C_AF, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 144)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100% of row scale"])

    handles = [
        mpatches.Patch(facecolor=C_MIA,   label="Mia 0febf4b (measured)"),
        mpatches.Patch(facecolor=C_BLUE,  label="ArcFlash v0.9.0-beta portable max (measured)"),
        mpatches.Patch(facecolor=C_ATTIC, label="ArcFlash + spark-attic opt-in (measured)"),
        mpatches.Patch(facecolor="#bbf7d0", hatch="...", edgecolor=C_GREEN, label="Remaining physical hardware roofline (est.)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=8.6, framealpha=0.95, edgecolor=SPINE_C)
    plt.tight_layout(rect=[0, 0.05, 1, 0.89])
    fig.savefig(OUT / "decode_headroom.png")
    plt.close(fig)


if __name__ == "__main__":
    make_scorecard()
    make_cold_prefill()
    make_group_delivery()
    make_smoothness_stability()
    make_kv_memory()
    make_quality()
    make_competition_comparison()
    make_headroom()
    print("Generated 8 charts in", OUT)
