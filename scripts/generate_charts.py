#!/usr/bin/env python3
"""Generate dark-mode GitHub README visuals (assets/benchmark_hero.png & assets/architecture_pareto.png)
from verified Apple M5 Max (128 GB, 40-core Metal 4 GPU, 614 GB/s) benchmark results.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# GitHub Dark Palette
BG = "#0d1117"
CARD = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
GRID = "#21262d"

CYAN = "#58a6ff"
GREEN = "#3fb950"
PURPLE = "#bc8cff"
AMBER = "#f0883e"
RED = "#f85149"
TEAL = "#39d353"
SLATE = "#6e7681"
BLUE_DIM = "#388bfd"

OUT_DIR = Path(__file__).resolve().parent.parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "axes.edgecolor": BORDER,
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
})


def style_ax(ax, title, subtitle=""):
    ax.set_facecolor(CARD)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(BORDER)
        ax.spines[sp].set_linewidth(1.0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=TEXT, pad=20)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.8, color=MUTED, va="bottom")


def make_benchmark_hero():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=200)
    fig.patch.set_facecolor(BG)

    # Top title banner
    fig.text(
        0.035, 0.968,
        "Qwen4-35B-A3B on Apple M5 Max (40-Core Metal 4 NAX, 128 GB, 614 GB/s)",
        fontsize=17, fontweight="bold", color=TEXT, va="top",
    )
    fig.text(
        0.035, 0.930,
        "Verified OpenAI HTTP & CLI progression: 45.8 tok/s baseline -> 257.2 HTTP / 327.5 CLI peak / 536.4 coding peak (11.7x)  •  15–16/16 v2 gate",
        fontsize=10.0, color=MUTED, va="top",
    )

    # ------------------------------------------------------------------
    # Panel 1: Single-Stream Decode Progression
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    style_ax(ax, "1. Single-Stream Decode Throughput", "Higher is better (tok/s)  •  15–16/16 v2 quality gate")
    labels1 = [
        "Baseline llama.cpp Q8",
        "Stage 0 llama.cpp Q4",
        "Stage 4A oMLX + DF2",
        "Stage 4A mometal + DF2",
        "qwen4-metal4 Q4 (HTTP)",
        "Stage 6 Q4 + DF2 (CLI)",
        "Stage 6 Q3-4L Coding Peak",
    ]
    vals1 = [45.8, 81.7, 114.1, 238.7, 257.2, 327.5, 536.4]
    colors1 = [SLATE, SLATE, BLUE_DIM, AMBER, GREEN, CYAN, PURPLE]
    y1 = np.arange(len(labels1))
    bars1 = ax.barh(y1, vals1, height=0.62, color=colors1, edgecolor="none", zorder=3)
    ax.set_yticks(y1)
    ax.set_yticklabels(labels1, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 845)
    ax.set_xlabel("Tokens / sec", fontsize=9.2, color=MUTED)
    notes1 = ["1.0x", "1.8x", "2.5x", "5.2x", "5.6x · Lossless #1", "7.2x · 316.6 med", "11.7x · 86% acc"]
    for bar, v, note in zip(bars1, vals1, notes1):
        ax.text(
            v + 10, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}  ({note})",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if v >= 250 else "normal",
            color=TEXT if v >= 250 else MUTED,
        )

    # ------------------------------------------------------------------
    # Panel 2: 12K Context Prefill Throughput
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    style_ax(ax, "2. 12K Context Prefill Throughput", "Higher is better (tok/s)  •  Double-buffered BK=32 Metal 4.0 NAX")
    labels2 = [
        "Baseline llama.cpp Q8",
        "Stage 4A mometal + DF2",
        "Stage 4A mometal Plain",
        "Stage 3 Fused MLX",
        "qwen4-metal4 NAX + DF2",
        "qwen4-metal4 NAX Plain",
    ]
    vals2 = [1153, 1493, 1865, 2147, 2417, 2431]
    colors2 = [SLATE, AMBER, AMBER, BLUE_DIM, CYAN, GREEN]
    y2 = np.arange(len(labels2))
    bars2 = ax.barh(y2, vals2, height=0.58, color=colors2, zorder=3)
    ax.set_yticks(y2)
    ax.set_yticklabels(labels2, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 3850)
    ax.set_xlabel("Prompt Tokens / sec", fontsize=9.2, color=MUTED)
    notes2 = ["1.00x", "1.29x", "1.62x", "1.86x", "+62% vs mometal", "2.11x · NAX #1"]
    for bar, v, note in zip(bars2, vals2, notes2):
        ax.text(
            v + 45, bar.get_y() + bar.get_height() / 2,
            f"{v:,}  ({note})",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if v >= 2400 else "normal",
            color=TEXT if v >= 2400 else MUTED,
        )

    # ------------------------------------------------------------------
    # Panel 3: 16-Task Deterministic Eval Total Wall Time
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    style_ax(ax, "3. 16-Task Quality Eval Wall Time (All 15/16 PASS)", "Lower is better (seconds)  •  Coding, SQL, Math CoT, 8K/24K Needle")
    labels3 = [
        "Stage 2 Stock MLX",
        "Stage 3 Fused MLX + DF2",
        "Stage 4A mometal + DF2",
        "Stage 4B qwen4-metal4 + DF2",
        "Stage 5 L2 qwen4-metal4 + DF2",
    ]
    vals3 = [58.5, 46.6, 37.0, 25.9, 23.9]
    colors3 = [SLATE, BLUE_DIM, AMBER, CYAN, GREEN]
    y3 = np.arange(len(labels3))
    bars3 = ax.barh(y3, vals3, height=0.55, color=colors3, zorder=3)
    ax.set_yticks(y3)
    ax.set_yticklabels(labels3, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 82)
    ax.set_xlabel("Total Suite Wall Time (seconds)", fontsize=9.2, color=MUTED)
    notes3 = ["15/16", "15/16", "15/16 · 1.00x", "15/16 · 1.43x", "15/16 · 1.55x vs mometal"]
    for bar, v, note in zip(bars3, vals3, notes3):
        ax.text(
            v + 1.1, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}s  ({note})",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if v <= 26 else "normal",
            color=TEXT if v <= 26 else MUTED,
        )

    # ------------------------------------------------------------------
    # Panel 4: Warm TTFT Latency
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    style_ax(ax, "4. Warm Time-To-First-Token (TTFT)", "Lower is better (ms)  •  Early CB0 flush + 2-CB decode + Mixed-Q3")
    labels4 = [
        "Baseline llama.cpp Q8",
        "Stage 0 llama.cpp Q4",
        "Stage 4A oMLX + DF2",
        "Stage 4A mometal + DF2",
        "Stage 4B qwen4-metal4 Plain",
        "Stage 5 L3 Mixed-Q3 + DF2",
    ]
    vals4 = [285.7, 155.0, 81.4, 71.7, 67.0, 63.2]
    colors4 = [SLATE, SLATE, BLUE_DIM, AMBER, CYAN, PURPLE]
    y4 = np.arange(len(labels4))
    bars4 = ax.barh(y4, vals4, height=0.58, color=colors4, zorder=3)
    ax.set_yticks(y4)
    ax.set_yticklabels(labels4, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 410)
    ax.set_xlabel("Milliseconds (ms)", fontsize=9.2, color=MUTED)
    notes4 = ["1.00x", "1.84x faster", "3.51x faster", "3.98x faster", "4.26x faster", "4.52x faster · #1"]
    for bar, v, note in zip(bars4, vals4, notes4):
        ax.text(
            v + 6, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f} ms  ({note})",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if v <= 68 else "normal",
            color=TEXT if v <= 68 else MUTED,
        )

    plt.subplots_adjust(left=0.17, right=0.975, top=0.835, bottom=0.075, wspace=0.46, hspace=0.44)
    fig.text(
        0.5, 0.015,
        "Stage 6 single-step: 5.12 ms Q4 / 4.96 ms Q3-4L (89.5% bus on LM head)  •  25/25 CTest & 38/38 GPU parity pass (incl. Metal 3.0 M1-M4 fallback)",
        ha="center", fontsize=8.8, color=MUTED,
    )
    out_path = OUT_DIR / "benchmark_hero.png"
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def draw_box(ax, x, y, w, h, title, body, edge=CYAN, fill=CARD, title_color=None, fontsize_t=9.5, fontsize_b=8.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        linewidth=1.5, edgecolor=edge, facecolor=fill, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h * 0.68, title,
        ha="center", va="center", fontsize=fontsize_t, fontweight="bold",
        color=title_color or edge, zorder=4,
    )
    if body:
        ax.text(
            x + w / 2, y + h * 0.30, body,
            ha="center", va="center", fontsize=fontsize_b, color=TEXT,
            linespacing=1.35, zorder=4,
        )


def make_architecture_pareto():
    fig = plt.figure(figsize=(15.5, 6.8), dpi=200)
    fig.patch.set_facecolor(BG)

    fig.text(
        0.035, 0.955,
        "Efficiency Pareto & Hardware-Agnostic Apple Silicon Auto-Routing",
        fontsize=16.5, fontweight="bold", color=TEXT, va="top",
    )
    fig.text(
        0.035, 0.908,
        "Top-left Pareto frontier: 2.5–3.6 GB resident RSS with 182–327.5 tok/s decode, automatic Metal 4.0 NAX (M5+) & Metal 3.0 fallback (M1–M4)",
        fontsize=9.8, color=MUTED, va="top",
    )

    # ------------------------------------------------------------------
    # Left Panel: Speed vs RSS Pareto
    # ------------------------------------------------------------------
    ax1 = fig.add_axes([0.06, 0.11, 0.43, 0.67])
    ax1.set_facecolor(CARD)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax1.spines[sp].set_color(BORDER)
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.set_title("Decode Throughput vs. Resident RSS Footprint", loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=20)
    ax1.text(0.0, 1.015, "Top-left is optimal (faster + lower memory)  •  All points 15–16/16 eval", transform=ax1.transAxes, fontsize=8.5, color=MUTED)

    # Shaded Pareto corner highlight
    pareto_zone = FancyBboxPatch(
        (0.8, 165), 6.2, 128,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        linewidth=1.2, edgecolor=GREEN, facecolor=GREEN, alpha=0.09, linestyle="--", zorder=1,
    )
    ax1.add_patch(pareto_zone)
    ax1.text(1.5, 286, "PARETO FRONTIER (mmap + Metal 4 NAX)", fontsize=8.0, fontweight="bold", color=GREEN, zorder=2)

    points = [
        # (rss, tps, label, color, marker, dx, dy, ha)
        (43.29, 45.78, "llama.cpp Q8\n(45.8 tok/s, 43.3 GB)", SLATE, "o", -1.5, 16, "right"),
        (37.15, 81.72, "llama.cpp Q4 (16/16)\n(81.7 tok/s, 37.2 GB)", SLATE, "o", -1.5, 16, "right"),
        (26.27, 50.44, "Stage 3 Fused MLX\n(50.4 med / 137.6 pk)", BLUE_DIM, "s", 0.0, -24, "center"),
        (19.34, 114.14, "oMLX + DF2\n(114.1 tok/s, 19.3 GB)", BLUE_DIM, "D", 1.2, 13, "left"),
        (3.61, 238.69, "mometal + DF2\n(238.7 tok/s, 3.6 GB)", AMBER, "^", 4.5, -2, "left"),
        (2.62, 182.07, "qwen4-metal4 Plain\n(182.1 tok/s, 2.6 GB)", CYAN, "o", 4.5, -18, "left"),
        (3.54, 257.23, "Stage 6 Lossless Q4 + DF2\n(257.2 HTTP / 327.5 CLI, 3.5 GB)", GREEN, "*", 4.5, 11, "left"),
        (3.51, 234.61, "Stage 6 Surgical Q3-4L (14.49 GB)\n(536.4 code pk, 16/16 plain)", PURPLE, "P", 4.5, -33, "left"),
    ]

    for rss, tps, lbl, col, mk, dx, dy, ha in points:
        sz = 230 if mk == "*" else (130 if mk == "P" else 95)
        ax1.scatter([rss], [tps], s=sz, c=col, marker=mk, edgecolors="#ffffff", linewidths=0.8, zorder=5)
        ax1.annotate(
            lbl,
            xy=(rss, tps),
            xytext=(rss + dx, tps + dy),
            fontsize=8.0,
            fontweight="bold" if col in (GREEN, PURPLE) else "normal",
            color=TEXT if col in (GREEN, PURPLE, CYAN) else MUTED,
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=BORDER, lw=0.9, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax1.set_xlim(0, 47)
    ax1.set_ylim(15, 305)
    ax1.set_xlabel("Resident Server RSS (GB)  —  lower is better", fontsize=9.3, color=MUTED)
    ax1.set_ylabel("1-Stream Median Decode (tok/s)", fontsize=9.3, color=MUTED)

    # ------------------------------------------------------------------
    # Right Panel: Hardware-Agnostic Apple Silicon Auto-Routing Diagram
    # ------------------------------------------------------------------
    ax2 = fig.add_axes([0.535, 0.09, 0.445, 0.70])
    ax2.set_facecolor(CARD)
    for sp in ax2.spines.values():
        sp.set_color(BORDER)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("Hardware-Agnostic Apple Silicon Auto-Routing", loc="left", fontsize=12, fontweight="bold", color=TEXT, pad=14)

    # Top box: detect_mac.py + launch.py
    draw_box(
        ax2, 0.14, 0.81, 0.72, 0.14,
        "scripts/detect_mac.py  +  scripts/launch.py",
        "Auto-detects Chip, GPU Cores, Unified RAM, Metal 4 NAX & Checkpoints",
        edge=CYAN, fill="#111a26", fontsize_t=9.8, fontsize_b=8.2,
    )

    # Arrows down to two GPU capability branches
    arrow_kw = dict(arrowstyle="-|>", color=MUTED, lw=1.4, mutation_scale=12)
    ax2.annotate("", xy=(0.27, 0.71), xytext=(0.38, 0.81), arrowprops=arrow_kw)
    ax2.annotate("", xy=(0.73, 0.71), xytext=(0.62, 0.81), arrowprops=arrow_kw)

    # Left branch: Apple M5+ (Metal 4.0 NAX)
    draw_box(
        ax2, 0.04, 0.51, 0.44, 0.20,
        "Apple M5+ (MTLGPUFamilyApple10)",
        "Metal 4.0 NAX Prefill (BK=32 ping-pong)\nMoE + HC + Dense + Q3 NAX (.metallib)\nAuto-prefers GPU NAX over FP16 ANE",
        edge=GREEN, fill="#102117", fontsize_t=9.0, fontsize_b=7.9,
    )

    # Right branch: Apple M1-M4 (Metal 3.0 Fallback)
    draw_box(
        ax2, 0.52, 0.51, 0.44, 0.20,
        "Apple M1 – M4 (Metal 3.0)",
        "Automatic Metal 3.0 Fallback\nsimdgroup_matrix Q4 & Q3 MoE\nParity-verified (MOMETAL_DISABLE_METAL4=1)",
        edge=AMBER, fill="#221910", fontsize_t=9.0, fontsize_b=7.9,
    )

    # Arrows down to Shared Decode & Speculation Layer
    ax2.annotate("", xy=(0.35, 0.42), xytext=(0.26, 0.51), arrowprops=arrow_kw)
    ax2.annotate("", xy=(0.65, 0.42), xytext=(0.74, 0.51), arrowprops=arrow_kw)

    # Middle-bottom box: Shared Stage 6 Decode & Speculation Engine
    draw_box(
        ax2, 0.06, 0.24, 0.88, 0.18,
        "Shared Stage 6 Decode & Speculation Runtime (qwen4-metal4)",
        "Fused MoE TopK+GU (-40 bar)  •  16B Coalesced HC (+25%)  •  G64 R=4 Head (89.5%)\n2-Branch Tree Verify (40L)  •  Serial DF2 + 65K Vocab  •  Auto Q4/Q3 Dispatch",
        edge=PURPLE, fill="#1b1426", fontsize_t=9.2, fontsize_b=7.8,
    )

    # Arrows to 3 bottom backend/checkpoint options
    for tx in (0.18, 0.50, 0.82):
        ax2.annotate("", xy=(tx, 0.17), xytext=(tx, 0.24), arrowprops=arrow_kw)

    draw_box(
        ax2, 0.04, 0.03, 0.28, 0.14,
        "Lossless 4-bit",
        "18.16 GB mmap (3.5 GB RSS)\n327.5 CLI / 257.2 HTTP | 15/16",
        edge=GREEN, fill=CARD, fontsize_t=8.6, fontsize_b=7.5,
    )
    draw_box(
        ax2, 0.36, 0.03, 0.28, 0.14,
        "Surgical Q3-4L",
        "14.49 GB mmap (-20.2%)\n536.4 code pk | 16/16 plain",
        edge=PURPLE, fill=CARD, fontsize_t=8.6, fontsize_b=7.5,
    )
    draw_box(
        ax2, 0.68, 0.03, 0.28, 0.14,
        "MLX / llama.cpp",
        "Optional --engine mlx\nor llamacpp (16/16 Q4)",
        edge=BLUE_DIM, fill=CARD, fontsize_t=8.6, fontsize_b=7.6,
    )

    out_path = OUT_DIR / "architecture_pareto.png"
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_benchmark_hero()
    make_architecture_pareto()
