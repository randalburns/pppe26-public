"""plot.py -- speedup and the Karp-Flatt fraction e, from the CSVs.

    python plot.py [machine, default M5] [fast cores]

Reads NAME.<machine>.csv and writes NAME.<machine>.svg for blur and hashtable:
speedup on the left, e on the right. A dotted line marks the last fast core.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"
machine = sys.argv[1] if len(sys.argv) > 1 else "M5"
fast = int(sys.argv[2]) if len(sys.argv) > 2 else None
TITLES = {"blur": "blur: a 3×3 box blur of a 128 MB image",
          "hashtable": "hashtable: partitioned by core, 4 MB, 10% full"}


def style(ax, ylabel, n):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0.5, n + 0.5)
    ax.set_xticks(range(1, n + 1))
    ax.set_xlabel("threads", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    if fast is not None and 1 <= fast < n:
        ax.axvline(fast + 0.5, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


for name, title in TITLES.items():
    if not os.path.exists(f"{name}.{machine}.csv"):
        continue                                # not measured yet
    rows = list(csv.DictReader(open(f"{name}.{machine}.csv")))
    n = [int(r["threads"]) for r in rows]
    s = [float(r["speedup"]) for r in rows]
    e = [float(r["e"]) for r in rows[1:]]
    top = n[-1]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    marks = dict(lw=2, marker="o", ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)

    style(left, "speedup over one thread", top)
    left.plot([1, top], [1, top], color=MUTED, lw=1, zorder=2)
    left.annotate("ideal", (0.8 * top, 0.8 * top), xytext=(-6, 4), textcoords="offset points",
                  color=MUTED, fontsize=9, ha="right")
    left.plot(n, s, color=BLUE, **marks)
    for k in sorted({fast, top} & set(n)):
        left.annotate(f"{s[k - 1]:.2f}×", (k, s[k - 1]), xytext=(4, -14), textcoords="offset points",
                      color=INK, fontsize=9, ha="left")
    left.set_ylim(0, top)
    if fast is not None and 1 <= fast < top:
        left.annotate("fast cores", (fast + 0.4, top * 0.99), color=MUTED, fontsize=9, ha="right", va="top")
        left.annotate("slow cores", (fast + 0.6, top * 0.02), color=MUTED, fontsize=9, ha="left", va="bottom")
    left.set_title(title, color=INK, fontsize=12, loc="left")

    style(right, "Karp–Flatt serial fraction e", top)
    right.axhline(0, color=MUTED, lw=1, zorder=2)
    right.plot(n[1:], e, color=ORANGE, **marks)
    for k in sorted({2, fast, top} & set(n[1:])):
        right.annotate(f"{e[k - 2]:.3f}", (k, e[k - 2]), xytext=(0, 9), textcoords="offset points",
                       color=INK, fontsize=9, ha="center")
    lo, hi = min(e + [0]), max(e)
    right.set_ylim(min(-0.02, lo - 0.02), max(0.1, hi * 1.15))
    right.set_title("e", color=INK, fontsize=12, loc="left")

    fig.tight_layout()
    fig.savefig(f"{name}.{machine}.svg", facecolor=SURFACE)
    if len(sys.argv) > 3:                       # also a PNG, for a quick look
        fig.savefig(f"{sys.argv[3]}/{name}.{machine}.png", facecolor=SURFACE, dpi=80)
    plt.close(fig)
