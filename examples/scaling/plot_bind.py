"""plot_bind.py -- close against spread thread placement on the 32 cores.

    python plot_bind.py             # reads NAME.{close,spread}.c7a.csv, writes bind.c7a.svg

Two memory-bound programs, each run twice: OMP_PROC_BIND=close fills one L3
group of 8 cores before the next; OMP_PROC_BIND=spread deals the threads out
across the four groups. One row per program: speedup on the left, e on the right.
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"     # close, spread: the colours of plot_scaling.py
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"
PROGRAMS = [("falling", "falling: prefix sum against the serial loop", 10),
            ("rising_triad", "the triad: a[i] = b[i] + 3 c[i], from DRAM", 10)]
BINDS = [("close", BLUE, "close: fill one group first"),
         ("spread", ORANGE, "spread: deal across the four groups")]


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0.5, 32.5)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32])
    ax.set_xlabel("threads", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for x in (8.5, 16.5, 24.5):                 # where close moves to the next L3 group
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


fig, axes = plt.subplots(2, 2, figsize=(10, 8), facecolor=SURFACE)
marks = dict(lw=2, marker="o", ms=4, markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=3)
for (name, title, s_top), (left, right) in zip(PROGRAMS, axes):
    style(left, "speedup over one thread")
    style(right, "Karp–Flatt serial fraction e")
    right.axhline(0, color=MUTED, lw=1, zorder=2)
    for bind, colour, label in BINDS:
        rows = list(csv.DictReader(open(f"{name}.{bind}.c7a.csv")))
        n = [int(r["threads"]) for r in rows]
        s = [float(r["speedup"]) for r in rows]
        e = [float(r["e"]) for r in rows[1:]]
        left.plot(n, s, color=colour, label=label, **marks)
        right.plot(n[1:], e, color=colour, label=label, **marks)
        dy = 8 if bind == "spread" else -14     # spread is the upper speedup curve at 8
        left.annotate(f"{s[7]:.2f}×", (8, s[7]), xytext=(-6, 6) if bind == "spread" else (0, dy),
                      textcoords="offset points", color=INK, fontsize=9,
                      ha="right" if bind == "spread" else "center")
        right.annotate(f"{e[6]:.2f}", (8, e[6]), xytext=(0, -18 if bind == "spread" else 8),
                       textcoords="offset points", color=INK, fontsize=9, ha="center")
    left.annotate(f"{s[-1]:.2f}×", (32, s[-1]), xytext=(0, 8), textcoords="offset points",
                  color=INK, fontsize=9, ha="right")
    left.set_ylim(0, s_top)
    right.set_ylim(-0.1, 1.0)
    left.set_title(title, color=INK, fontsize=12, loc="left")
    right.set_title("e", color=INK, fontsize=12, loc="left")
    left.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    left.annotate("close crosses into the next group", (8.7, s_top * 0.02), color=MUTED,
                  fontsize=9, ha="left", va="bottom")

fig.tight_layout()
fig.savefig("bind.c7a.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                           # also a PNG, for a quick look
    fig.savefig(f"{sys.argv[1]}/bind.c7a.png", facecolor=SURFACE, dpi=80)
