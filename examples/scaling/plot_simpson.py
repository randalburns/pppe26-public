"""plot_simpson.py -- weak scaling of the integration, from the CSV.

    python plot_simpson.py [machine, default M5] [fast cores, default 4]

Reads simpson_weak.<machine>.csv, which holds several repeats of
./simpson_weak (make run_simpson), and writes simpson_weak.<machine>.svg.
Points are medians over the repeats; whiskers run from the worst to the best.
Left: the scaled speedup, n T(1) / T(n), against the ideal. Right: the weak
efficiency T(1) / T(n). The work is linear and nothing is serial, so the
efficiency is also the scaled speedup per core. A dotted line marks the last
fast core.
"""
import csv
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"     # categorical slots 1 and 2
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"
machine = sys.argv[1] if len(sys.argv) > 1 else "M5"
fast = int(sys.argv[2]) if len(sys.argv) > 2 else 4

eff = {}                                # threads -> E_weak of each repeat
for r in csv.DictReader(open(f"simpson_weak.{machine}.csv")):
    if r["threads"] != "threads":       # each repeat writes its own header
        eff.setdefault(int(r["threads"]), []).append(float(r["E_weak"]))
threads = sorted(eff)
top = threads[-1]


def draw(ax, scale, color, ylabel, title, ideal):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0.5, top + 0.5)
    ax.set_xticks(threads)
    ax.set_xlabel("threads (the grid gets finer with them)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if fast < top:
        ax.axvline(fast + 0.5, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
    ax.plot([1, top], ideal, color=MUTED, lw=1, zorder=2)
    mid = [statistics.median(eff[n]) * scale(n) for n in threads]
    lo = [min(eff[n]) * scale(n) for n in threads]
    hi = [max(eff[n]) * scale(n) for n in threads]
    ax.vlines(threads, lo, hi, color=color, lw=1.5, zorder=3)
    ax.plot(threads, mid, color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE,
            markeredgewidth=1.3, zorder=4)
    for n in sorted({fast, top}):
        ax.annotate(f"{mid[n - 1]:.2f}", (n, mid[n - 1]), xytext=(0, -14), textcoords="offset points",
                    color=INK, fontsize=8, ha="center")
    ax.set_title(title, color=INK, fontsize=10, loc="left")


fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), facecolor=SURFACE)
draw(left, lambda n: n, BLUE, "scaled speedup", "Weak scaling speedup", [1, top])
left.set_ylim(0, top + 0.5)
left.annotate("ideal", (0.75 * top, 0.75 * top), xytext=(-6, 4), textcoords="offset points",
              color=MUTED, fontsize=8, ha="right")
draw(right, lambda n: 1, ORANGE, "T(1) / T(n)", "Weak efficiency (scaled speedup per core)", [1, 1])
right.set_ylim(0, 1.08)
right.set_yticks([0, 0.25, 0.5, 0.75, 1])
if fast < top:
    left.annotate("fast cores", (fast + 0.4, top * 0.98), color=MUTED, fontsize=8, ha="right", va="top")
    left.annotate("slow cores", (fast + 0.6, top * 0.98), color=MUTED, fontsize=8, ha="left", va="top")

fig.tight_layout()
fig.savefig(f"simpson_weak.{machine}.svg", facecolor=SURFACE)
if len(sys.argv) > 3:                       # also a PNG, for a quick look
    fig.savefig(f"{sys.argv[3]}/simpson_weak.{machine}.png", facecolor=SURFACE, dpi=80)
