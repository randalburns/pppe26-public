"""plot_scaling.py -- speedup and the Karp-Flatt fraction e, from the CSVs.

    python plot_scaling.py          # Apple M5:  reads NAME.M5.csv,  writes NAME.svg
    python plot_scaling.py c7a      # 32 cores:  reads NAME.c7a.csv, writes NAME.c7a.svg

One figure per program: speedup on the left, e on the right. Within a machine
the axes are the same in every figure, with the exceptions named in a panel's
title (a zoomed e axis, or a taller speedup axis).
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Per machine: thread axis, the boundaries worth marking, the speedup axis, and
# the figures: (name, title, e limits, speedup limit, threads whose e is labelled).
# A labelled entry may be (threads, vertical offset of the label in points).
MACHINES = {
    "M5": dict(
        xmax=10, ticks=range(1, 11), s_max=8, bounds=[4.5],
        notes=[("performance cores", 4.4, "right", "top"), ("efficiency cores", 4.6, "left", "bottom")],
        figures=[
            ("flat", "flat: one unit of work in ten is serial", None, None, [2, 3, 4]),
            ("rising", "rising: a[i] = sqrt(b[i]) * sqrt(c[i]), from DRAM", None, None, [2, 3, 4]),
            ("jumps", "jumps: a compute-bound loop on 4 P + 6 E cores", (0, 0.08), None, [(4, -16), 5, 10]),
            ("falling", "falling: prefix sum against the serial loop", None, None, [2, 3, 4]),
            ("cache", "cache: random reads, one slice of the table per thread", None, None, [2, 4]),
        ]),
    "c7a": dict(     # AWS c7a.8xlarge: 32 identical cores, four L3 caches of 8 cores
        xmax=32, ticks=[1, 4, 8, 12, 16, 20, 24, 28, 32], s_max=34, bounds=[8.5, 16.5, 24.5],
        notes=[("L3 groups of 8 cores", 8.3, "right", "top")],
        figures=[
            ("flat", "flat: one unit of work in ten is serial", None, None, [2, 16, 32]),
            ("rising_triad", "rising: a[i] = b[i] + 3 c[i], from DRAM", None, None, [2, 8, 16, 32]),
            ("rising", "the sqrt kernel: compute-bound on this machine", None, None, [8, 32]),
            ("jumps", "a compute-bound loop on identical cores: no jump", None, None, [2, 32]),
            ("falling", "falling: prefix sum against the serial loop", None, None, [2, 8, 16, 32]),
            ("cache", "cache: random reads, one slice per thread", None, 70, [2, 8, 32]),
        ]),
}
E_LIM = (-0.2, 1.1)
BLUE, ORANGE = "#2a78d6", "#eb6834"     # categorical slots 1 and 2
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"

machine = sys.argv[1] if len(sys.argv) > 1 else "M5"
M = MACHINES[machine]
suffix = "" if machine == "M5" else f".{machine}"


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0.5, M["xmax"] + 0.5)
    ax.set_xticks(list(M["ticks"]))
    ax.set_xlabel("threads", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for x in M["bounds"]:
        ax.axvline(x, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


for name, title, e_lim, s_lim, labelled in M["figures"]:
    rows = list(csv.DictReader(open(f"{name}.{machine}.csv")))
    n = [int(r["threads"]) for r in rows]
    s = [float(r["speedup"]) for r in rows]
    e = [float(r["e"]) for r in rows[1:]]       # e is undefined on one thread
    s_top = s_lim or M["s_max"]
    dense = len(n) > 12                          # many points: smaller markers

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    marks = dict(lw=2, marker="o", ms=4 if dense else 6, markeredgecolor=SURFACE,
                 markeredgewidth=0.8 if dense else 1.5, zorder=3)

    style(left, "speedup over one thread")
    top = min(M["xmax"], s_top)
    left.plot([1, top], [1, top], color=MUTED, lw=1, zorder=2)
    left.annotate("ideal", (0.76 * top, 0.76 * top), xytext=(-6, 4), textcoords="offset points",
                  color=MUTED, fontsize=9, ha="right")
    left.plot(n, s, color=BLUE, **marks)
    left.annotate(f"{s[-1]:.2f}×", (n[-1], s[-1]), xytext=(-2, -9) if dense else (8, -4),
                  textcoords="offset points", color=INK, fontsize=9, va="top",
                  ha="right" if dense else "left")
    left.set_ylim(0, s_top)
    for text, x, ha, va in M["notes"]:
        y = s_top * (0.99 if va == "top" else 0.02)
        left.annotate(text, (x, y), color=MUTED, fontsize=9, ha=ha, va=va)
    left.set_title(title + (f" (speedup axis to {s_lim})" if s_lim else ""),
                   color=INK, fontsize=12, loc="left")

    style(right, "Karp–Flatt serial fraction e")
    right.axhline(0, color=MUTED, lw=1, zorder=2)
    right.plot(n[1:], e, color=ORANGE, **marks)
    for k in labelled:
        k, dy = k if isinstance(k, tuple) else (k, 8)       # (threads, label offset)
        right.annotate(f"{e[k - 2]:.3f}", (k, e[k - 2]), xytext=(0, dy),
                       textcoords="offset points", color=INK, fontsize=9, ha="center")
    right.set_ylim(*(e_lim or E_LIM))
    right.set_title("e" + (f", zoomed: {e_lim[0]} to {e_lim[1]}" if e_lim else ""),
                    color=INK, fontsize=12, loc="left")

    fig.tight_layout()
    fig.savefig(f"{name}{suffix}.svg", facecolor=SURFACE)
    if len(sys.argv) > 2:                        # also a PNG, for a quick look
        fig.savefig(f"{sys.argv[2]}/{name}{suffix}.png", facecolor=SURFACE, dpi=80)
    plt.close(fig)
