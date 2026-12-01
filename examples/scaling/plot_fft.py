"""plot_fft.py -- weak scaling of the FFT, from the CSVs.

    python plot_fft.py          # Apple M5: reads fft_weak.M5.csv and
                                # fft_weak.serial.M5.csv, writes fft_weak.svg
    python plot_fft.py c7a      # 32 cores: reads the .c7a.csv files, writes
                                # fft_weak.c7a.svg

Each CSV holds several repeats of ./fft_weak (make run_fft). Bars and points
are medians over the repeats; whiskers run from the fastest to the slowest.
Left: where the time goes as N grows with the threads. Right: weak efficiency
T(1)/T(n), against the best the FFT's N log N work allows.
"""
import csv
import math
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"     # categorical slots 1 and 2
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"


def load(path):
    """Per thread count: lists of total, bit-reversal and stage ms, and T(1)/T(n)."""
    rows = [r for r in csv.reader(open(path)) if r and r[0] != "threads"]
    out, t1 = {}, None
    for r in rows:
        n, total, rev, stages = int(r[0]), float(r[2]), float(r[3]), float(r[4])
        if n == 1:
            t1 = total                          # each repeat starts at one thread
        d = out.setdefault(n, dict(bits=int(r[1]), total=[], rev=[], stages=[], eff=[]))
        d["total"].append(total); d["rev"].append(rev)
        d["stages"].append(stages); d["eff"].append(t1 / total)
    return out


def style(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)


med = statistics.median
machine = sys.argv[1] if len(sys.argv) > 1 else "M5"
suffix = "" if machine == "M5" else f".{machine}"
par, ser = load(f"fft_weak.{machine}.csv"), load(f"fft_weak.serial.{machine}.csv")
many = len(par) > 4                 # more thread counts: tighter labels, log axis
threads = sorted(par)
bits0 = par[1]["bits"]
best = {n: bits0 / par[n]["bits"] for n in threads}     # perfect parallelism

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)

# Left: stacked time, two bars per thread count.
style(left, "time (ms)")
width = 0.36
for k, n in enumerate(threads):
    for data, dx, name in ((par, -width / 2 - 0.02, "parallel"), (ser, width / 2 + 0.02, "serial")):
        d = data[n]
        st, rv = med(d["stages"]), med(d["rev"])
        left.bar(k + dx, st, width, color=BLUE, zorder=3)
        left.bar(k + dx, rv, width, bottom=st, color=ORANGE, zorder=3)
        left.plot([k + dx] * 2, [min(d["total"]), max(d["total"])], color=INK, lw=1, zorder=4)
        left.annotate(name[:3] + "." if many else name, (k + dx, 0), xytext=(0, -4),
                      textcoords="offset points", color=MUTED, fontsize=7 if many else 8,
                      ha="center", va="top", annotation_clip=False)
    ideal = med(par[1]["total"]) / best[n]
    left.plot([k - width - 0.06, k + width + 0.06], [ideal] * 2, color=INK, lw=1.2,
              ls=(0, (4, 2)), zorder=5)
# Direct labels: in the right margin, level with what they name; with many
# thread counts the short bars leave no room there, so they go top left.
last, edge = threads[-1], len(threads) - 1 + width + 0.12
names = (("bit reversal", med(ser[last]["stages"]) + med(ser[last]["rev"]) / 2, ORANGE),
         ("stages", med(ser[last]["stages"]) / 2, BLUE),
         ("perfect scaling (dashed)", med(par[1]["total"]) / best[last], INK))
for k, (text, y, color) in enumerate(names):
    if many:
        left.annotate(text, (0.04, 0.93 - 0.08 * k), xycoords="axes fraction",
                      color=color, fontsize=9, ha="left", va="center")
    else:
        left.annotate(text.replace(" (dashed)", "").replace(" ", "\n"), (edge, y),
                      color=color, fontsize=9, ha="left", va="center")
left.set_xticks(range(len(threads)))
left.set_xticklabels([f"{n}\n2^{par[n]['bits']}" if many else
                      f"{n} thread{'s' if n > 1 else ''}\nN = 2^{par[n]['bits']}" for n in threads],
                     color=INK)
left.tick_params(axis="x", pad=20, length=0)
left.set_xlim(-0.6, len(threads) - 0.4 if many else len(threads) + 0.05)
left.set_xlabel(("threads and N; " if many else "") +
                "each pair: bit reversal in parallel, or on one thread", color=INK)
left.set_title("FFT, N grows with the threads: time by step", color=INK, fontsize=12, loc="left")

# Right: weak efficiency.
style(right, "weak efficiency T(1) / T(n)")
marks = dict(lw=2, marker="o", ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
right.axhline(1, color=MUTED, lw=1, zorder=2)
right.plot(threads, [best[n] for n in threads], color=INK, lw=1.2, ls=(0, (4, 2)), zorder=2)
right.annotate("perfect scaling", (threads[-1], best[threads[-1]]),
               xytext=(6, 0), textcoords="offset points", color=INK, fontsize=9, ha="left", va="center")
for data, color, label, dy in ((par, BLUE, "parallel bit reversal", 7), (ser, ORANGE, "serial bit reversal", 7 if many else -7)):
    eff = [med(data[n]["eff"]) for n in threads]
    right.plot(threads, eff, color=color, **marks)
    for n, e in zip(threads[1:], eff[1:]):
        right.plot([n, n], [min(data[n]["eff"]), max(data[n]["eff"])], color=color, lw=1, zorder=2)
    right.annotate(f"{eff[-1]:.2f}  {label}", (threads[-1], eff[-1]), xytext=(8, dy),
                   textcoords="offset points", color=color, fontsize=9, ha="left", va="center")
if many:
    right.set_xscale("log", base=2)
    right.set_xlim(0.8, threads[-1] * 6)
else:
    right.set_xlim(0.7, threads[-1] + 2.0)
right.set_xticks(threads)
right.set_xticklabels([str(n) for n in threads])
right.minorticks_off()
right.set_xlabel("threads", color=INK)
right.set_ylim(0, 1.1)
right.set_title("weak efficiency", color=INK, fontsize=12, loc="left")

fig.tight_layout()
fig.savefig(f"fft_weak{suffix}.svg", facecolor=SURFACE)
if len(sys.argv) > 2:                # also a PNG, for a quick look
    fig.savefig(sys.argv[2], facecolor=SURFACE, dpi=110)
