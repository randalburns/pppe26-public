"""plot_fft_scaled.py -- scaled speedup of the FFT, from the CSVs.

    python plot_fft_scaled.py          # Apple M5: writes fft_scaled.svg
    python plot_fft_scaled.py c7a      # 32 cores: writes fft_scaled.c7a.svg

Reads the same CSVs as plot_fft.py. With n threads the transform has n times
the points and W(N) = (N/2) log2 N butterflies, which is more than n times
the work. One thread would need T(1) W(N) / W(N0) for it, so
    scaled speedup = W(N) / W(N0) * T(1) / T(n)
Left: the scaled speedup against the ideal, n. Right: the same divided by the
threads. Points are medians over the repeats; whiskers run from the worst to
the best.
"""
import csv
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"     # categorical slots 1 and 2
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"


def load(path):
    """Per thread count: the scaled speedup per core of each repeat."""
    out, t1, bits1 = {}, None, None
    for r in csv.reader(open(path)):
        if not r or r[0] == "threads":
            continue
        n, bits, total = int(r[0]), int(r[1]), float(r[2])
        if n == 1:
            t1, bits1 = total, bits         # each repeat starts at one thread
        out.setdefault(n, []).append(bits / bits1 * t1 / total)    # W(N)/W(N0) = n bits/bits1
    return out


machine = sys.argv[1] if len(sys.argv) > 1 else "M5"
suffix = "" if machine == "M5" else f".{machine}"
series = ((load(f"fft_weak.{machine}.csv"), BLUE, "parallel bit reversal"),
          (load(f"fft_weak.serial.{machine}.csv"), ORANGE, "serial bit reversal"))
threads = sorted(series[0][0])
top, many = threads[-1], len(threads) > 4
med = statistics.median

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), facecolor=SURFACE)
for ax, scale, ylabel, title in ((left, lambda n: n, "scaled speedup", "Weak scaling speedup"),
                                 (right, lambda n: 1, "scaled speedup / threads", "Scaled speedup per core")):
    ax.set_facecolor(SURFACE)
    ax.set_xlabel("threads (N grows with them)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.plot([1, top], [scale(1), scale(top)], color=MUTED, lw=1, zorder=2)
    for k, (data, color, label) in enumerate(series):
        mid = [med(data[n]) * scale(n) for n in threads]
        ax.vlines(threads, [min(data[n]) * scale(n) for n in threads],
                  [max(data[n]) * scale(n) for n in threads], color=color, lw=1.5, zorder=3)
        ax.plot(threads, mid, color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE,
                markeredgewidth=1.3, zorder=4)
        ax.annotate(f"{mid[-1]:.2f}", (top, mid[-1]), xytext=(6, 0), textcoords="offset points",
                    color=color, fontsize=8, ha="left", va="center")
        if ax is right:
            ax.annotate(label, (0.97, 0.80 - 0.09 * k), xycoords="axes fraction", color=color,
                        fontsize=8, ha="right")
    if many:
        ax.set_xscale("log", base=2)
    ax.set_xlim(0.85 if many else 0.7, top * 1.6 if many else top + 0.6)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(n) for n in threads])
    ax.minorticks_off()
    ax.set_title(title, color=INK, fontsize=10, loc="left")

if many:
    left.set_yscale("log", base=2)
    left.set_yticks(threads)
    left.set_yticklabels([str(n) for n in threads])
    left.minorticks_off()
    left.set_ylim(0.6, top * 1.3)
else:
    left.set_ylim(0, top + 0.3)
left.annotate("ideal", (top, top), xytext=(-8, -2), textcoords="offset points", color=MUTED,
              fontsize=8, ha="right", va="top")
right.set_ylim(0, 1.08)
right.set_yticks([0, 0.25, 0.5, 0.75, 1])

fig.tight_layout()
fig.savefig(f"fft_scaled{suffix}.svg", facecolor=SURFACE)
if len(sys.argv) > 2:                       # also a PNG, for a quick look
    fig.savefig(sys.argv[2], facecolor=SURFACE, dpi=80)
