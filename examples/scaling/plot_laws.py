"""plot_laws.py -- Amdahl's and Gustafson's laws for the same program.

    python plot_laws.py         # writes laws.svg

The program of Lecture 19: 5 ms of serial work and 95 ms of parallel work,
a serial fraction of 0.05. Left: the same problem on n cores (Amdahl).
Middle: n times the parallel work on n cores (Gustafson). Right: the
scaled speedup divided by the cores, where 1 is the limit. No measurements:
the curves are the models.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"     # categorical slots 1 and 2
INK, MUTED, GRID, SURFACE = "#222", "#666", "#e4e4e0", "#fcfcfb"
SERIAL, PARALLEL, TOP = 5.0, 95.0, 64   # ms, ms, cores
s = SERIAL / (SERIAL + PARALLEL)

cores = list(range(1, TOP + 1))
amdahl = [(SERIAL + PARALLEL) / (SERIAL + PARALLEL / n) for n in cores]
scaled = [(SERIAL + PARALLEL * n) / (SERIAL + PARALLEL) for n in cores]     # = s + (1 - s) n

eff_scaled = [y / n for y, n in zip(scaled, cores)]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), facecolor=SURFACE)
TICKS = [1, 8, 16, 32, 48, 64]
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, TOP + 2)
    ax.set_xticks(TICKS)
    ax.set_xlabel("cores", color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def dots(ax, y, color):
    for n in (8, TOP):
        ax.plot([n], [y[n - 1]], "o", color=color, ms=5, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)


def note(ax, text, xy, offset, color=INK, ha="left"):
    ax.annotate(text, xy, xytext=offset, textcoords="offset points", color=color, fontsize=8, ha=ha)


left, mid, right = axes
for ax, y, color, title, ylabel in [(left, amdahl, BLUE, "Strong scaling speedup", "speedup"),
                                    (mid, scaled, ORANGE, "Weak scaling speedup", "scaled speedup")]:
    ax.set_ylim(0, TOP + 2)
    ax.set_yticks(TICKS)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.plot([1, TOP], [1, TOP], color=MUTED, lw=1, zorder=2)
    ax.plot(cores, y, color=color, lw=2, zorder=3)
    dots(ax, y, color)
    ax.set_title(title, color=INK, fontsize=10, loc="left")

note(left, "ideal", (40, 40), (-6, 4), MUTED, "right")
left.axhline(1 / s, color=MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
note(left, f"ceiling 1/{s:.2f} = {1 / s:.0f}", (TOP, 1 / s), (0, 4), MUTED, "right")
note(left, f"{amdahl[7]:.1f}×", (8, amdahl[7]), (5, -12))
note(left, f"{amdahl[-1]:.1f}×", (TOP, amdahl[-1]), (0, -13), ha="right")
note(mid, "ideal", (30, 30), (-6, 4), MUTED, "right")
note(mid, f"{scaled[7]:.2f}×", (8, scaled[7]), (6, -10))
note(mid, f"{scaled[-1]:.1f}×", (TOP, scaled[-1]), (-22, -2), ha="right")

# The scaled speedup divided by the cores: 1 is the limit.
right.set_ylim(0, 1.08)
right.set_yticks([0, 0.25, 0.5, 0.75, 1])
right.set_ylabel("scaled speedup / cores", color=INK, fontsize=9)
right.axhline(1, color=MUTED, lw=1, zorder=2)
right.plot(cores, eff_scaled, color=ORANGE, lw=2, zorder=3)
dots(right, eff_scaled, ORANGE)
note(right, "ideal", (34, 1), (0, 3), MUTED)
note(right, f"{eff_scaled[7]:.3f}", (8, eff_scaled[7]), (0, -13))
note(right, f"{eff_scaled[-1]:.3f}", (TOP, eff_scaled[-1]), (0, -13), ha="right")
right.set_title("Scaled speedup per core", color=INK, fontsize=10, loc="left")

fig.suptitle(f"One program: {SERIAL:.0f} ms serial, {PARALLEL:.0f} ms parallel (serial fraction {s:.2f})",
             color=INK, fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig("laws.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                       # also a PNG, for a quick look
    fig.savefig(f"{sys.argv[1]}/laws.png", facecolor=SURFACE, dpi=80)
