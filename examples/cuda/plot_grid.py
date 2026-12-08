"""plot_grid.py -- the grid figure of Lecture 20: SAXPY's grid, blocks and threads.

    python plot_grid.py         # writes ../../course_materials/images/cuda_grid.svg

SAXPY on n = 1000 elements with 256 threads in a block: a grid of 4 blocks,
one block opened to show its threads, and the array underneath. One thread is
followed from its indices to its element; the last block overshoots the array.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"
N, THREADS, BLOCKS = 1000, 256, 4
B, T = 2, 5                                         # the thread the figure follows
I = B * THREADS + T

fig, ax = plt.subplots(figsize=(11, 5.4), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 54); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2, hatch=None):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z, hatch=hatch))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center", family=None):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight, family=family)


X0, W = 5, 100                                      # the grid and the array share one x scale
BW = W / BLOCKS                                     # width of a block: 256 elements

# ---- the grid ------------------------------------------------------------------
text(X0, 52, "The grid:  saxpy<<<4, 256>>>(a, dx, dy, 1000)", size=10.5, weight="bold")
text(X0 + W, 52, "blocks = (1000 + 255) / 256 = 4", MUTED, 9, "right")
for b in range(BLOCKS):
    on = b == B
    box(X0 + b * BW + 0.4, 42.5, BW - 0.8, 6, edge=BLUE if on else MUTED, face=FILL, lw=2 if on else 1.2)
    text(X0 + (b + 0.5) * BW, 46.4, f"block {b}", BLUE if on else INK, 9, "center", "bold")
    text(X0 + (b + 0.5) * BW, 44.1, f"blockIdx.x = {b}", BLUE if on else MUTED, 8, "center")

# ---- one block, opened -----------------------------------------------------------
ax.plot([X0 + B * BW + 0.4, X0], [42.5, 37.6], color=BLUE, lw=1, zorder=1)
ax.plot([X0 + (B + 1) * BW - 0.4, X0 + W], [42.5, 37.6], color=BLUE, lw=1, zorder=1)
box(X0, 26.4, W, 11.2, edge=BLUE, lw=2)
text(X0 + 1.2, 35.6, "block 2: blockDim.x = 256 threads, each running the same kernel", BLUE, 9)
shown = list(range(0, 10)) + [None] + list(range(250, 256))
cw = (W - 3) / len(shown)
for k, t in enumerate(shown):
    x = X0 + 1.5 + k * cw
    if t is None:
        text(x + cw / 2, 30.6, "...", MUTED, 11, "center")
        continue
    on = t == T
    box(x + 0.25, 28.2, cw - 0.5, 4.8, edge=ORANGE if on else MUTED, face=ORANGE if on else SURFACE, lw=1.6 if on else 1)
    text(x + cw / 2, 30.6, str(t), "white" if on else MUTED, 8.5, "center", "bold" if on else "normal")
text(X0 + 1.5, 24.6, "threadIdx.x", MUTED, 8)

# ---- the thread's arithmetic ------------------------------------------------------
tx = X0 + 1.5 + (shown.index(T) + 0.5) * cw
ex = X0 + I / (BLOCKS * THREADS) * W
ax.annotate("", xy=(ex, 12.6), xytext=(tx, 28.0),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.6, mutation_scale=13), zorder=6)
text(58, 21.6, "i = blockIdx.x * blockDim.x + threadIdx.x", ORANGE, 9.5, "left", "bold", family="monospace")
text(58, 18.6, f"  = {B} * {THREADS} + {T} = {I}", ORANGE, 9.5, "left", "bold", family="monospace")

# ---- the array ---------------------------------------------------------------------
nx = X0 + N / (BLOCKS * THREADS) * W                # where the array ends
for b in range(BLOCKS):
    box(X0 + b * BW, 8, BW, 4.4, edge=MUTED, face=FILL, lw=1)
    text(X0 + (b + 0.5) * BW, 10.2, f"y[{b * THREADS}] .. y[{min((b + 1) * THREADS, N) - 1}]", MUTED, 8, "center")
    text(X0 + b * BW, 6.6, str(b * THREADS), MUTED, 8, "center")
box(nx, 8, X0 + W - nx, 4.4, edge=ORANGE, face=SURFACE, lw=1.2, z=3, hatch="////")
box(ex - 0.25, 8, 0.5, 4.4, edge="none", face=ORANGE, z=4)
text(ex, 4.2, f"y[{I}]", ORANGE, 8.5, "center", "bold")
ax.plot([ex, ex], [8, 5.2], color=ORANGE, lw=1, zorder=4)
text(X0, 14.2, "The array: n = 1000 elements", size=10.5, weight="bold")
text(nx, 6.6, "n = 1000", INK, 8, "right")
text(X0 + W, 3.4, "threads 1000 .. 1023 have no element:   if (i < n)   keeps them out", ORANGE, 8.5, "right")
ax.plot([nx + 1.1, nx + 1.1], [8, 4.4], color=ORANGE, lw=1, zorder=4)

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_grid.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
