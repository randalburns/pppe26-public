"""plot_model.py -- the diagram of Lecture 20: what you write, and what runs it.

    python plot_model.py        # writes ../../course_materials/images/cuda_model.svg

Left: a grid of blocks, a block of threads, the threads grouped in warps of
32. Right: the device, its streaming multiprocessors (SMs), and the three
places data lives. The numbers are for the RTX 5070 Laptop GPU (./device).
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"

fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 52); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center"):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight)


def arrow(a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3, zorder=5))


# ---- left: what you write -------------------------------------------------------
text(1, 50, "What you write", size=11, weight="bold")
text(1, 46.5, "a grid of blocks:  kernel<<<blocks, 256>>>(...)", MUTED)
for b in range(6):                                  # the grid
    box(1 + b * 7.2, 38, 6.4, 5.6, edge=BLUE if b == 1 else MUTED, face=FILL, lw=2 if b == 1 else 1.2)
    text(4.2 + b * 7.2, 40.8, f"block {b}" if b < 5 else "...", BLUE if b == 1 else MUTED, 8, "center")
ax.plot([8.2, 1], [38, 33.2], color=BLUE, lw=1, zorder=1)
ax.plot([14.6, 44], [38, 33.2], color=BLUE, lw=1, zorder=1)
box(1, 6, 43, 27.2, edge=BLUE, lw=2)                # one block
text(2, 31.2, "one block: 256 threads, in 8 warps of 32", BLUE)
for w in range(8):
    y = 26.6 - w * 2.75
    last = w == 0
    box(8.5, y, 34.5, 2.1, edge=ORANGE if last else GRID, face=SURFACE, lw=1.6 if last else 1)
    for t in range(32):
        box(8.9 + t * 1.06, y + 0.35, 0.8, 1.4, edge="none", face=ORANGE if last else GRID, z=3)
    text(7.8, y + 1.05, f"warp {w}", ORANGE if last else MUTED, 8, "right")
text(1, 3.6, "threadIdx.x = 0 .. 255          blockIdx.x = 1", MUTED, 8)
text(1, 1.4, "a warp runs one instruction at a time, for all 32 of its threads", ORANGE, 8.5)

# ---- right: what runs it -------------------------------------------------------
X = 58
text(X, 50, "What runs it", size=11, weight="bold")
text(X, 46.5, "the device: 36 streaming multiprocessors (SMs)", MUTED)
for s in range(6):
    box(X + s * 8.4, 38, 7.6, 5.6, edge=TEAL if s == 1 else MUTED, face=FILL, lw=2 if s == 1 else 1.2)
    text(X + 3.8 + s * 8.4, 40.8, f"SM {s}" if s < 5 else "... 35", TEAL if s == 1 else MUTED, 8, "center")
ax.plot([X + 8.4, X], [38, 33.2], color=TEAL, lw=1, zorder=1)
ax.plot([X + 16, X + 50], [38, 33.2], color=TEAL, lw=1, zorder=1)
box(X, 13.5, 50, 19.7, edge=TEAL, lw=2)             # one SM
text(X + 1, 31.2, "one SM: runs whole blocks, up to 1536 threads at a time", TEAL)
box(X + 1.5, 23.2, 22.5, 5.6, face=FILL)
text(X + 12.75, 27.0, "registers", size=9, ha="center", weight="bold")
text(X + 12.75, 24.8, "private to a thread", MUTED, 8, "center")
box(X + 26, 23.2, 22.5, 5.6, face=FILL)
text(X + 37.25, 27.0, "shared memory", size=9, ha="center", weight="bold")
text(X + 37.25, 24.8, "one array per block, 48 KB", MUTED, 8, "center")
box(X + 1.5, 15.2, 47, 5.6, face=SURFACE)
text(X + 25, 19.0, "cores: integer and floating-point units", size=9, ha="center")
text(X + 25, 16.8, "each cycle, a scheduler picks warps that are ready", MUTED, 8, "center")
box(X, 4.2, 50, 6.0, edge=MUTED, face=FILL, lw=1.6)
text(X + 25, 8.3, "global memory", size=9, ha="center", weight="bold")
text(X + 25, 6.0, "the device's DRAM, 7.5 GB: every thread of every block", MUTED, 8, "center")
arrow((X + 25, 13.5), (X + 25, 10.2), TEAL)
text(X, 1.4, "cudaMemcpy moves data between the host's memory and global memory", MUTED, 8.5)

arrow((44.6, 22), (X - 0.6, 22), BLUE)              # block -> SM
text(51, 24.6, "a block runs", BLUE, 8, "center")
text(51, 19.6, "on one SM", BLUE, 8, "center")

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_model.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
