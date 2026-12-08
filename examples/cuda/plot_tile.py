"""plot_tile.py -- the tile figure of Lecture 20: what one block holds at one step of version 3.

    python plot_tile.py         # writes ../../course_materials/images/cuda_tile.svg

One block computes one 32 x 32 tile of C. It walks along a row of tiles in A
and down a column of tiles in B, one pair at a step. The figure stops at one
step: the pair in shared memory is in colour, and the other pairs that add
into the same tile of C are grey. The matrices are drawn 8 tiles on a side;
at N = 4096 they are 128.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"
GREY = "#c9cfce"

T, S = 8, 4.0                   # tiles on a side as drawn, and the size of one
ROW, COL, STEP = 2, 5, 3        # the block's tile of C, and the step shown

fig, ax = plt.subplots(figsize=(11, 7.4), facecolor=SURFACE)
ax.set_xlim(0, 124); ax.set_ylim(0, 87); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center", family=None):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight, family=family, zorder=6)


def arrow(a, b, color, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def matrix(x, y, name):
    """An 8 x 8 grid of tiles with its lower left corner at (x, y)."""
    for k in range(T + 1):
        ax.plot([x, x + T * S], [y + k * S, y + k * S], color=GRID, lw=0.8, zorder=1)
        ax.plot([x + k * S, x + k * S], [y, y + T * S], color=GRID, lw=0.8, zorder=1)
    box(x, y, T * S, T * S, edge=MUTED, lw=1.4)
    text(x, y + T * S + 1.8, name, size=12, weight="bold")


def tile(x, y, r, c, face, edge, label=None, color=INK, lw=1.2, z=3):
    """Tile (r, c) of the matrix at (x, y); row 0 is the top row."""
    tx, ty = x + c * S, y + (T - 1 - r) * S
    box(tx, ty, S, S, edge=edge, face=face, lw=lw, z=z)
    if label is not None:
        text(tx + S / 2, ty + S / 2, label, color, 8.5, "center", "bold")
    return tx, ty


AX, AY = 6, 6                   # A, lower left
CX, CY = 48, 6                  # C, to the right of A
BX, BY = 48, 46                 # B, above C

text(1, 85, "Version 3 at one moment: one block, one tile of C, step 3", size=10.5, weight="bold")
matrix(AX, AY, "A")
matrix(BX, BY, "B")
matrix(CX, CY, "C")

# the pairs: tile k of A's row with tile k of B's column
for k in range(T):
    now = k == STEP
    face, edge, color = (ORANGE, ORANGE, "white") if now else (GREY, MUTED, MUTED)
    tile(AX, AY, ROW, k, face, edge, str(k), color, 2 if now else 1, 4 if now else 3)
    tile(BX, BY, k, COL, face, edge, str(k), color, 2 if now else 1, 4 if now else 3)
cx, cy = tile(CX, CY, ROW, COL, BLUE, BLUE, lw=2, z=4)

# the row of A and the column of B line up with the tile of C
ay = AY + (T - 1 - ROW) * S + S / 2
bx = BX + COL * S + S / 2
ax.plot([AX + T * S, cx], [ay, ay], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.plot([bx, bx], [BY, cy + S], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)

text(AX, AY - 2.4, "one row of tiles in A: the block walks it left to right", MUTED, 8)
text(BX + T * S + 1.5, BY + T * S - 1.5, "one column of tiles in B:", MUTED, 8)
text(BX + T * S + 1.5, BY + T * S - 4.3, "the block walks it top to bottom", MUTED, 8)
text(CX, CY - 2.4, "the block's tile of C: 32 x 32, one element a thread", BLUE, 8, weight="bold")

# what the block holds at this step
PX, PY = 88, 8
box(PX, PY, 34, 26, edge=BLUE, lw=2)
text(PX + 1.4, PY + 24, "the block, at step 3", BLUE, 9.5, weight="bold")
box(PX + 2, PY + 9.4, 30, 12, edge=BLUE, face=FILL, lw=1.4)
text(PX + 17, PY + 19.6, "shared memory", size=8.5, ha="center", weight="bold")
box(PX + 5, PY + 10.6, 7, 7, edge=ORANGE, face=ORANGE, lw=1.4)
text(PX + 8.5, PY + 14.1, "As", "white", 9, "center", "bold")
box(PX + 20, PY + 10.6, 7, 7, edge=ORANGE, face=ORANGE, lw=1.4)
text(PX + 23.5, PY + 14.1, "Bs", "white", 9, "center", "bold")
text(PX + 16, PY + 14.1, "x", MUTED, 10, "center")
box(PX + 2, PY + 1.6, 30, 5.6, edge=ORANGE, face=SURFACE, lw=1.4)
text(PX + 17, PY + 5.4, "registers: sum, one for each thread", size=8, ha="center", weight="bold")
text(PX + 17, PY + 3.2, "holds steps 0 to 2; step 3 adds 32 products", MUTED, 7.5, "center")
arrow((cx + S, cy + S / 2), (PX, PY + 13), BLUE, -0.15)
text(79, 28.5, "run by", BLUE, 8, "center")

# the legend, in the free corner above A
LX, LY = 6, 74
box(LX, LY - 1.5, 3, 3, edge=ORANGE, face=ORANGE)
text(LX + 4.5, LY, "the pair in shared memory now (step 3):", size=8.5, weight="bold")
text(LX + 4.5, LY - 3, "1024 threads copy As and Bs, 4 KB each, then multiply", MUTED, 8)
box(LX, LY - 9.5, 3, 3, edge=MUTED, face=GREY)
text(LX + 4.5, LY - 8, "the other pairs for this tile of C:", size=8.5, weight="bold")
text(LX + 4.5, LY - 11, "0 to 2 are done and gone; 4 to 7 are still in global memory", MUTED, 8)
box(LX, LY - 17.5, 3, 3, edge=BLUE, face=BLUE)
text(LX + 4.5, LY - 16, "the tile of C: written once, after the last step", size=8.5, weight="bold")
text(LX + 4.5, LY - 19, "tile k of A meets tile k of B. The numbers match", MUTED, 8)
text(LX, LY - 24, "Drawn 8 tiles on a side. At N = 4096 there are 128:", MUTED, 8)
text(LX, LY - 26.8, "128 steps for a block, and 16,384 blocks, one for each tile of C", MUTED, 8)

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_tile.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
