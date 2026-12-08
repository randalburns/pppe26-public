"""plot_regtile.py -- the figure for versions 4 and 5 of Lecture 20: the pattern inside one block.

    python plot_regtile.py      # writes ../../course_materials/images/cuda_regtile.svg

One block at one step k of its inner loop. Its tile of C is cut into one piece
for each thread: a column of 8 elements in version 4, an 8 x 8 square in
version 5. One thread is picked out, with the elements of As and Bs it loads
at this k. As and Bs are 8 deep; that depth is drawn wider than to scale.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"
BAND = "#f8d9cb"                # the column k of As and the row k of Bs

SIDE, DEEP, K = 40.0, 8.0, 5    # the tile of C as drawn, the depth of As and Bs as drawn, the k shown

fig, ax = plt.subplots(figsize=(11.6, 7.0), facecolor=SURFACE)
ax.set_xlim(0, 124); ax.set_ylim(0, 75); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center", family=None, rot=0):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight, family=family,
            rotation=rot, zorder=6)


def panel(px, title, n, pw, ph, row, col, facts):
    """One block. Its tile of C is n x n elements; a thread's piece is pw wide and ph high."""
    e = SIDE / n                                    # one element of C, as drawn
    ax0, cx0, y0 = px + 2, px + 2 + DEEP + 3, 9     # As, C, and their bottom edge
    by0 = y0 + SIDE + 3                             # Bs sits above C
    text(px, 71, title, size=10.5, weight="bold")

    # the tile of C, cut into the threads' pieces
    for c in range(0, n + 1, pw):
        ax.plot([cx0 + c * e, cx0 + c * e], [y0, y0 + SIDE], color=GRID, lw=0.6, zorder=1)
    for r in range(0, n + 1, ph):
        ax.plot([cx0, cx0 + SIDE], [y0 + r * e, y0 + r * e], color=GRID, lw=0.6, zorder=1)
    box(cx0, y0, SIDE, SIDE, edge=BLUE, lw=1.8)
    text(cx0 + SIDE, y0 - 2, f"the block's tile of C: {n} x {n}", BLUE, 8.5, "right", "bold")

    # As and Bs, with the column and the row for this k
    k = DEEP / 8
    box(ax0, y0, DEEP, SIDE, edge=MUTED, face=FILL, lw=1.4)
    box(ax0 + K * k, y0, k, SIDE, edge="none", face=BAND, z=3)
    text(ax0 + DEEP / 2, y0 - 2, "As", size=9.5, ha="center", weight="bold")
    text(ax0 + K * k + k / 2, y0 + SIDE + 1.3, "k", ORANGE, 8.5, "center", "bold")
    box(cx0, by0, SIDE, DEEP, edge=MUTED, face=FILL, lw=1.4)
    box(cx0, by0 + DEEP - (K + 1) * k, SIDE, k, edge="none", face=BAND, z=3)
    text(cx0 + SIDE + 1.2, by0 + DEEP / 2, "Bs", size=9.5, weight="bold")
    text(cx0 - 1.3, by0 + DEEP - (K + 1) * k + k / 2, "k", ORANGE, 8.5, "center", "bold")
    text(ax0, by0 + DEEP / 2 + 1.4, "shared", MUTED, 7.5)
    text(ax0, by0 + DEEP / 2 - 1.4, "memory", MUTED, 7.5)

    # one thread: its piece of C, and what it loads at this k
    x, y = cx0 + col * pw * e, y0 + SIDE - (row + 1) * ph * e
    w, h = pw * e, ph * e
    box(x, y, w, h, edge=BLUE, face=BLUE, lw=1.2, z=4)
    box(ax0 + K * k, y, k, h, edge=ORANGE, face=ORANGE, lw=1.2, z=4)
    box(x, by0 + DEEP - (K + 1) * k, w, k, edge=ORANGE, face=ORANGE, lw=1.2, z=4)
    ax.plot([ax0 + (K + 1) * k, x], [y + h / 2, y + h / 2], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=3)
    ax.plot([x + w / 2, x + w / 2], [by0 + DEEP - (K + 1) * k, y + h], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=3)

    for i, (color, s) in enumerate(facts):
        text(px, 66.5 - i * 2.7, s, color, 8.5, weight="bold" if color != MUTED else "normal")


panel(2, "Version 4: a thread computes a column of 8", 64, 1, 8, 3, 40,
      [(MUTED, "512 threads in the block, 64 columns by 8 rows of pieces"),
       (BLUE, "one thread's piece of C: 8 elements, in 8 registers")])
panel(64, "Version 5: a thread computes an 8 x 8 square", 128, 8, 8, 5, 10,
      [(MUTED, "256 threads in the block, 16 by 16 pieces"),
       (BLUE, "one thread's piece of C: 64 elements, in 64 registers")])

# under each panel: the loads and the work at one k
for px, loads, work in [(2, "at this k it loads 8 of As and 1 of Bs", "9 loads, 8 multiply-adds"),
                        (64, "at this k it loads 8 of As and 8 of Bs", "16 loads, 64 multiply-adds")]:
    box(px, 2.2, 2.4, 2.4, edge=ORANGE, face=ORANGE)
    text(px + 3.6, 3.4, loads + ":", ORANGE, 8.5, weight="bold")
    text(px + 37.5, 3.4, work, INK, 8.5, weight="bold")
text(2, 0.4, "Version 3, for comparison: 2 loads for each multiply-add.   As and Bs are 8 deep; the depth is drawn wider than to scale",
     MUTED, 8)

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_regtile.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
