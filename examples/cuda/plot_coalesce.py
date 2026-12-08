"""plot_coalesce.py -- the coalescing figure of Lecture 20: what one warp reads.

    python plot_coalesce.py     # writes ../../course_materials/images/cuda_coalesce.svg

One warp at one step k of the inner loop, in the first two kernels of
matmul.cu. A warp is drawn with 8 threads; it has 32. Left: threadIdx.x picks
the row, so the warp's reads of A are a whole row apart. Right: threadIdx.x
picks the column, so its reads of B are neighbours in memory.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"
CELLS, C, WARP = 14, 1.55, 8                        # cells on a side, cell size, threads drawn
K, R0, C0 = 9, 3, 4                                 # the step k, and the warp's first row / column

fig, ax = plt.subplots(figsize=(11, 5.4), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 54); ax.axis("off")


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center", family=None):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight, family=family)


def matrix(x, y, name, cells, color):
    """A CELLS x CELLS matrix with its top-left corner at (x, y); `cells` are (row, col) to mark."""
    for r in range(CELLS):
        for c in range(CELLS):
            on = (r, c) in cells
            ax.add_patch(Rectangle((x + c * C, y - (r + 1) * C), C, C, facecolor=color if on else SURFACE,
                                   edgecolor=GRID, lw=0.6, zorder=3 if on else 2))
    ax.add_patch(Rectangle((x, y - CELLS * C), CELLS * C, CELLS * C, facecolor="none", edgecolor=MUTED, lw=1.2, zorder=4))
    text(x + CELLS * C / 2, y + 1.6, name, INK, 10, "center", "bold")


def panel(x, title, code, a_cells, b_cells, a_note, b_note, verdict, vcolor):
    text(x, 52, title, size=10.5, weight="bold")
    text(x, 49, code, MUTED, 8, family="monospace")
    ax_, bx = x + 1, x + 27
    matrix(ax_, 43.5, "A", a_cells, BLUE)
    matrix(bx, 43.5, "B", b_cells, TEAL)
    text(ax_ + K * C + C / 2, 44.3, "k", MUTED, 8, "center")
    text(bx - 0.9, 43.5 - K * C - C / 2, "k", MUTED, 8, "right")
    for i, line in enumerate(a_note):
        text(ax_, 19.2 - i * 2.3, line, BLUE, 8.5, weight="bold" if i == 0 else "normal")
    for i, line in enumerate(b_note):
        text(bx, 19.2 - i * 2.3, line, TEAL, 8.5, weight="bold" if i == 0 else "normal")
    text(x, 8.4, verdict[0], vcolor, 9.5, weight="bold")
    text(x, 5.6, verdict[1], MUTED, 8.5)


panel(2, "1 naive: threadIdx.x picks the row", "sum += A[row*N + k] * B[k*N + col];   row = r, r+1, r+2, ...",
      {(R0 + t, K) for t in range(WARP)}, {(K, C0)},
      ["A: one element from each row", "32 reads, each N floats apart"],
      ["B: the same element for all", "1 read"],
      ("A's reads are scattered: 195 GFLOP/s", "the warp waits for 32 separate pieces of memory at every step"), ORANGE)
panel(58, "2 coalesced: threadIdx.x picks the column", "sum += A[row*N + k] * B[k*N + col];   col = c, c+1, c+2, ...",
      {(R0, K)}, {(K, C0 + t) for t in range(WARP)},
      ["A: the same element for all", "1 read"],
      ["B: neighbours in one row", "32 floats side by side: 128 bytes"],
      ("B's reads are one piece of memory: 1,244 GFLOP/s", "the hardware fetches neighbouring addresses together: a coalesced read"), TEAL)
ax.plot([54.5, 54.5], [3, 53], color=GRID, lw=1)
text(55, 1.4, "one warp, at one step k of its loop. Drawn with 8 threads; a warp has 32", MUTED, 8, "center")

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_coalesce.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
