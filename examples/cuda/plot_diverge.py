"""plot_diverge.py -- the divergence figure of Lecture 20: who runs when, in diverge.cu.

    python plot_diverge.py      # writes ../../course_materials/images/cuda_diverge.svg

Each row is one of the 32 threads of a warp, and time runs to the right. Job A
and job B are drawn to scale with their measured times (./diverge). Left:
grouped flags, where a warp's threads all do the same job. Right: alternating
flags, where every warp does job A with its odd threads idle, then job B with
its even threads idle.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, IDLE = "#222", "#666", "#d6dedd", "#fcfcfb", "#e9eceb"
A_MS, B_MS, GROUPED, ALTERNATING = 0.57, 4.33, 2.48, 4.81       # ms, from ./diverge
SCALE = 6.4                                         # ms -> x
WA, WB, LANE = A_MS * SCALE, B_MS * SCALE, 0.9
TOP = 44                                            # y of thread 0

fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 56); ax.axis("off")


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center"):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight)


def warp(x, phases):
    """Draw the 32 threads of a warp as rows. phases: (width, color, which threads work)."""
    for t in range(32):
        y = TOP - (t + 1) * LANE
        px = x
        for width, color, active in phases:
            ax.add_patch(Rectangle((px, y + 0.09), width, LANE - 0.18, facecolor=color if active(t) else IDLE,
                                   edgecolor="none", zorder=3))
            px += width
        if t % 8 == 0 or t == 31:
            text(x - 0.8, y + LANE / 2, str(t), MUTED, 7, "right")
    ax.annotate("", xy=(x + 10, 13.2), xytext=(x, 13.2), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    text(x + 11, 13.2, "time", MUTED, 8)


everyone, even, odd = (lambda t: True), (lambda t: t % 2 == 0), (lambda t: t % 2 == 1)

# ---- left: grouped ---------------------------------------------------------------
XA, XB = 9, 24
text(1, 54, "Grouped: the threads of a warp agree", size=10.5, weight="bold")
text(1, 51.2, "first half of the array does job A, second half job B", MUTED, 8.5)
warp(XA, [(WA, BLUE, everyone)])
text(XA, 47.4, "a warp in the", MUTED, 8)
text(XA, 45.4, "first half: job A", BLUE, 8, weight="bold")
warp(XB, [(WB, TEAL, everyone)])
text(XB, 47.4, "a warp in the", MUTED, 8)
text(XB, 45.4, "second half: job B", TEAL, 8, weight="bold")
text(4.4, TOP - 16 * LANE, "thread", MUTED, 8, "center")
text(1, 8.2, f"all 32 threads work all the time:  {GROUPED:.2f} ms", INK, 9, weight="bold")
text(1, 5.2, f"half the warps take A's time, half take B's:  ({A_MS} + {B_MS}) / 2 = {(A_MS + B_MS) / 2:.2f}", MUTED, 8.5)

# ---- right: alternating ------------------------------------------------------------
X2 = 68
text(X2 - 6, 54, "Alternating: every warp is split", size=10.5, weight="bold")
text(X2 - 6, 51.2, "even elements do job A, odd elements job B", MUTED, 8.5)
warp(X2, [(WA, BLUE, even), (WB, TEAL, odd)])
text(X2, 47.4, "every warp:", MUTED, 8)
text(X2, 45.4, "job A,", BLUE, 8, weight="bold")
text(X2 + WA + 2.4, 45.4, "then job B", TEAL, 8, weight="bold")
text(X2 + WA + WB + 1, TOP - 1.0, "even threads:", MUTED, 7.5)
text(X2 + WA + WB + 1, TOP - 2.8, "A, then idle", BLUE, 7.5)
text(X2 + WA + WB + 1, TOP - 6.0, "odd threads:", MUTED, 7.5)
text(X2 + WA + WB + 1, TOP - 7.8, "idle, then B", TEAL, 7.5)
text(X2 - 6, 8.2, f"half the threads are idle all the time:  {ALTERNATING:.2f} ms", INK, 9, weight="bold")
text(X2 - 6, 5.2, f"every warp takes A's time and then B's:  {A_MS} + {B_MS} = {A_MS + B_MS:.2f}", MUTED, 8.5)
ax.add_patch(Rectangle((X2 - 6, 1.4), 2.2, 1.3, facecolor=IDLE, edgecolor=MUTED, lw=0.6))
text(X2 - 3, 2.05, "idle: the thread waits while the warp runs the other job", MUTED, 8)

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_diverge.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
