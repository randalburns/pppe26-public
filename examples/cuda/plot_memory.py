"""plot_memory.py -- the memory figure of Lecture 20: registers, shared memory, global memory.

    python plot_memory.py       # writes ../../course_materials/images/cuda_memory.svg

Two blocks, on two SMs. Every thread has its own registers. Each block has one
shared memory, which only its own threads reach. Global memory is the device's
DRAM, which every thread reaches, through two caches: L1 in each SM and L2 for
the whole device. The sizes are for the RTX 5070 Laptop GPU. The L1 size is
from NVIDIA's RTX Blackwell architecture whitepaper: 128 KB of "L1/Shared
Memory" in each SM. The whitepaper does not list this chip's L2; the runtime
says 20 MB of it can be reserved. The latencies are published measurements
on desktop cards (arXiv 2507.10789 for the RTX 5080, 2501.12084 for the RTX
4090), not measurements of this laptop.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"

fig, ax = plt.subplots(figsize=(11, 7.2), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 72); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z, ls=ls))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center", family=None):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight, family=family)


def link(a, b, color, lw=1.2, ls="-"):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=1)


def sm(x, name, label):
    """One SM: a block (threads with registers, over shared memory) and the SM's L1 cache."""
    box(x, 30, 48, 36.4, edge=TEAL, lw=1.6, ls=(0, (5, 3)))
    text(x + 1.2, 64.6, label, TEAL, 8.5)
    box(x + 2, 40, 44, 22.4, edge=BLUE, lw=2)
    text(x + 3.2, 60.5, name, BLUE, 9.5, weight="bold")
    shown = [0, 1, 2, 3, None, 1023]
    for k, t in enumerate(shown):
        tx = x + 4 + k * 7
        if t is None:
            text(tx + 2.9, 53.6, "...", MUTED, 12, "center")
            continue
        box(tx, 49.4, 5.8, 9.4, edge=MUTED, face=SURFACE)
        text(tx + 2.9, 57.4, f"thread {t}" if t < 1000 else f"thr. {t}", INK, 7, "center")
        box(tx + 0.6, 50.2, 4.6, 5.4, edge=ORANGE, face=FILL, lw=1.4)
        text(tx + 2.9, 53.9, "regs", ORANGE, 7.5, "center", "bold")
        text(tx + 2.9, 51.6, "row, sum", MUTED, 6.5, "center", family="monospace")
        link((tx + 2.9, 49.4), (tx + 2.9, 47.2), BLUE)
    box(x + 4, 41.8, 40.8, 5.4, edge=BLUE, face=FILL, lw=1.4)
    text(x + 24.4, 45.5, "shared memory", size=9, ha="center", weight="bold")
    text(x + 24.4, 43.3, "__shared__ float As[32][32], Bs[32][32];", MUTED, 7.5, "center", family="monospace")
    text(x + 44.2, 45.5, "about 30 cycles", BLUE, 8, "right", "bold")
    link((x + 24.4, 40), (x + 24.4, 37.2), MUTED, 1.6)
    box(x + 2, 32, 44, 5.2, edge=TEAL, face=SURFACE, lw=1.4)
    text(x + 24, 35.6, "L1 cache", TEAL, 9, "center", "bold")
    text(x + 24, 33.4, "global memory this SM read lately; 128 KB, less its shared memory", MUTED, 7.5, "center")
    text(x + 45.4, 35.6, "30 to 40 cycles", TEAL, 8, "right", "bold")
    link((x + 24.4, 32), (x + 24.4, 26.6), MUTED, 1.6)


text(1, 70, "Where data lives, and who can reach it", size=10.5, weight="bold")
text(109, 70, "cycles: the wait for one load (published, for RTX 5080 and 4090)", MUTED, 8, "right")
sm(3, "block 0", "SM 3")
sm(59, "block 1", "SM 7  (a block's SM is the hardware's choice)")

# a thread cannot reach another block's shared memory
link((48, 44.5), (62.6, 44.5), ORANGE, 1.4, (0, (3, 2)))
text(55, 47.6, "no path", ORANGE, 8, "center", "bold")
text(55, 41.6, "between blocks", ORANGE, 7.5, "center")
ax.plot([54.2, 55.8], [43.7, 45.3], color=ORANGE, lw=1.8, zorder=4)
ax.plot([54.2, 55.8], [45.3, 43.7], color=ORANGE, lw=1.8, zorder=4)

# L2 cache, then the DRAM
box(3, 21, 104, 5.6, edge=TEAL, face=SURFACE, lw=1.6)
text(55, 24.8, "L2 cache: one for the device, shared by all 36 SMs", TEAL, 9.5, "center", "bold")
text(55, 22.4, "global memory any SM read lately; at least 20 MB", MUTED, 7.5, "center")
text(106, 24.8, "about 360 cycles", TEAL, 8, "right", "bold")
link((55, 21), (55, 17.6), MUTED, 1.6)
box(3, 10.4, 104, 7.2, edge=MUTED, face=FILL, lw=1.8)
text(55, 15.2, "global memory: the device's DRAM", size=9.5, ha="center", weight="bold")
text(106, 15.2, "about 880 cycles", INK, 8, "right", "bold")
text(55, 12.4, "cudaMalloc(&dA, ...);  cudaMalloc(&dB, ...);  cudaMalloc(&dC, ...);        A[row*N + k]      C[row*N + col]",
     MUTED, 7.5, "center", family="monospace")

# the levels, in a line
for x, color, head, sub in [(3, ORANGE, "registers: one thread", "65,536 for a block; 0 cycles"),
                            (29, BLUE, "shared memory: one block", "48 KB; you copy data in and out"),
                            (57, TEAL, "L1 and L2 caches: automatic", "L1: 128 KB an SM, split with shared"),
                            (85, INK, "global memory: everyone", "7.5 GB; 330 GB/s for the device")]:
    text(x, 6.2, head, color, 8.5, weight="bold")
    text(x, 3.6, sub, MUTED, 7.5)

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_memory.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
