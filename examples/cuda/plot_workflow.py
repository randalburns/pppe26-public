"""plot_workflow.py -- the workflow figure of Lecture 20: host to device and back.

    python plot_workflow.py     # writes ../../course_materials/images/cuda_workflow.svg

Top: the host and the device, and the four steps between them, numbered as in the lecture's code. Bottom: the
same steps to scale, for SAXPY on 2^26 floats (./saxpy), against the loop on
one CPU core.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

BLUE, ORANGE, TEAL = "#2a78d6", "#eb6834", "#0f7b6c"
INK, MUTED, GRID, SURFACE, FILL = "#222", "#666", "#d6dedd", "#fcfcfb", "#eef1f0"
TO, KERNEL, FROM, CPU = 46.1, 2.33, 24.3, 24.0      # ms, from ./saxpy at 2^26

fig, ax = plt.subplots(figsize=(11, 6.0), facecolor=SURFACE)
ax.set_xlim(0, 110); ax.set_ylim(0, 60); ax.axis("off")


def box(x, y, w, h, edge=MUTED, face="none", lw=1.2, z=2):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=edge, facecolor=face, lw=lw, zorder=z))


def text(x, y, s, color=INK, size=9, ha="left", weight="normal", va="center"):
    ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, fontweight=weight)


def arrow(a, b, color):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.8, zorder=5))


# ---- top: the two computers ---------------------------------------------------
box(1, 26, 36, 33, edge=BLUE, lw=2)
text(2.5, 56.6, "Host: the CPU and its memory", BLUE, 10.5, weight="bold")
box(3, 46, 32, 7.5, face=FILL)
text(19, 51.1, "your program", size=9, ha="center", weight="bold")
text(19, 48.3, "allocates, copies, launches, waits", MUTED, 8, "center")
box(3, 28, 32, 14, face=FILL)
text(19, 36.2, "host memory", size=9, ha="center", weight="bold")
text(19, 33.4, "float *x, *y", MUTED, 8, "center")

box(73, 26, 36, 33, edge=TEAL, lw=2)
text(74.5, 56.6, "Device: the GPU and its memory", TEAL, 10.5, weight="bold")
box(75, 46, 32, 7.5, face=FILL)
text(91, 51.1, "36 SMs run the kernel", size=9, ha="center", weight="bold")
text(91, 48.3, "one thread for each element", MUTED, 8, "center")
box(75, 28, 32, 14, face=FILL)
text(91, 36.2, "global memory", size=9, ha="center", weight="bold")
text(91, 33.4, "float *dx, *dy", MUTED, 8, "center")
ax.add_patch(FancyArrowPatch((91, 46), (91, 42), arrowstyle="<|-|>", mutation_scale=11, color=TEAL, lw=1.3, zorder=5))
text(92.5, 44, "330 GB/s", TEAL, 8)

arrow((37.4, 50.6), (72.6, 50.6), ORANGE)           # 3: launch
text(55, 52.5, "3  launch the kernel", ORANGE, 9, "center", "bold")
text(55, 48.8, "returns at once; cudaDeviceSynchronize() waits", MUTED, 7.5, "center")
arrow((37.4, 39.6), (72.6, 39.6), MUTED)            # 1: allocate
text(55, 41.5, "1  allocate on the device (cudaMalloc)", INK, 9, "center", "bold")
arrow((37.4, 34.6), (72.6, 34.6), BLUE)             # 2: copy over
text(55, 36.5, "2  copy the input over", BLUE, 9, "center", "bold")
text(55, 32.6, "cudaMemcpy, about 11 GB/s", MUTED, 7.5, "center")
arrow((72.6, 30.2), (37.4, 30.2), TEAL)             # 4: copy back
text(55, 28.3, "4  copy the result back", TEAL, 9, "center", "bold")

# ---- bottom: the same steps, to scale -----------------------------------------
text(1, 22.6, "The same steps to scale: SAXPY on 512 MB", size=10.5, weight="bold")
X0, SCALE = 14, 1.15                                # ms -> x
total = 72.8                                        # as ./saxpy reports it


def bar(y, start, ms, color, label):
    box(X0 + start * SCALE, y, ms * SCALE, 4, edge=SURFACE, face=color, lw=1, z=3)
    if label:
        text(X0 + (start + ms / 2) * SCALE, y + 2, label, "white", 8.5, "center", "bold")


text(X0 - 1.5, 16.5, "GPU", INK, 9, "right", "bold")
bar(14.5, 0, TO, BLUE, f"2  copy over   {TO:.1f} ms")
bar(14.5, TO, KERNEL, ORANGE, "")
bar(14.5, TO + KERNEL, FROM, TEAL, f"4  copy back   {FROM:.1f} ms")
ax.plot([X0 + (TO + KERNEL / 2) * SCALE] * 2, [14.5, 12.2], color=ORANGE, lw=1.2, zorder=4)
text(X0 + (TO + KERNEL / 2) * SCALE, 11, f"3  kernel   {KERNEL:.2f} ms", ORANGE, 8.5, "center", "bold")
text(X0 + total * SCALE + 1, 16.5, f"{total:.1f} ms", INK, 9, weight="bold")

text(X0 - 1.5, 6.5, "one CPU core", INK, 9, "right", "bold")
bar(4.5, 0, CPU, MUTED, f"the loop   {CPU:.1f} ms")
text(X0 + CPU * SCALE + 1, 6.5, f"{CPU:.1f} ms", INK, 9, weight="bold")

ax.plot([X0, X0 + 80 * SCALE], [2.6, 2.6], color=MUTED, lw=1)
for ms in range(0, 81, 20):
    ax.plot([X0 + ms * SCALE] * 2, [2.6, 2.0], color=MUTED, lw=1)
    text(X0 + ms * SCALE, 0.7, f"{ms} ms", MUTED, 8, "center")

fig.tight_layout(pad=0.3)
fig.savefig("../../course_materials/images/cuda_workflow.svg", facecolor=SURFACE)
if len(sys.argv) > 1:                               # also a PNG, for a quick look
    fig.savefig(sys.argv[1], facecolor=SURFACE, dpi=90)
