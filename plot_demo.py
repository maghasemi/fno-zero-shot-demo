"""Draw one unseen flow at both grid sizes:  python plot_demo.py [out/library_seed1.npz]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

path = Path(sys.argv[1] if len(sys.argv) > 1 else "out/library_seed1.npz")
d = np.load(path)

# Show the most typical flow, not the best one.
e32, e128 = d["error32"], d["error128"]
k = int(np.argmin(np.abs(e32 - e32.mean()) + np.abs(e128 - e128.mean())))
top = float(np.percentile(np.abs(d["solver128"][k]), 99.7))

BG, INK, SOFT = "#0b1020", "#eef2fb", "#9aa6c0"
swirl = LinearSegmentedColormap.from_list("swirl", ["#a8f0ff", "#22a7d8", "#123a63", BG, "#6b2f1c", "#f0812f", "#ffe0a8"])
mistake = LinearSegmentedColormap.from_list("mistake", [BG, "#6b2f1c", "#f0812f", "#ffe0a8"])

fig, axes = plt.subplots(2, 4, figsize=(13, 7.3), facecolor=BG)
fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.03, wspace=0.05, hspace=0.07)
for row, (n, label) in enumerate([(32, "trained on this"), (128, "never seen")]):
    now, solver, fno = (d[f"{part}{n}"][k] for part in ("now", "solver", "fno"))
    for ax, field in zip(axes[row], (now, solver, fno, np.abs(fno - solver))):
        last = ax is axes[row][3]
        ax.imshow(field, cmap=mistake if last else swirl, vmin=0 if last else -top, vmax=top,
                  origin="lower", interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color("#26304a")
    axes[row][3].text(0.04, 0.05, f"error {100 * d[f'error{n}'][k]:.1f} %", transform=axes[row][3].transAxes, color=INK, fontsize=13)
    box = axes[row][0].get_position()
    y = (box.y0 + box.y1) / 2
    fig.text(0.05, y + 0.012, f"{n} × {n}", color=INK, fontsize=15, ha="center", weight="bold")
    fig.text(0.05, y - 0.025, label, color=SOFT, fontsize=10.5, ha="center")
for ax, title in zip(axes[0], ("Now", "1 second later: solver", "1 second later: FNO", "Difference, same scale")):
    ax.set_title(title, color=INK, fontsize=14, pad=10)

target = path.with_suffix(".png")
fig.savefig(target, dpi=130, facecolor=BG)
print(f"Saved {target} (flow {k})")
