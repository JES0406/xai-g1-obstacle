"""One logged Test-ID state under the four looks, with the Grad-CAM (conv2) maps
for braking (vx) and for dodging (vy) and their q_RRA against the box mask.

    python scripts/qrra_example.py              # pair 42 (default)
    python scripts/qrra_example.py --pair 23

Reads results/pairs.npz and results/pairs.csv (from scripts/rerender_pairs.py);
no GPU or simulator needed. Writes results/figures/qrra_example.png.

Pair 42 was chosen as the clearest case among the 44 pairs whose box covers at
least 5 % of the image in every look: largest drop of q_RRA (Grad-CAM conv2,
vy) from the training look to blue boxes. It illustrates; the averages over all
pairs are in results/pairs.csv and the per-set scores in results/q_rra.csv.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import plotstyle  # noqa: E402

VARIANTS = ("id", "box_colour", "floor_tint", "lighting")
NAMES = {"id": "training look", "box_colour": "blue boxes", "floor_tint": "floor tint", "lighting": "lighting"}
METHOD = "gradcam_conv2"
ROWS = (("vx", "braking (vx)"), ("vy", "dodging (vy)"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, default=42)
    parser.add_argument("--out", default=str(REPO / "results/figures/qrra_example.png"))
    args = parser.parse_args()

    saved = np.load(REPO / "results/pairs.npz")
    table = pd.read_csv(REPO / "results/pairs.csv").set_index(["pair", "variant"])
    i = args.pair

    plotstyle.use()
    fig, axes = plt.subplots(1 + len(ROWS), len(VARIANTS), figsize=(1.45 * len(VARIANTS), 1.6 * (1 + len(ROWS))),
                             squeeze=False)
    for v, variant in enumerate(VARIANTS):
        image, mask = saved["images"][i, v], saved["masks"][i, v]
        row = table.loc[(i, variant)]
        ax = axes[0][v]
        ax.imshow(image, interpolation="nearest")
        if (mask >= 0).any():
            ax.contour(mask >= 0, levels=[0.5], colors=["white"], linewidths=0.6)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(NAMES[variant], fontsize=7)
        ax.set_xlabel(f"μvx {row.mu_vx:+.2f}   μvy {row.mu_vy:+.2f}", fontsize=6, labelpad=1)
        for r, (scalar, label) in enumerate(ROWS, start=1):
            ax = axes[r][v]
            plotstyle.overlay(ax, image, saved[f"maps/{variant}/{scalar}/{METHOD}"][i], mask, signed=False)
            q, chance = row[f"q_rra_{scalar}_{METHOD}"], row[f"random_{scalar}"]
            ax.set_xlabel(f"q_RRA {q:.2f}  ({q / chance:.1f}× chance)", fontsize=6, labelpad=1)
            if v == 0:
                ax.set_ylabel(f"Grad-CAM conv2\n{label}", fontsize=6)
    axes[0][0].set_ylabel(f"pair {i} ({saved['kind'][i]})", fontsize=7)
    for ax in axes.flat:
        ax.grid(False)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
