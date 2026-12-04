"""Success rate against the number of boxes, Test-ID, the three OOD looks and
the walker alone (95 % Wilson intervals).

    python scripts/success_by_density.py

Reads results/metrics_by_density.csv; writes results/figures/success_by_density.png.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import plotstyle  # noqa: E402

SETS = (("test_id", "Test-ID"), ("test_ood_box_colour", "blue boxes"),
        ("test_ood_floor_tint", "floor tint"), ("test_ood_lighting", "lighting"))


def main():
    d = pd.read_csv(REPO / "results/metrics_by_density.csv")
    plotstyle.use()
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    series = [(s, name, plotstyle.SERIES[k], plotstyle.MARKERS[k], "-") for k, (s, name) in enumerate(SETS)]
    series.append(("baseline_walker", "walker only", plotstyle.MUTED, "o", "--"))
    for k, (s, name, colour, marker, style) in enumerate(series):
        r = d[(d.set == s) & (d.boxes > 0)].sort_values("boxes")
        x = r.boxes + (k - 2) * 0.35          # small offset so the intervals do not overlap
        y, lo, hi = 100 * r.success, 100 * r.success_lo, 100 * r.success_hi
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=colour, marker=marker, ms=5, lw=2, ls=style,
                    elinewidth=1, capsize=2, label=name)
    ax.set_xticks([10, 20, 30])
    ax.set_xlabel("boxes in the field")
    ax.set_ylabel("success (%)")
    ax.set_ylim(-3, 103)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, handlelength=2.2)
    fig.savefig(REPO / "results/figures/success_by_density.png")
    print("saved results/figures/success_by_density.png")


if __name__ == "__main__":
    main()
