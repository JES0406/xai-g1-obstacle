"""What the two test-time interventions do to the image, on one logged Test-ID
state re-rendered under the OOD looks: training look, OOD look, the pixels the
rule changes, and the image the policy receives.

    python scripts/intervention_examples.py            # pair 42 (default)

Reads results/pairs.npz and configs/colour_reference.json; writes
results/figures/intervention_examples.png. No GPU or simulator needed.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import rgb_to_hsv

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import plotstyle  # noqa: E402
from scenarios import SATURATION_MIN, VALUE_MIN, VARIANTS, canonical_hue, floor_normalise, floor_pixels  # noqa: E402

ROWS = (("box_colour", "blue boxes", "recoloured"), ("floor_tint", "floor tint", "floor normalised"))


def saturated(image):
    hsv = rgb_to_hsv(image.astype(np.float64) / 255)
    return (hsv[..., 1] > SATURATION_MIN) & (hsv[..., 2] > VALUE_MIN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, default=42)
    parser.add_argument("--out", default=str(REPO / "results/figures/intervention_examples.png"))
    args = parser.parse_args()
    saved = np.load(REPO / "results/pairs.npz")
    reference = json.loads((REPO / "configs/colour_reference.json").read_text())["floor_mean_rgb"]
    i = args.pair
    training = saved["images"][i, VARIANTS.index("id")]

    plotstyle.use()
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(5.8, 1.55 * len(ROWS) + 0.3), squeeze=False)
    titles = ("training look", "OOD look", "pixels changed", "what the policy sees")
    for r, (variant, look, name) in enumerate(ROWS):
        image = saved["images"][i, VARIANTS.index(variant)]
        if variant == "box_colour":
            sel, out = saturated(image), canonical_hue(image)
        else:
            sel, out = floor_pixels(image), floor_normalise(image, reference)
        grey = np.repeat(image.mean(-1, keepdims=True), 3, -1).astype(np.uint8) // 2
        changed = np.where(sel[..., None], np.array([235, 104, 52], np.uint8), grey)   # changed pixels in orange
        for c, img in enumerate((training, image, changed, out)):
            ax = axes[r][c]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if r == 0:
                ax.set_title(titles[c], fontsize=7)
        axes[r][0].set_ylabel(f"{look}\n({name})", fontsize=6.5)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
