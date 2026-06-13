"""Throwaway diagnostic: run the current pipeline on the sample burn images
and dump (a) the raw burn mask, (b) the overlay grid, and (c) coverage stats.
"""
import sys, glob, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "core"))

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import decode_image, extract_features, run_pipeline, classify_burn, make_grid_figure, fig_to_bytes

ASSETS = ROOT / "assests"
OUT = ROOT / "_analysis_out"
OUT.mkdir(exist_ok=True)

imgs = sorted(glob.glob(str(ASSETS / "*.jpeg")) + glob.glob(str(ASSETS / "*.jpg")) + glob.glob(str(ASSETS / "*.png")))
print(f"Found {len(imgs)} images\n" + "="*70)

for idx, path in enumerate(imgs, 1):
    name = os.path.basename(path)
    raw = open(path, "rb").read()
    img_bgr = decode_image(raw)

    rgb, burn_mask, depth, texture = extract_features(img_bgr)
    rgb_p, burn_r, depth_r, texture_r = run_pipeline(img_bgr, k=10)
    result = classify_burn(burn_r, depth_r, texture_r)

    # mask coverage on full 256x256
    mask_cov = float((burn_mask > 0).mean()) * 100
    block_cov = float((burn_r > 0).mean()) * 100

    print(f"\n[{idx}] {name}")
    print(f"     burn-mask pixel coverage : {mask_cov:5.1f}% of image")
    print(f"     burned blocks (k=10)     : {block_cov:5.1f}% of grid")
    print(f"     degree      : {result['degree']}")
    print(f"     confidence  : {result['confidence']}")
    print(f"     tbsa_pct    : {result['tbsa_pct']}")

    # Save a side-by-side: original RGB | raw burn mask | overlay
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=130)
    fig.patch.set_facecolor("#0d0f14")
    axes[0].imshow(rgb); axes[0].set_title("Input (resized 256)", color="#9ca3af", fontsize=10)
    axes[1].imshow(burn_mask, cmap="gray"); axes[1].set_title(f"Detected burn mask ({mask_cov:.1f}%)", color="#9ca3af", fontsize=10)
    # overlay mask in red on rgb
    overlay = rgb.copy()
    red = np.zeros_like(overlay); red[..., 0] = 255
    m = burn_mask > 0
    overlay[m] = (0.5*overlay[m] + 0.5*red[m]).astype(np.uint8)
    axes[2].imshow(overlay); axes[2].set_title("Mask over image (red = burn)", color="#9ca3af", fontsize=10)
    for ax in axes: ax.axis("off"); ax.set_facecolor("#0d0f14")
    fig.suptitle(f"{name}  →  {result['degree']}  (cov {block_cov:.0f}%)", color="#e8e4dc", fontsize=11)
    plt.tight_layout()
    out_path = OUT / f"diag_{idx}.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"     saved -> {out_path.name}")

print("\n" + "="*70 + "\nDONE")
 