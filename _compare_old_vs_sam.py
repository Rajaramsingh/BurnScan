"""Throwaway diagnostic: OLD colour-threshold vs NEW SAM-based prototype.
Renders, for each sample image, a 4-panel comparison:
  input | OLD threshold mask | NEW SAM skin isolation | NEW burn-in-skin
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

# OLD approach (unchanged file)
from pipeline import decode_image, extract_features
# NEW approach (this prototype)
from sam_segmentation import load_sam, analyse_with_sam

ASSETS = ROOT / "assests"
OUT = ROOT / "_analysis_out"
OUT.mkdir(exist_ok=True)

imgs = sorted(glob.glob(str(ASSETS / "*.jpeg")) + glob.glob(str(ASSETS / "*.jpg")) + glob.glob(str(ASSETS / "*.png")))
print(f"Found {len(imgs)} images. Loading MobileSAM…")
sam = load_sam()
print("SAM ready.\n" + "="*70)


def overlay(rgb, mask, colour=(255, 0, 0), alpha=0.5):
    out = rgb.copy()
    col = np.zeros_like(out); col[..., 0], col[..., 1], col[..., 2] = colour
    m = mask.astype(bool)
    out[m] = (out[m]*(1-alpha) + col[m]*alpha).astype(np.uint8)
    return out


for idx, path in enumerate(imgs, 1):
    name = os.path.basename(path)
    raw = open(path, "rb").read()
    img_bgr = decode_image(raw)
    # work at a moderate size for speed/quality
    img_bgr = cv2.resize(img_bgr, (512, int(512*img_bgr.shape[0]/img_bgr.shape[1])))
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # OLD: per-pixel colour threshold (replicated from pipeline.extract_features)
    _, old_mask, _, _ = extract_features(img_bgr)
    old_mask = cv2.resize(old_mask, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    old_cov = float((old_mask > 0).mean())*100

    # NEW: SAM prototype
    res = analyse_with_sam(sam, img_bgr)

    print(f"\n[{idx}] {name}")
    print(f"     OLD threshold 'burn'      : {old_cov:5.1f}% of frame")
    print(f"     NEW SAM regions found     : {res['n_regions']}")
    print(f"     NEW skin (body part)      : {res['skin_cov_pct']:5.1f}% of frame")
    print(f"     NEW burn within skin      : {res['burn_of_skin_pct']:5.1f}% of skin")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), dpi=120)
    fig.patch.set_facecolor("#0d0f14")
    ax[0].imshow(rgb); ax[0].set_title("Input", color="#9ca3af", fontsize=10)
    ax[1].imshow(overlay(rgb, old_mask > 0)); ax[1].set_title(f"OLD threshold ({old_cov:.0f}% frame)", color="#fc8181", fontsize=10)
    ax[2].imshow(overlay(rgb, res['skin_mask'], (60,160,255))); ax[2].set_title(f"NEW: skin isolated ({res['skin_cov_pct']:.0f}%)", color="#60a5fa", fontsize=10)
    ax[3].imshow(overlay(rgb, res['burn_mask'])); ax[3].set_title(f"NEW: burn-in-skin ({res['burn_of_skin_pct']:.0f}% of skin)", color="#4ade80", fontsize=10)
    for a in ax: a.axis("off"); a.set_facecolor("#0d0f14")
    fig.suptitle(name, color="#e8e4dc", fontsize=11)
    plt.tight_layout()
    out_path = OUT / f"compare_{idx}.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"     saved -> {out_path.name}")

print("\n" + "="*70 + "\nDONE")
