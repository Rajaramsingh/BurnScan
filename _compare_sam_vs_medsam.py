"""Throwaway diagnostic: OLD threshold vs SAM vs MedSAM on the sample images.
5-panel per image:
  Input | OLD threshold | SAM skin | MedSAM region | (burn overlays in titles)
MedSAM is prompted with the bounding box of the SAM skin mask.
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

from pipeline import decode_image, extract_features            # OLD
from sam_segmentation import load_sam, analyse_with_sam        # SAM
from medsam_segmentation import load_medsam, analyse_with_medsam  # MedSAM

ASSETS = ROOT / "assests"
OUT = ROOT / "_analysis_out"
OUT.mkdir(exist_ok=True)

imgs = sorted(glob.glob(str(ASSETS / "*.jpeg")) + glob.glob(str(ASSETS / "*.jpg")) + glob.glob(str(ASSETS / "*.png")))
print(f"Found {len(imgs)} images. Loading models…")
sam = load_sam()
med_model, med_proc = load_medsam()
print("SAM + MedSAM ready.\n" + "="*70)


def bbox_of(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return (0, 0, w, h)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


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
    img_bgr = cv2.resize(img_bgr, (512, int(512*img_bgr.shape[0]/img_bgr.shape[1])))
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # OLD
    _, old_mask, _, _ = extract_features(img_bgr)
    old_mask = cv2.resize(old_mask, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    old_cov = float((old_mask > 0).mean())*100

    # SAM
    s = analyse_with_sam(sam, img_bgr)
    # MedSAM prompted with the SAM skin bbox
    box = bbox_of(s['skin_mask'])
    m = analyse_with_medsam(med_model, med_proc, img_bgr, box=box)

    print(f"\n[{idx}] {name}")
    print(f"     OLD threshold burn   : {old_cov:5.1f}% frame")
    print(f"     SAM   skin           : {s['skin_cov_pct']:5.1f}% frame | burn {s['burn_of_skin_pct']:.1f}% of skin")
    print(f"     MedSAM region        : {m['region_cov_pct']:5.1f}% frame | burn {m['burn_of_region_pct']:.1f}% of region")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), dpi=120)
    fig.patch.set_facecolor("#0d0f14")
    ax[0].imshow(rgb); ax[0].set_title("Input", color="#9ca3af", fontsize=10)
    ax[1].imshow(overlay(rgb, old_mask > 0)); ax[1].set_title(f"OLD threshold ({old_cov:.0f}%)", color="#fc8181", fontsize=10)
    ax[2].imshow(overlay(rgb, s['skin_mask'], (60,160,255))); ax[2].set_title(f"SAM skin ({s['skin_cov_pct']:.0f}%)", color="#60a5fa", fontsize=10)
    ax[3].imshow(overlay(rgb, m['region_mask'], (192,132,252))); ax[3].set_title(f"MedSAM region ({m['region_cov_pct']:.0f}%)", color="#c084fc", fontsize=10)
    for a in ax: a.axis("off"); a.set_facecolor("#0d0f14")
    fig.suptitle(name, color="#e8e4dc", fontsize=11)
    plt.tight_layout()
    out_path = OUT / f"medsam_{idx}.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"     saved -> {out_path.name}")

print("\n" + "="*70 + "\nDONE")
