"""
core/sam_segmentation.py
========================
==========================================================================
 NEW APPROACH — integrated on 2026-06-10 (SAM-based segmentation prototype)
==========================================================================

WHY THIS FILE EXISTS
--------------------
The original detector lives in `core/pipeline.py` and is UNCHANGED. That
approach builds the burn mask with a single colour rule:

    burn_mask = (A > meanA + 0.8*stdA) & (S > meanS)      # pipeline.py

i.e. "whatever is redder + more saturated than the image average = burn".
On real patient photos this just segments *skin vs background* and flags
red distractors (curtains, clothes, lips) as burns.

THIS MODULE is a NEW, SEPARATE prototype that does NOT replace the old code.
It uses MobileSAM (Segment Anything) to first cut the image into clean
regions, then:
  1. isolates the actual body-part / skin (drops background regions), and
  2. scores burn-likeness ONLY inside that skin (so the white sheet /
     curtains can no longer bias the threshold).

It is kept out of the deployed FastAPI app on purpose (torch + SAM are
heavy). Run it via the diagnostic script, compare against the old output,
and use it as a labelling engine for future training data.

Public API
----------
load_sam(weights="mobile_sam.pt")          -> SAM model (cached)
sam_regions(model, img_bgr)                 -> list[np.ndarray bool masks]
foreground_skin_mask(img_bgr, regions)      -> bool mask of the body part
burn_candidate_mask(img_bgr, skin_mask)     -> bool mask of burn-likely skin
analyse_with_sam(model, img_bgr)            -> dict with all masks + stats
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

# NOTE (new): ultralytics ships MobileSAM; weights auto-download on first use.
_SAM_MODEL = None


# ──────────────────────────────────────────────────────────────────────────
# NEW: load MobileSAM once and cache it
# ──────────────────────────────────────────────────────────────────────────
def load_sam(weights: str = "mobile_sam.pt"):
    """Load (and cache) the MobileSAM model from ultralytics."""
    global _SAM_MODEL
    if _SAM_MODEL is None:
        from ultralytics import SAM          # imported lazily — heavy dep
        _SAM_MODEL = SAM(weights)
    return _SAM_MODEL


# ──────────────────────────────────────────────────────────────────────────
# NEW: run SAM "segment everything" and return clean boolean region masks
# ──────────────────────────────────────────────────────────────────────────
def sam_regions(model, img_bgr: np.ndarray) -> List[np.ndarray]:
    """
    Run SAM in automatic mode and return a list of boolean masks, one per
    region SAM found. These regions have clean, object-aware boundaries
    (unlike the per-pixel colour threshold).
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = model(rgb, verbose=False)
    out: List[np.ndarray] = []
    if not results or results[0].masks is None:
        return out
    h, w = img_bgr.shape[:2]
    for m in results[0].masks.data.cpu().numpy():        # [N, h', w'] floats
        mask = (m > 0.5)
        if mask.shape != (h, w):                         # SAM may rescale
            mask = cv2.resize(mask.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        out.append(mask)
    return out


# ──────────────────────────────────────────────────────────────────────────
# NEW: decide which SAM regions are background vs the actual body part
# ──────────────────────────────────────────────────────────────────────────
def _touches_border_ratio(mask: np.ndarray) -> float:
    """Fraction of the image border pixels covered by this mask.
    Background (sheets, curtains) usually hugs the image edges."""
    h, w = mask.shape
    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    return float(border.mean())


def foreground_skin_mask(img_bgr: np.ndarray,
                         regions: List[np.ndarray]) -> np.ndarray:
    """
    Merge the SAM regions that look like the actual limb / skin and drop
    the background. Heuristics (prototype — not learned):
      • skin tends to sit toward the image centre,
      • background hugs the borders,
      • white hospital sheets are bright + very low saturation,
      • skin has moderate-to-high saturation in skin-hue range.
    """
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[..., 1].astype(float)
    V = hsv[..., 2].astype(float)

    skin = np.zeros((h, w), dtype=bool)
    for m in regions:
        if m.sum() < (h * w) * 0.01:          # ignore tiny specks (<1%)
            continue
        border = _touches_border_ratio(m)
        mean_s = float(S[m].mean())
        mean_v = float(V[m].mean())

        # White sheet: very bright, very low saturation -> background
        is_white_sheet = (mean_v > 170 and mean_s < 45)
        # Edge-dominated huge region -> likely background wall/curtain
        is_border_bg = (border > 0.55)

        if is_white_sheet or is_border_bg:
            continue
        skin |= m

    # If everything got dropped, fall back to the largest central region
    if skin.sum() == 0 and regions:
        regions_sorted = sorted(regions, key=lambda x: x.sum(), reverse=True)
        skin = regions_sorted[0]
    return skin


# ──────────────────────────────────────────────────────────────────────────
# NEW: within the isolated skin, score burn-likeness RELATIVE TO SKIN ONLY
# ──────────────────────────────────────────────────────────────────────────
def burn_candidate_mask(img_bgr: np.ndarray,
                        skin_mask: np.ndarray) -> np.ndarray:
    """
    KEY IMPROVEMENT vs the old code:
    The old threshold computes mean/std over the WHOLE image (skin + sheet),
    so it mostly separates skin from background. Here we compute the colour
    statistics ONLY over the isolated skin, so we instead separate
    *abnormal/burn-looking skin* from *healthy skin* within the same limb.
    """
    if skin_mask.sum() == 0:
        return np.zeros(img_bgr.shape[:2], dtype=bool)

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    A = lab[..., 1].astype(float)             # redness
    S = hsv[..., 1].astype(float)             # saturation

    # Statistics over SKIN ONLY (this is the crucial difference)
    a_vals = A[skin_mask]
    meanA, stdA = float(a_vals.mean()), float(a_vals.std() + 1e-6)

    # Burn-looking skin = noticeably redder than the patient's own skin
    redder = A > (meanA + 1.0 * stdA)
    # also catch raw/pink granulation (high saturation within skin)
    s_vals = S[skin_mask]
    meanS = float(s_vals.mean())
    saturated = S > (meanS + 0.6 * float(s_vals.std() + 1e-6))

    cand = (redder | saturated) & skin_mask
    # clean up speckle
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((3, 3), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE,
                            np.ones((7, 7), np.uint8))
    return cand.astype(bool)


# ──────────────────────────────────────────────────────────────────────────
# NEW: one-call convenience that returns everything for the diagnostic
# ──────────────────────────────────────────────────────────────────────────
def analyse_with_sam(model, img_bgr: np.ndarray) -> dict:
    """Run the full NEW prototype and return masks + coverage stats."""
    regions = sam_regions(model, img_bgr)
    skin = foreground_skin_mask(img_bgr, regions)
    burn = burn_candidate_mask(img_bgr, skin)
    total = img_bgr.shape[0] * img_bgr.shape[1]
    return {
        "n_regions":     len(regions),
        "skin_mask":     skin,
        "burn_mask":     burn,
        "skin_cov_pct":  round(float(skin.sum()) / total * 100, 1),
        "burn_cov_pct":  round(float(burn.sum()) / total * 100, 1),
        # burn as % of the isolated skin (clinically more meaningful than
        # "% of frame" that the old TBSA used)
        "burn_of_skin_pct": round(float(burn.sum()) / max(skin.sum(), 1) * 100, 1),
    }
