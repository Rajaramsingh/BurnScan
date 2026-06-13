"""
core/medsam_segmentation.py
===========================
==========================================================================
 NEW APPROACH #2 — integrated on 2026-06-13 (MedSAM prototype)
==========================================================================

WHAT THIS IS
------------
A SECOND, SEPARATE alternative to compare against:
    • the OLD colour-threshold detector  (core/pipeline.py)        — unchanged
    • the NEW SAM prototype              (core/sam_segmentation.py) — unchanged

MedSAM = SAM that has been fine-tuned on a large collection of MEDICAL
images. Architecture is the same SAM ViT-B; the difference is the training
data. We load it through HuggingFace `transformers` (SamModel/SamProcessor)
using the public checkpoint `flaviagiammarino/medsam-vit-base`.

IMPORTANT (honest note):
MedSAM is **prompt-based** — it segments the structure inside a bounding
box you give it. It is NOT a "burn detector"; like SAM it has no concept of
"burn". Here we prompt it with the body-part box (taken from the SAM skin
mask) so it segments the limb/region, then we reuse the SAME burn-in-skin
heuristic to estimate the burn — exactly mirroring the SAM pipeline so the
comparison is fair.

Kept OUT of the deployed app (heavy: torch + transformers + checkpoint).

Public API
----------
load_medsam()                                  -> (model, processor)
medsam_region(model, processor, img_bgr, box)  -> bool mask inside box
analyse_with_medsam(model, processor, img_bgr, box=None) -> dict
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

# Reuse the burn-in-skin heuristic from the SAM module so both pipelines
# estimate the burn the SAME way (fair comparison).
from sam_segmentation import burn_candidate_mask  # noqa: E402

_MED_MODEL = None
_MED_PROC = None
_MODEL_ID = "flaviagiammarino/medsam-vit-base"


# ──────────────────────────────────────────────────────────────────────────
# NEW: load MedSAM (transformers) once and cache
# ──────────────────────────────────────────────────────────────────────────
def load_medsam():
    """Load + cache MedSAM via HuggingFace transformers."""
    global _MED_MODEL, _MED_PROC
    if _MED_MODEL is None:
        import torch  # noqa: F401
        from transformers import SamModel, SamProcessor
        _MED_MODEL = SamModel.from_pretrained(_MODEL_ID).eval()
        _MED_PROC = SamProcessor.from_pretrained(_MODEL_ID)
    return _MED_MODEL, _MED_PROC


# ──────────────────────────────────────────────────────────────────────────
# NEW: run MedSAM with a bounding-box prompt -> boolean mask
# ──────────────────────────────────────────────────────────────────────────
def medsam_region(model, processor, img_bgr: np.ndarray,
                  box: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Segment the structure inside `box` = (x0, y0, x1, y1).
    Returns a boolean mask at the image's resolution.
    """
    import torch
    from PIL import Image

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    h, w = img_bgr.shape[:2]

    inputs = processor(pil, input_boxes=[[list(box)]], return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    mask = masks[0][0, 0].numpy().astype(bool)
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


# ──────────────────────────────────────────────────────────────────────────
# NEW: full prototype — region (MedSAM) + burn-in-skin (shared heuristic)
# ──────────────────────────────────────────────────────────────────────────
def analyse_with_medsam(model, processor, img_bgr: np.ndarray,
                        box: Optional[Tuple[int, int, int, int]] = None) -> dict:
    """
    If no box is given, prompt with (almost) the whole image so MedSAM
    segments the dominant foreground structure (the limb/skin).
    """
    h, w = img_bgr.shape[:2]
    if box is None:
        m = int(0.03 * min(h, w))           # small margin from the edges
        box = (m, m, w - m, h - m)

    region = medsam_region(model, processor, img_bgr, box)
    burn = burn_candidate_mask(img_bgr, region)
    total = h * w
    return {
        "region_mask": region,
        "burn_mask":   burn,
        "region_cov_pct": round(float(region.sum()) / total * 100, 1),
        "burn_cov_pct":   round(float(burn.sum()) / total * 100, 1),
        "burn_of_region_pct": round(float(burn.sum()) / max(region.sum(), 1) * 100, 1),
    }
