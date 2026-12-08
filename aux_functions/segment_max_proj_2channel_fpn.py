#!/usr/bin/env python3
"""
segment.py — Segment a full image with a model trained by 02_train.py, using
overlapping sliding-window inference (MONAI).

The input image is 8-bit RGB; the same channels used for training are selected.
Tile size, channels, architecture, encoder and threshold are read from the checkpoint,
so usually only IMAGE, MODEL and OUTPUT need to be set.

Usage: edit the CONFIGURATION block below and run `python segment.py`.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .seg_utils_fpn import COLOR_CHANNEL, load_model, load_rgb8, pick_device, predict_prob

# =============================================================================
# CONFIGURATION — edit these values
# =============================================================================
IMAGE   = ""   # 8-bit RGB image
MODEL   = ""    # checkpoint from 02_train.py
OUTPUT  = ""            # binary PNG (0 = background, 255 = structure)

TILE_SIZE = None        # None = use the training tile size (from the checkpoint)
OVERLAP = 0.1           # overlap fraction between tiles, 0-0.9
THRESHOLD = None        # None = use the checkpoint threshold (0.5)
BATCH_SIZE = 8          # tiles processed at once
TTA = False             # test-time augmentation with flips (slower, a bit more robust)
SAVE_PROB = False       # also save the probability map as <OUTPUT>_prob.png
GT = None               # annotation path to compute Dice/IoU (e.g. for the test set), or None
ANN_COLOR = "blue"      # annotation color of GT: "red", "green" or "blue"
DEVICE = "auto"         # "auto", "cuda", "mps" or "cpu"
# =============================================================================


def resolve_path(p) -> Path:
    """Relative paths in CONFIGURATION are relative to this script's folder, not the working directory."""
    p = Path(p)
    return p if p.is_absolute() else Path(__file__).resolve().parent / p


def _segment(rgb, model_path, tile_size=None, overlap=0.1, threshold=None, batch_size=8, tta=False, device_name="auto"):
    """Core inference, shared by segment_rgb() and main(). rgb: 8-bit RGB array (H, W, 3).
    Returns (seg, prob, info) where seg is the binary (0/1, uint8) segmentation."""
    device = pick_device(device_name)
    model, cfg = load_model(resolve_path(model_path), device)
    tile = tile_size or cfg["tile_size"]
    thr = threshold if threshold is not None else cfg.get("threshold", 0.5)
    if tile % 32 != 0:
        sys.exit("TILE_SIZE must be a multiple of 32.")
    if not 0 <= overlap < 1:
        sys.exit("OVERLAP must be in [0, 1).")

    channels = cfg.get("channels", [0])
    img = rgb[..., channels]
    info = (f"channels {''.join('RGB'[c] for c in channels)} | tile {tile} | overlap {overlap} | "
            f"threshold {thr} | {device}{' | TTA' if tta else ''}")

    prob = predict_prob(model, img, tile, overlap, batch_size, device, tta)
    seg = (prob > thr).astype(np.uint8)
    return seg, prob, info


def segment_rgb(rgb, model_path, tile_size=None, overlap=0.1, threshold=None, batch_size=8, tta=False, device_name="auto"):
    """Segments an 8-bit RGB array (H, W, 3) with a model trained by 02_train.py.
    Returns seg: binary array (0/1, uint8) - same tile/channel/threshold logic as main()."""
    seg, _, _ = _segment(rgb, model_path, tile_size, overlap, threshold, batch_size, tta, device_name)
    return seg


def main():
    output = resolve_path(OUTPUT)
    rgb = load_rgb8(resolve_path(IMAGE))

    seg, prob, info = _segment(rgb, MODEL, TILE_SIZE, OVERLAP, THRESHOLD, BATCH_SIZE, TTA, DEVICE)
    print(f"Image {rgb.shape[1]}x{rgb.shape[0]} | {info}")

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(seg * 255).save(output)
    print(f"Segmentation saved to {output} ({100 * seg.mean():.1f}% positive)")

    if SAVE_PROB:
        prob_path = output.with_name(output.stem + "_prob.png")
        Image.fromarray(np.round(prob * 255).astype(np.uint8)).save(prob_path)
        print(f"Probability map saved to {prob_path}")

if __name__ == "__main__":
    main()
