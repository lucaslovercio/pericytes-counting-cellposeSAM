"""
seg_utils.py — Functions shared by 02_train.py and segment.py: model building and loading,
image/annotation reading, sliding-window inference (MONAI) and Dice/IoU.
"""
import sys
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
from monai.inferers import sliding_window_inference
from PIL import Image

COLOR_CHANNEL = {"red": 0, "green": 1, "blue": 2}
IMG_EXTS = {".png", ".tif", ".tiff"}


def pick_device(name: str):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch: str, encoder: str, weights, in_channels: int, decoder_kwargs=None):
    """decoder_kwargs: architecture-specific decoder arguments, passed as-is to the smp model
    (e.g. decoder_pyramid_channels and decoder_segmentation_channels for FPN)."""
    model_cls = getattr(smp, arch)
    return model_cls(encoder_name=encoder, encoder_weights=weights, in_channels=in_channels, classes=1,
                     **(decoder_kwargs or {}))


def load_model(path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], cfg["encoder"], None, cfg.get("in_channels", 1), cfg.get("decoder_kwargs"))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg


def load_rgb8(path: Path) -> np.ndarray:
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        sys.exit(f"{path.name}: image is not 8-bit (mode {img.mode}).")
    return np.array(img.convert("RGB"))


def annotation_to_binary(path: Path, channel: int, thr: int = 127) -> np.ndarray:
    rgb = np.array(Image.open(path).convert("RGB"))
    others = [c for c in range(3) if c != channel]
    return ((rgb[..., channel] > thr) & (rgb[..., others[0]] <= thr)
            & (rgb[..., others[1]] <= thr)).astype(np.uint8)


@torch.no_grad()
def predict_prob(model, img: np.ndarray, tile: int, overlap: float, batch: int, device, tta: bool):
    # img: (H, W, C) uint8 with channels already selected -> (1, C, H, W) on CPU
    x = torch.from_numpy(np.ascontiguousarray(img)).float().div(255.0).permute(2, 0, 1)[None]

    def predictor(t):
        return torch.sigmoid(model(t))

    def swi(t):
        # Tiles are processed on `device`; the full mosaic is accumulated on CPU
        # so that large images do not fill up GPU memory.
        return sliding_window_inference(
            t, roi_size=(tile, tile), sw_batch_size=batch, predictor=predictor,
            overlap=overlap, mode="gaussian", padding_mode="reflect",
            sw_device=device, device=torch.device("cpu"),
        )

    if not tta:
        prob = swi(x)
    else:
        flips = [[], [2], [3], [2, 3]]  # none, vertical, horizontal, both
        prob = sum(torch.flip(swi(torch.flip(x, f)), f) if f else swi(x) for f in flips) / len(flips)
    return prob[0, 0].numpy()


def dice_iou(seg: np.ndarray, gt: np.ndarray):
    tp = np.count_nonzero(seg & gt)
    fp = np.count_nonzero(seg & (1 - gt))
    fn = np.count_nonzero((1 - seg) & gt)
    eps = 1e-7
    return (2 * tp + eps) / (2 * tp + fp + fn + eps), (tp + eps) / (tp + fp + fn + eps)
