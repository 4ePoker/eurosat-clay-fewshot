"""Frozen Clay v1.5 encoder: turns Sentinel-2 patches into embeddings.

    image (B, 3, H, W)  ->  Clay encoder (frozen)  ->  embedding (B, D)

Only the encoder weights are loaded from the checkpoint; the pretraining-only
components (teacher, decoder, projection heads) are ignored.
"""
from __future__ import annotations
import math
import datetime as dt
import torch

import config


def _pick_device():
    """Use the GPU only if it has enough free memory for the large model, else CPU."""
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 6 * 1024**3:
            return "cuda"
    return "cpu"


DEVICE = _pick_device()


# --- Metadata encoding ------------------------------------------------------
# Time and location are cyclical, so they are encoded with sine/cosine pairs.

def encode_latlon(lat: float, lon: float) -> list[float]:
    lat, lon = math.radians(lat), math.radians(lon)
    return [math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)]


def encode_time(date: dt.datetime) -> list[float]:
    week = date.isocalendar().week / 52 * 2 * math.pi
    hour = date.hour / 24 * 2 * math.pi
    return [math.sin(week), math.cos(week), math.sin(hour), math.cos(hour)]


# --- Model loading ----------------------------------------------------------

def load_frozen_clay():
    """Build the Clay architecture, load the encoder weights, and freeze them."""
    from claymodel.module import ClayMAEModule

    # Build the architecture with random weights (cheap on memory).
    # mask_ratio=0.0 keeps the whole image visible (masking is a pretraining detail).
    model = ClayMAEModule(
        model_size=config.CLAY_MODEL_SIZE,
        metadata_path=str(config.CLAY_METADATA),
        mask_ratio=0.0,
        shuffle=False,
    )

    # Load only the encoder weights, memory-mapped to avoid pulling the full
    # 5 GB checkpoint (optimizer state, teacher, etc.) into RAM at once.
    ckpt = torch.load(str(config.CLAY_CKPT), map_location="cpu",
                      mmap=True, weights_only=False)
    full_sd = ckpt["state_dict"]
    enc_keys = [k for k in model.state_dict() if k.startswith("model.encoder.")]
    enc_sd = {k: full_sd[k] for k in enc_keys if k in full_sd}
    model.load_state_dict(enc_sd, strict=False)
    del ckpt, full_sd

    missing = [k for k in enc_keys if k not in enc_sd]
    if missing:
        raise RuntimeError(f"{len(missing)} encoder weights missing, e.g. {missing[:3]}")

    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


# --- Embedding extraction ---------------------------------------------------

def normalize_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Per-band standardization: (x - mean) / std, using config.MEAN_RGB / STD_RGB."""
    mean = torch.tensor(config.MEAN_RGB, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(config.STD_RGB, dtype=torch.float32).view(1, 3, 1, 1)
    return (pixels.float() - mean) / std


@torch.no_grad()
def embed_batch(model, pixels: torch.Tensor, pooling: str = "mean") -> torch.Tensor:
    """Encode a batch of images into embeddings.

    Args:
        model:   frozen Clay model from load_frozen_clay().
        pixels:  (B, 3, H, W) Sentinel-2 RGB in [0, 255].
        pooling: "mean" (average of patch tokens, Clay's default) or "cls" (class token).

    Returns:
        (B, D) embeddings on the CPU.
    """
    B = pixels.shape[0]
    px = normalize_pixels(pixels).to(DEVICE)

    time = encode_time(dt.datetime(config.NOMINAL_YEAR, config.NOMINAL_MONTH,
                                   config.NOMINAL_DAY, config.NOMINAL_HOUR))
    latlon = encode_latlon(config.NOMINAL_LAT, config.NOMINAL_LON)

    datacube = {
        "pixels": px,
        "time":   torch.tensor(time, dtype=torch.float32).repeat(B, 1).to(DEVICE),
        "latlon": torch.tensor(latlon, dtype=torch.float32).repeat(B, 1).to(DEVICE),
        "waves":  torch.tensor(config.WAVES_RGB, dtype=torch.float32).to(DEVICE),
        "gsd":    torch.tensor(config.GSD, dtype=torch.float32).to(DEVICE),
    }

    patch_tokens, *_ = model.model.encoder(datacube)   # (B, 1 + L, D)
    if pooling == "cls":
        emb = patch_tokens[:, 0, :]
    else:
        emb = patch_tokens[:, 1:, :].mean(dim=1)
    return emb.cpu()
