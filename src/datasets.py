"""EuroSAT loading and train/test splitting.

EuroSAT: 27,000 RGB patches (64x64), 10 land-use classes. The torchvision RGB
version downloads automatically. For multispectral (13-band) inputs, swap in a
dataset that reads the GeoTIFF version; the rest of the pipeline is unchanged.
"""
from __future__ import annotations
import numpy as np
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

import config


def load_eurosat(download: bool = True):
    """Return the EuroSAT RGB dataset (images in [0, 1], integer labels 0..9)."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return torchvision.datasets.EuroSAT(
        root=str(config.DATA_DIR), download=download, transform=T.ToTensor()
    )


def iter_image_batches(ds, batch_size: int = 64):
    """Yield (images, labels) in dataset order (no shuffling).

    Images are rescaled from ToTensor's [0, 1] back to a [0, 255] range.
    """
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    for imgs, labels in loader:
        yield imgs * 255.0, labels


def make_split(X: np.ndarray, y: np.ndarray):
    """Stratified, seeded split into a training pool and a fixed test set.

    Returns X_pool, X_test, y_pool, y_test. The test set is never used for
    training so that label-efficiency is measured honestly.
    """
    from sklearn.model_selection import train_test_split
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
