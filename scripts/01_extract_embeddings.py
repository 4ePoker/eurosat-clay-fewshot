"""Precompute Clay embeddings for a balanced EuroSAT subset.

Runs the frozen encoder once and caches the embeddings, labels and images to an
.npz file. Downstream few-shot experiments then run in seconds. Images are kept
so the from-scratch baseline can train on the exact same examples.

Usage: python scripts/01_extract_embeddings.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

import config
from src import datasets
from src.clay_backbone import load_frozen_clay, embed_batch


def pick_balanced(ds, n_per_class):
    """Return indices for n_per_class images of each class, or all if None."""
    if n_per_class is None:
        return list(range(len(ds)))
    idxs = []
    for ci in range(len(ds.classes)):
        got = 0
        for i in range(len(ds)):
            if ds[i][1] == ci:
                idxs.append(i); got += 1
            if got == n_per_class:
                break
    return idxs


def main():
    print("Loading Clay...")
    model = load_frozen_clay()

    print("Loading EuroSAT...")
    ds = datasets.load_eurosat(download=True)
    idxs = pick_balanced(ds, config.SUBSET_PER_CLASS)
    print(f"Subset: {len(idxs)} images")

    X, y, imgs = [], [], []
    t0 = time.time()
    batch = 25
    for s in range(0, len(idxs), batch):
        batch_idx = idxs[s:s + batch]
        imgs_batch = torch.stack([ds[i][0] for i in batch_idx]) * 255.0
        X.append(embed_batch(model, imgs_batch).numpy())
        y.append(np.array([ds[i][1] for i in batch_idx]))
        imgs.append(imgs_batch.clamp(0, 255).to(torch.uint8).numpy())
        done = min(s + batch, len(idxs))
        print(f"  {done}/{len(idxs)}  ({done / (time.time() - t0):.1f} img/s)")

    np.savez_compressed(
        config.EMBEDDINGS_NPZ,
        X=np.concatenate(X), y=np.concatenate(y),
        imgs=np.concatenate(imgs), idxs=np.array(idxs),
    )
    print(f"Saved {config.EMBEDDINGS_NPZ} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
