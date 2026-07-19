"""From-scratch CNN baseline on the same labeled images as the probe.

Trains SmallCNN on identical (budget, seed) subsets so the comparison is fair,
and saves the accuracies to results_baseline.json.

Usage: python scripts/03_baseline.py
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import config
from src import fewshot
from src.baseline import train_from_scratch


def main():
    d = np.load(config.EMBEDDINGS_NPZ)
    X, y, imgs = d["X"], d["y"], d["imgs"]

    # Same split as the probe (same random_state) so indices line up.
    idx_all = np.arange(len(y))
    idx_pool, idx_test = train_test_split(
        idx_all, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    X_pool, y_pool = X[idx_pool], y[idx_pool]

    def imgs_of(indices):
        return torch.from_numpy(imgs[indices]).float() / 255.0

    imgs_te, y_te = imgs_of(idx_test), y[idx_test]

    results = {}
    for b in config.LABEL_BUDGETS:
        accs = []
        for s in range(config.N_SEEDS):
            _, ytr, sub_idx = fewshot.sample_labeled_subset(X_pool, y_pool, b, s)
            imgs_tr = imgs_of(idx_pool[sub_idx])
            accs.append(train_from_scratch(imgs_tr, ytr, imgs_te, y_te))
            print(f"  budget={b} seed={s} -> {accs[-1]:.3f}")
        results[b] = accs

    out = config.ROOT / "results_baseline.json"
    out.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
