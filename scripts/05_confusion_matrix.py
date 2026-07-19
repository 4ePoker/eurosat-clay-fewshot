"""Confusion matrix for the linear probe.

Trains the probe on the full training pool (not few-shot) to show where the
embedding space itself confuses classes, and writes viz/confusion_matrix.png.

Usage: python scripts/05_confusion_matrix.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

import config
from src import datasets

CLASS_NAMES = ["AnnualCrop", "Forest", "HerbVeget", "Highway", "Industrial",
               "Pasture", "PermCrop", "Residential", "River", "SeaLake"]


def main():
    d = np.load(config.EMBEDDINGS_NPZ)
    X, y = d["X"], d["y"]
    X_pool, X_test, y_pool, y_test = datasets.make_split(X, y)

    scaler = StandardScaler().fit(X_pool)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X_pool), y_pool)
    pred = clf.predict(scaler.transform(X_test))
    acc = (pred == y_test).mean()
    print(f"Probe accuracy (full pool, {len(X_pool)} train): {acc:.3f}")

    cm = confusion_matrix(y_test, pred, normalize="true")

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix -- linear probe (accuracy {acc:.2f})")
    for i in range(10):
        for j in range(10):
            if cm[i, j] > 0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=7)
    fig.colorbar(im, label="fraction of true class")
    fig.tight_layout()
    out = config.ROOT / "viz" / "confusion_matrix.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
