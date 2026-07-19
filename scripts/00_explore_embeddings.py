"""Explore the embedding space: sample images and a 2D projection by class.

Extracts embeddings for a balanced subset, then writes:
    viz/sample_classes.png   -- one example image per class
    viz/embeddings_2d.png     -- t-SNE of the embeddings, colored by class
    viz/subset_embeddings.npz -- cached subset (reused by fiftyone_explore.py)

Usage: python scripts/00_explore_embeddings.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

import config
from src import datasets
from src.clay_backbone import load_frozen_clay, embed_batch

N_PER_CLASS = 20
VIZ = config.ROOT / "viz"
VIZ.mkdir(exist_ok=True)


def pick_balanced(ds, n_per_class):
    idxs, labels = [], []
    for ci in range(len(ds.classes)):
        got = 0
        for i in range(len(ds)):
            if ds[i][1] == ci:
                idxs.append(i); labels.append(ci); got += 1
            if got == n_per_class:
                break
    return idxs, np.array(labels)


def plot_sample_grid(ds, idxs, labels):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for ax, ci in zip(axes.ravel(), range(len(ds.classes))):
        k = next(j for j, l in enumerate(labels) if l == ci)
        ax.imshow(ds[idxs[k]][0].permute(1, 2, 0).numpy())
        ax.set_title(ds.classes[ci], fontsize=9)
        ax.axis("off")
    fig.suptitle("EuroSAT RGB (64x64) -- one example per class")
    fig.tight_layout()
    fig.savefig(VIZ / "sample_classes.png", dpi=130)


def plot_embeddings_2d(emb, labels, classes):
    xy = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab10")
    for ci, name in enumerate(classes):
        m = labels == ci
        ax.scatter(xy[m, 0], xy[m, 1], color=cmap(ci), label=name, s=40, alpha=0.8)
    ax.set_title("Clay embeddings projected to 2D (t-SNE)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(VIZ / "embeddings_2d.png", dpi=130)


def main():
    ds = datasets.load_eurosat(download=False)
    idxs, labels = pick_balanced(ds, N_PER_CLASS)
    print(f"Subset: {len(idxs)} images ({N_PER_CLASS}/class)")

    plot_sample_grid(ds, idxs, labels)

    print("Loading Clay and extracting embeddings...")
    model = load_frozen_clay()
    imgs = torch.stack([ds[i][0] for i in idxs]) * 255.0
    embs = []
    for s in range(0, len(imgs), 25):
        embs.append(embed_batch(model, imgs[s:s + 25]).numpy())
        print(f"  {min(s + 25, len(imgs))}/{len(imgs)}")
    emb = np.concatenate(embs)

    np.savez(VIZ / "subset_embeddings.npz", emb=emb, labels=labels, idxs=np.array(idxs))
    plot_embeddings_2d(emb, labels, ds.classes)
    print(f"Saved figures to {VIZ}/")


if __name__ == "__main__":
    main()
