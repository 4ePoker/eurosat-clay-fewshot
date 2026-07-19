"""Pipeline sanity dashboard.

Renders one panel per stage -- raw image, raw pixel histogram, model-input
histogram, input health, embedding health, and a 2D PCA of the embeddings -- so
that an anomaly (e.g. a normalization mismatch) is visible at a glance.

Usage:
    python scripts/06_sanity_dashboard.py            # current pipeline
    python scripts/06_sanity_dashboard.py --compare  # current vs two broken normalizations
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

import config
from src import datasets, diagnostics
from src.clay_backbone import load_frozen_clay, normalize_pixels, embed_batch

VIZ = config.ROOT / "viz"
VIZ.mkdir(exist_ok=True)

# Normalization variants. The first is correct; the others illustrate failures.
VARIANTS = {
    "current":       (config.MEAN_RGB, config.STD_RGB),
    "reflectance":   ([1552., 1355., 1105.], [1888., 1757., 1809.]),  # wrong scale
    "no-normalize":  ([0., 0., 0.], [1., 1., 1.]),                    # raw 0-255
}


def get_batch(per_class=6):
    ds = datasets.load_eurosat(download=False)
    idxs, labels = [], []
    for ci in range(len(ds.classes)):
        got = 0
        for i in range(len(ds)):
            if ds[i][1] == ci:
                idxs.append(i); labels.append(ci); got += 1
            if got == per_class:
                break
    imgs = torch.stack([ds[i][0] for i in idxs]) * 255.0
    return imgs, np.array(labels)


def make_dashboard(model, imgs, labels, mean, std, title, out_path):
    old = (config.MEAN_RGB, config.STD_RGB)
    config.MEAN_RGB, config.STD_RGB = mean, std
    norm = normalize_pixels(imgs)
    emb = embed_batch(model, imgs).numpy()
    config.MEAN_RGB, config.STD_RGB = old

    raw_stats = diagnostics.tensor_stats(imgs)
    in_stats, in_warnings = diagnostics.input_health(norm)
    aniso = diagnostics.anisotropy(emb)
    gap = diagnostics.class_separation(emb, labels)
    xy = PCA(n_components=2).fit_transform(emb - emb.mean(0))

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(f"Pipeline sanity dashboard -- {title}", fontsize=14, weight="bold")

    ax[0, 0].imshow(imgs[0].permute(1, 2, 0).numpy() / 255.0); ax[0, 0].axis("off")
    ax[0, 0].set_title("1) raw image")

    ax[0, 1].hist(imgs.numpy().ravel(), bins=50, color="#7f8c8d")
    ax[0, 1].set_title(f"2) raw pixels\nmin={raw_stats['min']:.0f} max={raw_stats['max']:.0f}")
    ax[0, 1].set_xlabel("pixel value")

    ax[0, 2].hist(norm.numpy().ravel(), bins=50, color="#2980b9")
    for v, c in [(0, "k"), (-1, "g"), (1, "g")]:
        ax[0, 2].axvline(v, color=c, ls="--" if v == 0 else ":", lw=1)
    ax[0, 2].set_xlim(-4, 4)
    ax[0, 2].set_title(f"3) model input (expect ~N(0,1))\nmean={in_stats['mean']:+.2f} std={in_stats['std']:.2f}")
    ax[0, 2].set_xlabel("normalized value")

    ax[1, 0].axis("off")
    txt = ("INPUT HEALTH\n" + "-" * 22 + "\n"
           f"raw pixels: {raw_stats['min']:.0f}..{raw_stats['max']:.0f}\n"
           f"normalized: mean {in_stats['mean']:+.2f}\n            std  {in_stats['std']:.2f}\n\n")
    txt += ("WARNINGS:\n" + "\n".join("  ! " + w for w in in_warnings)) if in_warnings \
        else "WARNINGS:\n  (none -- looks healthy)"
    ax[1, 0].text(0, 1, txt, va="top", ha="left", family="monospace", fontsize=10,
                  color=("#c0392b" if in_warnings else "#27ae60"))

    ax[1, 1].axis("off")
    et = ("EMBEDDING HEALTH\n" + "-" * 22 + "\n"
          f"cosine (raw):      {aniso['cos_raw']:+.2f}\n"
          f"cosine (centered): {aniso['cos_centered']:+.2f}\n"
          f"top PCA variance:  {aniso['top_var'] * 100:.0f}%\n\n"
          f"class separation:  {gap:+.2f}\n  (higher is better)")
    ax[1, 1].text(0, 1, et, va="top", ha="left", family="monospace", fontsize=10)

    cmap = plt.get_cmap("tab10")
    for ci in range(10):
        m = labels == ci
        ax[1, 2].scatter(xy[m, 0], xy[m, 1], color=cmap(ci), s=25, alpha=0.8)
    ax[1, 2].set_title(f"embeddings in 2D (PCA)\nseparation = {gap:+.2f}")
    ax[1, 2].set_xticks([]); ax[1, 2].set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="also render the broken-normalization variants")
    args = ap.parse_args()

    model = load_frozen_clay()
    imgs, labels = get_batch()

    variants = VARIANTS if args.compare else {"current": VARIANTS["current"]}
    for name, (mean, std) in variants.items():
        make_dashboard(model, imgs, labels, mean, std, name,
                       VIZ / f"sanity_{name}.png")


if __name__ == "__main__":
    main()
