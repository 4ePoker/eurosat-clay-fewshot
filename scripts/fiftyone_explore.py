"""Interactive embedding exploration with FiftyOne.

Loads the subset embeddings from scripts/00_explore_embeddings.py, builds a
FiftyOne dataset with the real image paths, computes a 2D visualization, and
launches the app. Drag over a cluster of points to see the corresponding images.

Usage: python scripts/fiftyone_explore.py    (then open http://localhost:5151)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import fiftyone as fo
import fiftyone.brain as fob

import config
from src import datasets


def main():
    d = np.load(config.ROOT / "viz" / "subset_embeddings.npz")
    emb, labels, idxs = d["emb"], d["labels"], d["idxs"]

    ds = datasets.load_eurosat(download=False)
    samples = []
    for k, i in enumerate(idxs):
        sample = fo.Sample(filepath=ds.samples[int(i)][0])
        sample["ground_truth"] = fo.Classification(label=ds.classes[int(labels[k])])
        samples.append(sample)

    dataset = fo.Dataset("eurosat_clay", overwrite=True)
    dataset.add_samples(samples)
    fob.compute_visualization(dataset, embeddings=emb, method="tsne", brain_key="clay_tsne")

    session = fo.launch_app(dataset)
    session.wait()


if __name__ == "__main__":
    main()
