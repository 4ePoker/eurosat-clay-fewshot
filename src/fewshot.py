"""Lightweight classifiers over frozen embeddings.

Two few-shot strategies:
    - linear probe:      a logistic regression trained on the embeddings
    - nearest-centroid:  no training; each class is the mean of its embeddings

Both keep the Clay backbone frozen and use only the labeled budget provided.
"""
from __future__ import annotations
import numpy as np

import config


def sample_labeled_subset(X_pool, y_pool, budget: int, seed: int):
    """Draw a stratified labeled subset of `budget` examples from the pool.

    Returns (X_train, y_train, indices). The indices let other methods (e.g. the
    from-scratch baseline) train on exactly the same labeled images.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y_pool)
    per_class = max(1, budget // len(classes))
    idx = []
    for c in classes:
        cand = np.where(y_pool == c)[0]
        idx += list(rng.choice(cand, size=min(per_class, len(cand)), replace=False))
    idx = np.array(idx)[:budget]
    return X_pool[idx], y_pool[idx], idx


def train_linear_probe(Xtr, ytr, X_test, y_test) -> float:
    """Train a logistic regression on the embeddings; return test accuracy.

    StandardScaler centers and scales the features, which also removes the
    embedding anisotropy that would otherwise bias distance-based methods.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)
    return clf.score(scaler.transform(X_test), y_test)


def train_nearest_centroid(Xtr, ytr, X_test, y_test, standardize=True) -> float:
    """Classify by nearest class mean in embedding space (no trained weights).

    With standardize=True the embeddings are centered and scaled first; with
    standardize=False the raw (anisotropic) embeddings are used, which is a
    useful illustration of how much the centering step matters here.
    """
    from sklearn.neighbors import NearestCentroid
    from sklearn.preprocessing import StandardScaler
    if standardize:
        scaler = StandardScaler().fit(Xtr)
        Xtr, X_test = scaler.transform(Xtr), scaler.transform(X_test)
    clf = NearestCentroid().fit(Xtr, ytr)
    return clf.score(X_test, y_test)


def run_curve(eval_fn, X_pool, y_pool, X_test, y_test):
    """Evaluate a method across all label budgets and seeds.

    eval_fn(X_train, y_train, X_test, y_test) -> accuracy. Every method sees the
    same labeled subset per (budget, seed), so results are directly comparable.
    """
    results = {}
    for b in config.LABEL_BUDGETS:
        accs = []
        for s in range(config.N_SEEDS):
            Xtr, ytr, _ = sample_labeled_subset(X_pool, y_pool, b, s)
            accs.append(eval_fn(Xtr, ytr, X_test, y_test))
        results[b] = accs
    return results


def run_fewshot_curve(X_pool, y_pool, X_test, y_test):
    """Few-shot linear-probe accuracy for each budget, repeated over seeds."""
    return run_curve(train_linear_probe, X_pool, y_pool, X_test, y_test)
