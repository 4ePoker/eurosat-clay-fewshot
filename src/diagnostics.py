"""Pipeline health checks.

ML bugs rarely raise an exception; they degrade silently. These helpers expose
the intermediate state (input distribution, embedding geometry, class
separation) so problems become visible rather than hiding in a slightly lower
accuracy number.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


def tensor_stats(x: torch.Tensor) -> dict:
    """Min / max / mean / std of a tensor."""
    x = x.float()
    return dict(min=x.min().item(), max=x.max().item(),
                mean=x.mean().item(), std=x.std().item())


def input_health(norm_input: torch.Tensor) -> tuple[dict, list[str]]:
    """Flag model inputs that are far from the expected ~zero-mean, unit-variance.

    A pretrained backbone expects standardized input. A mean far from 0, a std
    far from 1, or a collapsed range indicates a normalization mismatch.
    """
    s = tensor_stats(norm_input)
    warnings = []
    if abs(s["mean"]) > 0.5:
        warnings.append(f"mean={s['mean']:+.2f} (far from 0 -> suspicious normalization)")
    if not (0.5 < s["std"] < 2.0):
        warnings.append(f"std={s['std']:.2f} (far from 1)")
    if (s["max"] - s["min"]) < 1.0:
        warnings.append(f"range={s['max']-s['min']:.2f} (tiny -> nearly constant input)")
    return s, warnings


def anisotropy(emb) -> dict:
    """Measure embedding anisotropy.

    cos_raw near 1 with cos_centered near 0 indicates anisotropy (common in
    transformers, fixed by centering). top_var is the share of variance in the
    first principal direction.
    """
    emb = torch.as_tensor(emb).float()

    def mean_pair_cos(x):
        xn = F.normalize(x, dim=1)
        sim = (xn @ xn.T).numpy()
        iu = np.triu_indices(len(x), k=1)
        return float(sim[iu].mean())

    raw = mean_pair_cos(emb)
    centered = mean_pair_cos(emb - emb.mean(0, keepdim=True))
    Xc = (emb - emb.mean(0, keepdim=True)).numpy()
    _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    top_var = float((sv**2 / (sv**2).sum())[0])
    return dict(cos_raw=raw, cos_centered=centered, top_var=top_var)


def class_separation(emb, labels) -> float:
    """Mean intra-class minus inter-class cosine similarity (after centering).

    Higher means classes are better separated; near 0 means the model does not
    distinguish them, so nothing downstream will work.
    """
    emb = torch.as_tensor(emb).float()
    embn = F.normalize(emb - emb.mean(0, keepdim=True), dim=1)
    sim = (embn @ embn.T).numpy()
    labels = np.asarray(labels)
    intra, inter = [], []
    for a in range(len(labels)):
        for b in range(a + 1, len(labels)):
            (intra if labels[a] == labels[b] else inter).append(sim[a, b])
    return float(np.mean(intra) - np.mean(inter))
