"""Compare four methods on the same labels.

    1. Clay + linear probe                 (trains a linear layer)
    2. Clay + nearest-centroid (centered)  (no training, standardized features)
    3. Clay + nearest-centroid (raw)       (no training, no standardization)
    4. CNN from scratch                    (baseline)

Reuses the probe and baseline results already computed (same split and seeds)
and evaluates the nearest-centroid variants on the fly. Writes viz/method_comparison.png.

Usage: python scripts/07_compare_methods.py
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt

import config
from src import datasets, fewshot


def load_json(name):
    return {int(k): v for k, v in json.loads((config.ROOT / name).read_text()).items()}


def main():
    d = np.load(config.EMBEDDINGS_NPZ)
    X, y = d["X"], d["y"]
    X_pool, X_test, y_pool, y_test = datasets.make_split(X, y)

    methods = {
        "Clay + linear probe": load_json("results_fewshot.json"),
        "Clay + nearest-centroid (centered)": fewshot.run_curve(
            lambda a, b, c, e: fewshot.train_nearest_centroid(a, b, c, e, standardize=True),
            X_pool, y_pool, X_test, y_test),
        "Clay + nearest-centroid (raw)": fewshot.run_curve(
            lambda a, b, c, e: fewshot.train_nearest_centroid(a, b, c, e, standardize=False),
            X_pool, y_pool, X_test, y_test),
        "CNN from scratch": load_json("results_baseline.json"),
    }

    styles = {
        "Clay + linear probe": ("o", "-"),
        "Clay + nearest-centroid (centered)": ("^", "-"),
        "Clay + nearest-centroid (raw)": ("v", "--"),
        "CNN from scratch": ("s", "-"),
    }
    budgets = config.LABEL_BUDGETS

    plt.figure(figsize=(9, 6))
    print(f"{'method':<40}" + "".join(f"{b:>8}" for b in budgets))
    for name, res in methods.items():
        m = [np.mean(res[b]) for b in budgets]
        sd = [np.std(res[b]) for b in budgets]
        mk, ls = styles[name]
        plt.errorbar(budgets, m, yerr=sd, marker=mk, ls=ls, capsize=4, label=name)
        print(f"{name:<40}" + "".join(f"{v:>8.3f}" for v in m))
    plt.axhline(0.1, color="gray", ls=":", lw=1, label="chance (10%)")
    plt.xscale("log"); plt.xticks(budgets, [str(b) for b in budgets]); plt.ylim(0, 1)
    plt.xlabel("number of labels"); plt.ylabel("test accuracy")
    plt.title("Linear probe vs. nearest-centroid vs. from scratch")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    out = config.ROOT / "viz" / "method_comparison.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
