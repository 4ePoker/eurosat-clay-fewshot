"""Few-shot linear probe on the frozen Clay embeddings.

Trains a logistic regression on 10 / 50 / 200 labels (averaged over seeds) and
saves the accuracies to results_fewshot.json.

Usage: python scripts/02_fewshot_probe.py
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

import config
from src import datasets, fewshot


def main():
    d = np.load(config.EMBEDDINGS_NPZ)
    X, y = d["X"], d["y"]

    X_pool, X_test, y_pool, y_test = datasets.make_split(X, y)
    print(f"pool={X_pool.shape[0]}  test={X_test.shape[0]}")

    results = fewshot.run_fewshot_curve(X_pool, y_pool, X_test, y_test)
    for b in config.LABEL_BUDGETS:
        acc = np.array(results[b])
        print(f"  {b:>4} labels -> accuracy {acc.mean():.3f} +/- {acc.std():.3f}")

    out = config.ROOT / "results_fewshot.json"
    out.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
