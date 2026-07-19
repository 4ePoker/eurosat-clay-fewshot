"""Label-efficiency curve: accuracy vs. number of labels."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

import config


def plot_curves(fewshot_results: dict, baseline_results: dict, out_path=config.PLOT_OUT):
    """Plot the few-shot probe and from-scratch baseline curves together.

    Args:
        fewshot_results:  {budget: [accuracy per seed]} for Clay + linear probe.
        baseline_results: {budget: [accuracy per seed]} for the from-scratch CNN.
    """
    budgets = sorted(fewshot_results)

    def mean_sd(res):
        return ([float(np.mean(res[b])) for b in budgets],
                [float(np.std(res[b])) for b in budgets])

    fm, fs = mean_sd(fewshot_results)
    bm, bs = mean_sd(baseline_results)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.errorbar(budgets, fm, yerr=fs, marker="o", capsize=4, label="Clay + linear probe")
    plt.errorbar(budgets, bm, yerr=bs, marker="s", capsize=4, label="CNN from scratch")
    plt.xscale("log")
    plt.xticks(budgets, [str(b) for b in budgets])
    plt.xlabel("number of labeled images")
    plt.ylabel("test accuracy")
    plt.ylim(0, 1)
    plt.title("Label efficiency: foundation model vs. from scratch")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)

    print("Summary:")
    for i, b in enumerate(budgets):
        print(f"  {b:>4} labels | Clay {fm[i]:.3f}+/-{fs[i]:.3f} "
              f"| scratch {bm[i]:.3f}+/-{bs[i]:.3f} | gain {fm[i]-bm[i]:+.3f}")
    print(f"Saved {out_path}")
