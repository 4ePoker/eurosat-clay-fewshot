"""Plot the label-efficiency curve: Clay + probe vs. CNN from scratch.

Reads results_fewshot.json and results_baseline.json and writes the figure.
Usage: python scripts/04_plot_curve.py
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.plotting import plot_curves


def load(name):
    return {int(k): v for k, v in json.loads((config.ROOT / name).read_text()).items()}


def main():
    plot_curves(load("results_fewshot.json"), load("results_baseline.json"))


if __name__ == "__main__":
    main()
