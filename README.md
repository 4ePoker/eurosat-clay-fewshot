# EuroSAT few-shot classification with Clay

A study project. The question: how few labels do you actually need if you build
on a pretrained geospatial foundation model instead of training from scratch?

I use a frozen [Clay v1.5](https://github.com/Clay-foundation/model) encoder to
turn EuroSAT patches (Sentinel-2 RGB, 10 land-use classes) into embeddings, train
a small classifier on 10 / 50 / 200 labels, and compare against a CNN trained
from scratch on the same images.

## Results

![Label-efficiency curve](assets/fewshot_curve.png)

| Labels | CNN from scratch | Clay + linear probe |
| ---: | :---: | :---: |
| 10  | 0.30 | 0.52 |
| 50  | 0.33 | 0.75 |
| 200 | 0.55 | 0.90 |

The frozen backbone wins at every budget, and the gap is widest when labels are
scarce. The probe reaches with 50 labels what the CNN can't reach with 200. On
the full pool (2,400 images) the probe hits 95.5%, so the classes are close to
linearly separable in Clay's embedding space.

Clay's embeddings already group the classes before any labels are used:

![Embeddings in 2D](assets/embeddings_2d.png)

A nearest-centroid classifier that trains nothing almost matches the probe at low
budgets, as long as the embeddings are centered first:

![Method comparison](assets/method_comparison.png)

## Layout

```
config.py            # paths and experiment settings
setup_clay.sh        # fetch the Clay source + checkpoint
src/                 # backbone, datasets, few-shot classifiers, baseline, diagnostics
scripts/             # numbered pipeline steps (extract -> probe -> baseline -> plot)
notebooks/           # embeddings walkthrough + per-stage diagnostics
```

## Running

```bash
pip install -r requirements.txt
bash setup_clay.sh          # clones Clay, downloads the ~5 GB checkpoint

python scripts/01_extract_embeddings.py
python scripts/02_fewshot_probe.py
python scripts/03_baseline.py
python scripts/04_plot_curve.py
```

`python scripts/fiftyone_explore.py` opens the embeddings in FiftyOne.

## Notes to self

- EuroSAT (torchvision) is RGB uint8 (0-255), not Sentinel-2 reflectance. Inputs
  have to be standardized with EuroSAT's own pixel stats; using Clay's reflectance
  stats collapses the input and quietly kills accuracy (0.69 -> 0.90 at 200 labels
  once fixed). Lesson: always check what actually goes into the model.
- RGB only, so absolute accuracy is below multispectral numbers. Moving to the
  13-band version would just swap the dataset and band wavelengths.
- Runs on CPU; extraction uses a balanced subset to stay tractable.
