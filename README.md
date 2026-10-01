# Archetypal analysis of neural network layers

Analysis and figure-generation code for [Explaining Latent Representations of Neural Networks with Archetypal Analysis](https://proceedings.mlr.press/v307/wedenborg26a.html) (NLDL 2026). You can use it with saved layer activations from your own network.

The AA implementation is [distribution-agnostic-archetypal-analysis](https://github.com/Wedenborg/distribution-agnostic-archetypal-analysis). We use its `daaa.ArchetypalAnalysis` estimator with `distribution="frobenius"`. Installation pins the implementation to [commit 52e78cb](https://github.com/Wedenborg/distribution-agnostic-archetypal-analysis/tree/52e78cbac085208205739bbbd0924899b1e2014c). This repository handles the layer experiments, evaluation, and plotting.

## Installation

Download or clone this repository and open a terminal in its folder. Python 3.10+ and Git are required; Git is used to install the AA dependency.

~~~sh
python -m venv .venv
~~~

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows, or `source .venv/bin/activate` on macOS/Linux, then install:

~~~sh
python -m pip install -e .
~~~

To check the installation with a small synthetic example:

~~~sh
latent-aa demo
~~~

The example saves PDF figures in `results/example/figures/`, along with fitted models and CSV tables. It uses short fits so you can check the workflow.

## Prepare your layers

Save one `.npy` array per layer with shape **(samples, features)**. Keep the same sample order across layers. Transformer patch embeddings should be mean-pooled; CNN activations should be mean-pooled over the spatial dimensions, as described in the paper.

~~~text
data/
  train/
    Layer1.npy
    Layer2.npy
    labels.npy       # optional: one class label per sample
    images.csv       # optional: image paths in feature row order
  test/
    Layer1.npy
    Layer2.npy
    labels.npy
    images.csv
~~~

The test folder is optional. Matching train and test layers must have the same filename and feature width. Different layers can have different widths.

Image figures need an `images.csv` with one row per sample. Paths are relative to the CSV:

~~~csv
path,label
../images/sample_001.jpg,class-a
../images/sample_002.jpg,class-b
~~~

The [input guide](docs/your-layers.md) has examples for exporting activations, custom filenames, and multiple models.

## Fit the layers and generate figures

~~~sh
latent-aa analyze --layers data/train --output results/my-analysis
~~~

Include held-out layers for test projections and classification comparisons:

~~~sh
latent-aa analyze --layers data/train --test-layers data/test --output results/my-analysis
~~~

The command finds `Layer*.npy`, `labels.npy`, and `images.csv` automatically. It saves PDFs under `results/my-analysis/figures/`, CSV tables under `tables/`, and fitted arrays under `fits/`.

Defaults are 2–20 archetypes, ten initializations, and five non-overlapping training subsets. Qualitative plots and consistency comparisons use five archetypes. For a smaller run:

~~~sh
latent-aa analyze --layers data/train --output results/quick --counts 2 3 5 --repeats 2 --subsets 2 --max-iter 50
~~~

Each subset needs at least as many samples as the qualitative archetype count. Use `--subsets 0` to skip subset fitting. For the paper's CUB range, pass `--counts (2..100)` in PowerShell or `--counts {2..100}` in Bash.

Repeat the same command with `--resume` to reuse completed fits. Regenerate figures from saved fits with:

~~~sh
latent-aa figures --results results/my-analysis
~~~

| Figures | Paper reference | Additional inputs |
| --- | --- | --- |
| Variance explained and run stability | 2a; C.1, C.5 | None |
| Consistency across runs and subsets | 2b; D.1 | Subset fitting enabled |
| Archetype image examples and midpoint examples | 3, 4; C.2–C.4, C.6–C.8 | Training images |
| Consistency across layers | 5 | Compatible feature dimensions and axes |
| Held-out simplex projections and nearest neighbors | 6, 7 | Test layers; images for image panels |
| Class alignment | D.2 | Training labels |
| Held-out classification accuracy | 2c; D.3 | Test layers and train/test labels |
| Pretrained archetype examples | D.4–D.5 | Pretrained layers and images |

See the [figure reference](docs/figure-checklist.md) for filenames and settings. `figure_manifest.json` lists generated figures and any missing inputs. `archetype-evaluation.csv` reports variance and stability for each count.

## Using the AA implementation directly

The implementation expects **features × samples**, so the saved arrays are standardized and transposed before fitting:

~~~python
import numpy as np
import torch
from daaa import ArchetypalAnalysis
from sklearn.preprocessing import StandardScaler

train = np.load("data/train/Layer1.npy")
scaler = StandardScaler().fit(train)
X = torch.as_tensor(scaler.transform(train).T.copy(), dtype=torch.float64)

model = ArchetypalAnalysis(
    n_archetypes=5, distribution="frobenius",
    max_iter=1000, seed=1996, device="cpu",
)
model.fit(X)
C, S = model.C_, model.S_
Z = X @ C

test = np.load("data/test/Layer1.npy")
X_test = torch.as_tensor(scaler.transform(test).T.copy(), dtype=torch.float64)
S_test = model.transform(X_test, PC=Z)
~~~

`C` defines the archetypes as convex combinations of training samples; `S` gives each sample's archetype weights; `Z` contains the archetypes in feature space. Held-out samples use the training scaler and fixed training archetypes.

[experiment.py](src/latent_aa/experiment.py) runs this procedure across counts and initializations. [paper_figures.py](src/latent_aa/paper_figures.py) contains the plotting functions, and [figures.py](src/latent_aa/figures.py) generates the figure set from saved fits. Polygon plots display the weights in two dimensions; neighbor searches use the full weight space.

[Reproduction notes](docs/reproduction.md) describe the metrics and paper settings. [Archived figures](figures/README.md) preserve the original additional plots. The complete published experiment grid has not been rerun with the maintained AA implementation.

For tests, install `python -m pip install -e ".[dev]"` and run `python -m pytest -q`.

## Citation and license

```bibtex
@InProceedings{pmlr-v307-wedenborg26a,
  title = {Explaining Latent Representations of Neural Networks with Archetypal Analysis},
  author = {Wedenborg, Anna Emilie Jennow and Dorszewski, Teresa and Hansen, Lars Kai and Wickstr{\o}m, Kristoffer Knutsen and M{\o}rup, Morten},
  booktitle = {Proceedings of the 7th Northern Lights Deep Learning Conference (NLDL)},
  pages = {448--468},
  year = {2026},
  volume = {307},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v307/wedenborg26a.html}
}
```

Code is MIT licensed; migrated artifacts retain the [original notice](docs/legacy-LICENSE.txt). The paper PDF is distributed under CC BY 4.0 as stated in the article. Dataset and checkpoint licenses apply separately. Please also cite the external AA package's accompanying work when using it.
