# Input format and options

The analysis takes saved activations, one NumPy array per layer. Each file must be a finite numeric matrix of shape `(samples, features)`. Training layers must contain the same samples in the same order; test layers have their own consistent order.

## Exporting activations

For already-pooled NumPy arrays:

~~~python
from pathlib import Path
import numpy as np

output = Path("data/train")
output.mkdir(parents=True, exist_ok=True)
np.save(output / "Layer1.npy", layer1_features)
np.save(output / "Layer2.npy", layer2_features)
np.save(output / "labels.npy", class_labels)  # optional, one label per row
~~~

For PyTorch transformer states with shape `(samples, tokens, channels)`:

~~~python
pooled = hidden_states[:, 1:, :].mean(dim=1)
np.save(output / "Layer1.npy", pooled.detach().cpu().numpy())
~~~

This assumes one CLS token. Exclude any other special tokens, such as register tokens, before pooling.

For CNN states with shape `(samples, channels, height, width)`:

~~~python
pooled = hidden_states.mean(dim=(2, 3))
np.save(output / "Layer1.npy", pooled.detach().cpu().numpy())
~~~

Extract activations in evaluation mode with gradients disabled. Save raw pooled features; the analysis standardizes each feature using training statistics.

Labels may be numbers or strings, with shape `(samples,)` or `(samples, 1)`. One-hot labels and pickled object arrays are not accepted. Validation checks shapes and row counts; the correct sample order is your responsibility.

## Images and test layers

The analysis automatically finds `labels.npy` and `images.csv` alongside the layers. Image CSVs need a `path` column and may include a `label` column for captions:

~~~csv
path,label
../images/sample_001.jpg,class-a
../images/sample_002.jpg,class-b
~~~

Paths are relative to the CSV, and rows must match the feature rows. CSV labels are used for image captions; `labels.npy` is used for metrics and class colors.

Save test layers in a separate folder using the same filenames and feature widths as the training layers:

~~~sh
latent-aa analyze --layers data/train --test-layers data/test --output results/my-analysis
~~~

Test layers enable projections. Train/test labels add classification comparisons. Train/test image CSVs add visual examples and nearest-neighbor panels.

For other filenames or locations, use `--pattern`, `--labels`, `--images`, `--test-labels`, and `--test-images`. For example:

~~~sh
latent-aa analyze --layers exports/train --pattern "block_*.npy" --labels exports/train_labels.npy --output results/custom
~~~

Layer filenames are sorted numerically: `Layer1`, `Layer2`, …, `Layer10`. The pattern should match only layer matrices.

## Multiple models and pretrained comparisons

Edit [examples/study.json](../examples/study.json) and run:

~~~sh
latent-aa analyze --config examples/study.json --output results/model-comparison
~~~

Each entry specifies a model name and its layer folder, with optional test layers and label/image paths. Paths are relative to the config file. Count, repeat, subset, seed, and iteration settings are shared command-line options.

Optional entry fields are `pattern`, `labels`, `test_labels`, `images`, `test_images`, `scaling`, `compare_layers`, and `kind`. Layer consistency assumes corresponding feature axes as well as equal widths. Disable it with `compare_layers: false` in a config, or `--no-compare-layers` for a single model.

For Figures D.4–D.5, use [examples/pretrained.json](../examples/pretrained.json) with activations from a pretrained checkpoint. Its two entries use the same raw arrays with `scaling: "none"` and `scaling: "standard"`, respectively.

## Settings and saved results

Defaults are counts 2–20, ten repeats, five subsets, and `--qualitative-k 5`. The qualitative count is always included in the full sweep. Use at least two repeats for stability; `--subsets 0` disables subset fitting, otherwise use at least two subsets.

The default requires 240 AA fits per layer: 19 counts × 10 repeats on the full data, plus 5 subsets × 10 repeats at the qualitative count. A shorter run is useful for checking inputs:

~~~sh
latent-aa analyze --layers data/train --output results/quick --counts 2 3 5 --repeats 2 --subsets 2 --max-iter 50
~~~

Fits run on CPU. The same seeded, non-overlapping subset indices are used across a model's layers and saved in `fits/MODEL/subset_indices.npz`. Subset archetypes are converted back to the full layer's feature coordinates before comparison.

~~~text
results/my-analysis/
  figures/                  # PDF plots, organized by model and layer
  tables/                   # weights, archetype example indices, test neighbors
  fits/                     # fitted arrays, scalers, metrics, subset indices
  archetype-evaluation.csv   # variance explained and stability for each count
  figure_manifest.json      # figure paths and missing-input information
  study.json                # experiment inputs and settings
~~~

Each full fit contains `summary.json`, `runs.csv`, `stability.csv`, `scaler.npz`, and `kK_runR.npz`. The last file contains `C`, `S`, `Z`, and loss history; held-out weights are in `kK_runR_test_S.npy`.

Image plots use the repeat with the lowest training reconstruction error. Quantitative plots aggregate all repeats. Vertex examples, midpoint examples, and test neighbors are ranked in the full K-dimensional weight space. The polygon is a two-dimensional display and may distort distances for K > 3.

Repeat an analysis command with `--resume` to reuse completed fits with matching settings and input checksums. Interrupted fits are preserved and retried in a new attempt directory. To regenerate figures without fitting:

~~~sh
latent-aa figures --results results/my-analysis
~~~

Keep the labels, image CSVs, and referenced images available when regenerating their figures.

## Extracting layers from images

If you have images and a vision checkpoint:

~~~sh
python -m pip install -e ".[vision]"
python scripts/extract_features.py --manifest data/train.csv --checkpoint YOUR_CHECKPOINT --revision CHECKPOINT_COMMIT --output data/train
python scripts/extract_features.py --manifest data/test.csv --checkpoint YOUR_CHECKPOINT --revision CHECKPOINT_COMMIT --output data/test
~~~

The extractor saves layers, labels, and an image CSV. It uses the checkpoint's image processor and mean-pools spatial states or transformer patches excluding CLS. Check the checkpoint's hidden-state ordering and special tokens. `Layer0` is the embedding/stem state; use `--pattern "Layer[1-9]*.npy"` to select the transformer block files.

See [reproduction notes](reproduction.md) for the paper's checkpoint and preprocessing requirements.
