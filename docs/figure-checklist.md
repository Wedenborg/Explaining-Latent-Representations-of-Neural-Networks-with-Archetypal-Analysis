# Figure reference

`latent-aa analyze` generates the following plots for the supplied layers. `figure_manifest.json` records the PDF paths and any missing inputs. The panels and image examples depend on the supplied model and dataset.

| Paper | Output | Inputs beyond training layer arrays |
| --- | --- | --- |
| 1 | `figures/pipeline.pdf` | None; diagram summarizes the analysis |
| 2a; C.1, C.5 | `reconstruction-stability.pdf` and per-layer `curves.pdf` | At least two repeats |
| 2b; D.1 | `subset-consistency.pdf` | At least two subsets; default five, same seeded non-overlapping rows across layers |
| 2c; D.3 | `accuracy-kK.pdf`, for every count | Training labels, test layers, test labels |
| 3; C.2–C.4, C.6–C.8 | Per-layer `archetype-examples.pdf` | Training `images.csv` and its images |
| 4 | Per-layer `simplex.pdf`, with vertex and pairwise midpoint images | Training image CSV for thumbnails; labels for class colors |
| 5 | `layer-consistency.pdf` | At least two equal-width layers with corresponding feature axes |
| 6 | Per-layer `test-simplex.pdf`, plus `test-weights.pdf` and CSVs | Test layers; training and test image CSVs for thumbnails; test labels for class colors |
| 7 | Per-layer `test-neighbors.pdf` and `test-neighbors.csv` | Test layers and training/test image CSVs |
| D.2 | `class-nmi-kK.pdf`, for every count | Training labels |
| D.4 | Archetype example grids for raw pretrained representations | Pretrained layers, training image CSV, `kind: "pretrained"`, `scaling: "none"` |
| D.5 | Archetype example grids for standardized pretrained representations | Pretrained layers, training image CSV, `kind: "pretrained"`, `scaling: "standard"` |
| B.1–B.2 | `archetype-evaluation.csv` | None; includes every evaluated K so you can select a count |

All paths except the pipeline and evaluation table are organized under each model's directory. Per-layer paths also include the layer name. Original manuscript illustrations are in [the paper PDF](paper.pdf); historical additional artifacts are in [the archived figures](../figures/README.md).

The smallest archetype count that offers adequate reconstruction and stability depends on your data. The evaluation table reports means and population standard deviations for each count. If soft NMI has zero self-information, it is undefined: JSON records `null` and the chart leaves a gap.

For the image and supervised plots, include both train and test layers, both label arrays, both image manifests, and enough samples for the count sweep and five subsets. To additionally generate D.4–D.5, add the model's pretrained representations in raw and standardized configurations. See [input options](your-layers.md) for the folder layout and configuration examples.
