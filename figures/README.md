# Archived figures

All figures use `.pdf`. [The manifest](../docs/artifact_manifest.json) records exact source names and checksums. Archived figures are raster images embedded in PDF; new Matplotlib exports retain vector axes and text.

| Research view | CUB | organCMNIST |
| --- | --- | --- |
| Explained variance and NMI | [Curves](reference/figures/cub_archetype_curves.pdf) | [Curves](reference/figures/organcmnist_archetype_curves.pdf) |
| Archetype consistency | [Consistency](reference/plots/cub_archetype_consistency.pdf) | [Consistency](reference/plots/organcmnist_archetype_consistency.pdf) |
| Prediction comparison | [100 archetypes](reference/figures/cub_100_projected_vs_latent_accuracy.pdf) | [20 archetypes](reference/figures/organcmnist_20_projected_vs_latent_accuracy.pdf) |
| ViT explanations | [First layer](reference/plots/cub_vit_norm_layer1_5arcs.pdf) · [Last layer](reference/plots/cub_vit_norm_layer12_5arcs.pdf) | Browse available galleries in `reference/plots/` |

These are additional research artifacts, not a verified mapping to final paper figure numbers. To generate plots for your own layers, use `latent-aa analyze --layers data/train --output results/my-analysis`. See the [figure reference](../docs/figure-checklist.md) for the output filenames.
