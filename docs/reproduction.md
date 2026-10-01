# Reproduction guide

See Sections 2–3 and Appendix A of [the published paper](https://proceedings.mlr.press/v307/wedenborg26a.html).

| Component | Paper setting | Repository support |
| --- | --- | --- |
| Data | CUB-200-2011, organCMNIST | Bring images or saved feature arrays |
| Networks | Fine-tuned ViT, DINOv2, ResNet50 | Extract from a supplied classification checkpoint |
| Pooling | Patch mean; CNN spatial mean | `scripts/extract_features.py` |
| Scaling | Zero mean, unit variance per feature | Training statistics only |
| AA | Independent Frobenius fit per layer | External `daaa.ArchetypalAnalysis` |
| Counts | CUB: 2–100; organCMNIST: 2–20 | Explicit `--counts` list |
| Repeats | Ten initializations | Default `--repeats 10` |
| Probing sets | Full training data and five non-overlapping subsets | Automatic seeded splits with `latent-aa analyze` |
| Stability | 45 pairs, soft NMI (Eq. 3) | Weight-based, without argmax |
| Generalization | Five-neighbor prediction on unseen samples | Optional test features and labels |
| Consistency | Matched archetype distances (Eq. 4) | Automatic full/subset and compatible layer comparisons |

To fit the layers and generate figures, including held-out evaluation:

```sh
latent-aa analyze --layers data/organcmnist/vit/train --test-layers data/organcmnist/vit/test --output results/organcmnist-vit
```

Add labels and image manifests as described in [the input guide](your-layers.md). The defaults sweep counts 2–20, with ten repeats, five non-overlapping subsets, and K=5 for qualitative and consistency views. [The figure checklist](figure-checklist.md) maps outputs to the paper. Multi-model configurations and separate pretrained raw/standardized entries produce the corresponding appendix comparisons.

The single-layer commands remain available. Example PowerShell sweep over twelve transformer blocks on organCMNIST:

```powershell
foreach ($layer in 1..12) {
    latent-aa fit --features "data/organcmnist/vit/Layer$layer.npy" --output "results/organcmnist/vit/layer$layer" --counts (2..20) --repeats 10
    latent-aa plot --summary "results/organcmnist/vit/layer$layer/summary.json" --output "figures/organcmnist_vit_layer$layer.pdf"
}
```

The CLI accepts samples × features and transposes internally. Negative standardized features are valid for the Frobenius objective. Explained variance follows Eq. (2): `1 - ||X - ZS||² / ||X||²`. Soft NMI follows Eq. (3), normalized by the two self-information values. Zero-information NMI is undefined and stored as JSON `null`. Error bars are population standard deviations. K-means uses the same scaling and ten starts.

For cross-subset consistency, express both archetype sets in a shared feature coordinate system first. Recover original coordinates with `Z.T * scale + mean` from each run's `scaler.npz`, then apply a shared reference scaling. Independently standardized subsets must not be treated as a shared coordinate system. Cross-layer comparison requires compatible dimensions and coordinates.

The legacy workspace mentions checkpoint IDs `teresas/vit-base-patch16-224-{dataset}`, `teresas/dinov2-base-{dataset}`, and `teresas/resnet-50-{dataset}`. Their availability, revisions, and correspondence to published runs are unverified. Specify a known checkpoint rather than substituting a model or silently initializing new classifier weights.

Exact reproduction requires the original checkpoint revisions, fine-tuning settings, sample order, subset indices, layer naming, and solver configuration. The old extractor has inconsistent subset indexing and machine-specific paths; it is not copied. The analysis command creates seeded subsets, runs the sweep, and generates figures for supplied representations. Dataset download and fine-tuning remain separate. New seeded subsets do not recover the historical subset indices.
