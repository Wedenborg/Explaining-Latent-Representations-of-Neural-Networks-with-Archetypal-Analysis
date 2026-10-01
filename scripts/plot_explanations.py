"""Plot nearest archetype examples and sample loadings as PDF figures.

Requires a fit output and the matching image manifest used for extraction.
"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from latent_aa.experiment import load_features
from latent_aa.plotting import save_pdf
from latent_aa.paper_figures import nearest_archetypes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True, help="kK_runR.npz artifact")
    parser.add_argument("--manifest", type=Path, required=True, help="Matching path,label CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neighbors", type=int, default=5)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf" or args.neighbors < 1:
        parser.error("output must end in .pdf and neighbors must be positive")
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    raw = load_features(args.features)
    scaler = np.load(args.fit.parent / "scaler.npz")
    fit = np.load(args.fit)
    if len(records) != len(raw) or fit["S"].shape[1] != len(raw):
        parser.error("Manifest, features and fit must describe the same ordered samples")
    x = (raw - scaler["mean"]) / scaler["scale"]
    z = fit["Z"].T
    if not np.allclose(x.T @ fit["C"], fit["Z"], rtol=1e-6, atol=1e-8):
        parser.error("Features do not match the training matrix used for this fit")
    # Rank examples by their distance to a vertex in the full archetype weight space.
    nearest = nearest_archetypes(fit["S"], args.neighbors)
    fig, axes = plt.subplots(len(z), nearest.shape[1], squeeze=False,
                             figsize=(nearest.shape[1] * 1.8, len(z) * 1.8))
    for archetype, indices in enumerate(nearest):
        for column, index in enumerate(indices):
            ax = axes[archetype, column]
            with Image.open(args.manifest.parent / records[index]["path"]) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(f"A{archetype + 1}: {records[index]['label']}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    save_pdf(fig, args.output)
    angles = np.linspace(0, 2 * np.pi, len(z), endpoint=False) + np.pi / 2
    vertices = np.column_stack([np.cos(angles), np.sin(angles)])
    coordinates = fit["S"].T @ vertices
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(*coordinates.T, s=6, alpha=.35)
    closed = np.vstack([vertices, vertices[0]])
    ax.plot(*closed.T, color="black", linewidth=1)
    for index, vertex in enumerate(vertices):
        ax.annotate(f"A{index + 1}", vertex, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Archetype loadings (polygon projection)")
    save_pdf(fig, args.output.with_name(args.output.stem + "_loadings.pdf"))


if __name__ == "__main__":
    main()
