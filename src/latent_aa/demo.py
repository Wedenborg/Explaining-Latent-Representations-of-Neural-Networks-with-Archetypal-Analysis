"""Synthetic layers, labels, and images for testing the analysis and plotting code."""
from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw

from .study import run_study


def create_demo_inputs(root, seed=1996):
    root = Path(root)
    rng = np.random.default_rng(seed)
    corners = rng.normal(size=(5, 8))
    layer_corners = [corners, corners + rng.normal(scale=.12, size=corners.shape)]
    for split, n in [("train", 60), ("test", 15)]:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=False)
        weights = rng.dirichlet(np.full(5, .3), size=n)
        labels = weights.argmax(axis=1)
        np.save(folder / "labels.npy", labels)
        for index, corner_matrix in enumerate(layer_corners, 1):
            features = weights @ corner_matrix + rng.normal(scale=.03, size=(n, 8))
            np.save(folder / f"Layer{index}.npy", features)
        palette = np.array([[38, 111, 135], [218, 133, 57], [133, 100, 166], [66, 148, 110], [201, 87, 115]])
        with (folder / "images.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label"])
            for index, (weight, label) in enumerate(zip(weights, labels)):
                color = tuple(np.round(weight @ palette).astype(int).tolist())
                image = Image.new("RGB", (96, 96), color)
                draw = ImageDraw.Draw(image)
                for j, value in enumerate(weight):
                    x = 8 + j * 17
                    draw.rectangle((x, int(76 - value * 60), x + 11, 80), fill=tuple(palette[j]))
                image.save(folder / f"sample{index}.png")
                writer.writerow([f"sample{index}.png", f"class-{label}"])
    return root


def run_demo(output="results/example"):
    output = Path(output).resolve()
    if output.exists() or output.with_name(output.name + "-inputs").exists():
        raise ValueError("Demo output already exists. Choose another folder with --output.")
    inputs = create_demo_inputs(output.with_name(output.name + "-inputs"))
    return run_study(output, layers=inputs / "train", test_layers=inputs / "test",
                     name="Synthetic example", counts=[2, 3, 5], qualitative_k=5,
                     repeats=2, subsets=2, max_iter=15)
