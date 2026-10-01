"""Discover and validate an ordered collection of saved network layers."""
from dataclasses import dataclass
from pathlib import Path
import csv
import re

import numpy as np
from PIL import Image

from .experiment import load_features, load_labels


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path))]


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-") or "analysis"


def read_manifest(path, samples):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "path" not in reader.fieldnames:
            raise ValueError(f"{path}: image CSV must have a path column (label is optional)")
        records = list(reader)
    if len(records) != samples:
        raise ValueError(f"{path}: expected {samples} image rows, found {len(records)}")
    for index, record in enumerate(records):
        if not record.get("path"):
            raise ValueError(f"{path}: missing image path at row {index + 1}")
        image_path = (path.parent / record["path"]).resolve()
        with Image.open(image_path) as image:
            image.verify()
        record["path"] = str(image_path)
        record.setdefault("label", "")
    return records


@dataclass
class Layer:
    name: str
    features: Path
    shape: tuple
    test_features: Path | None = None


@dataclass
class ModelInputs:
    name: str
    layers: list[Layer]
    labels: Path | None = None
    test_labels: Path | None = None
    images: Path | None = None
    test_images: Path | None = None
    standardize: bool = True
    compare_layers: bool = True
    kind: str = "custom"


def discover_model(name, layers, pattern="Layer*.npy", labels=None, test_layers=None,
                   test_labels=None, images=None, test_images=None, scaling="standard",
                   compare_layers=True, kind="custom"):
    folder = Path(layers).resolve()
    paths = sorted(folder.glob(pattern), key=natural_key)
    if not paths:
        raise ValueError(f"No layers matching {pattern!r} in {folder}")
    if scaling not in {"standard", "none"}:
        raise ValueError("scaling must be 'standard' or 'none'")
    if kind not in {"custom", "pretrained"}:
        raise ValueError("kind must be 'custom' or 'pretrained'")
    if not isinstance(compare_layers, bool):
        raise ValueError("compare_layers must be true or false")
    names = [slug(p.stem) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("Layer filenames must have distinct names after filename sanitization")
    result, samples, test_samples = [], None, None
    for path in paths:
        x = load_features(path)
        if np.var(x, axis=0).sum() == 0:
            raise ValueError(f"{path}: features contain no variation")
        if samples is not None and len(x) != samples:
            raise ValueError("All training layers must have the same samples in the same row order")
        samples = len(x)
        test_path = None
        if test_layers is not None:
            test_path = (Path(test_layers) / path.name).resolve()
            if not test_path.is_file():
                raise ValueError(f"Missing matching test layer: {test_path}")
            test = load_features(test_path)
            if test.shape[1] != x.shape[1]:
                raise ValueError(f"{path.name}: training and test feature dimensions differ")
            if test_samples is not None and len(test) != test_samples:
                raise ValueError("All test layers must have the same samples in the same row order")
            test_samples = len(test)
        result.append(Layer(path.stem, path.resolve(), x.shape, test_path))
    # Same-named conventional files are picked up automatically.
    labels = labels or (folder / "labels.npy" if (folder / "labels.npy").is_file() else None)
    images = images or (folder / "images.csv" if (folder / "images.csv").is_file() else None)
    if test_layers is not None:
        test_folder = Path(test_layers)
        test_labels = test_labels or (test_folder / "labels.npy" if (test_folder / "labels.npy").is_file() else None)
        test_images = test_images or (test_folder / "images.csv" if (test_folder / "images.csv").is_file() else None)
    if (test_labels is not None or test_images is not None) and test_layers is None:
        raise ValueError("Test labels/images require --test-layers")
    if test_labels is not None and labels is None:
        raise ValueError("Test label evaluation requires training labels")
    if labels is not None:
        load_labels(labels, samples)
    if test_labels is not None:
        load_labels(test_labels, test_samples)
    for path, n in [(images, samples), (test_images, test_samples)]:
        if path is not None:
            read_manifest(path, n)
    return ModelInputs(name, result, *[Path(p).resolve() if p is not None else None
                                     for p in [labels, test_labels, images, test_images]],
                       scaling == "standard", compare_layers, kind)
