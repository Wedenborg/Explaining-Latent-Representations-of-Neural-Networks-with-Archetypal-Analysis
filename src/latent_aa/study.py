"""Run the paper's layer, repeat, subset, and held-out experiments together."""
from dataclasses import asdict
from pathlib import Path
import csv
import hashlib
import itertools
import json

import numpy as np

from .experiment import load_features, run
from .inputs import discover_model, slug
from .metrics import archetype_consistency


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _fit(features, output, counts, settings, labels=None, test_features=None,
         test_labels=None, standardize=True, resume=False, progress=None):
    output = Path(output)
    if resume and (output / "summary.json").is_file():
        metadata = json.loads((output / "summary.json").read_text(encoding="utf-8"))["metadata"]
        expected = {"counts": counts, "repeats": settings["repeats"], "seed": settings["seed"],
                    "max_iter": settings["max_iter"], "features_sha256": digest(features),
                    "standardization": "training feature mean/std" if standardize else "none"}
        paths = {key: path for key, path in [("labels", labels), ("test_features", test_features),
                                           ("test_labels", test_labels)] if path is not None}
        same_inputs = set(paths) == set(metadata["inputs"]) and all(
            metadata["inputs"][key]["sha256"] == digest(path) for key, path in paths.items())
        if not same_inputs or any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Saved fit settings or inputs changed: {output}. Use a new output folder.")
        return output
    # Preserve interrupted fits, rather than deleting artifacts to restart them.
    candidate, attempt = output, 1
    while candidate.exists():
        attempt += 1
        candidate = output.with_name(output.name + f"-attempt{attempt}")
    return run(features, candidate, counts, **settings, labels=labels,
               test_features=test_features, test_labels=test_labels, standardize=standardize, progress=progress)


def _archetypes(fit_dir, k, repeats, reference_scaler=None):
    with np.load(Path(fit_dir) / "scaler.npz") as own:
        mean, scale = own["mean"], own["scale"]
    result = []
    for repeat in range(repeats):
        with np.load(Path(fit_dir) / f"k{k}_run{repeat}.npz") as fit:
            z = fit["Z"].T
        if reference_scaler is not None:
            # Convert independently scaled subsets back to the full layer's coordinates.
            z = (z * scale + mean - reference_scaler[0]) / reference_scaler[1]
        result.append(z)
    return result


def consistency_rows(full, subsets, reference, k, repeats):
    with np.load(Path(full) / "scaler.npz") as scaler:
        shared = (scaler["mean"], scaler["scale"])
    x = (reference - shared[0]) / shared[1]
    full_z = _archetypes(full, k, repeats)
    rows = [{"comparison": "full runs", "run1": a, "run2": b,
             "similarity": archetype_consistency(full_z[a], full_z[b], x)}
            for a, b in itertools.combinations(range(repeats), 2)]
    subset_z = [_archetypes(path, k, repeats, shared) for path in subsets]
    for a, b in itertools.combinations(range(len(subsets)), 2):
        for r, s in itertools.product(range(repeats), repeat=2):
            rows.append({"comparison": "independent subsets", "subset1": a, "subset2": b,
                         "run1": r, "run2": s,
                         "similarity": archetype_consistency(subset_z[a][r], subset_z[b][s], x)})
    return rows


def _layer_comparisons(model, out, k, repeats):
    layers = model["layers"]
    rows = []
    for i, left in enumerate(layers):
        left_dir = out / left["fit"]
        z = _archetypes(left_dir, k, repeats)
        for j in range(i, len(layers)):
            right = layers[j]
            if left["shape"][1] != right["shape"][1]:
                continue
            other_dir = out / right["fit"]
            other = _archetypes(other_dir, k, repeats)
            references = []
            for layer, fit_dir in [(left, left_dir), (right, other_dir)]:
                with np.load(fit_dir / "scaler.npz") as scaler:
                    references.append((load_features(layer["features"]) - scaler["mean"]) / scaler["scale"])
            reference = np.vstack(references)
            pairs = itertools.combinations(range(repeats), 2) if i == j else itertools.product(range(repeats), repeat=2)
            for r, s in pairs:
                rows.append({"layer1": left["name"], "layer2": right["name"], "run1": r, "run2": s,
                             "similarity": archetype_consistency(z[r], other[s], reference)})
    return rows


def _config_models(config):
    path = Path(config).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("Config requires a nonempty models list")
    models = []
    for entry in data["models"]:
        entry = dict(entry)
        for key in ["layers", "labels", "test_layers", "test_labels", "images", "test_images"]:
            if entry.get(key) is not None:
                entry[key] = (path.parent / entry[key]).resolve()
        models.append(discover_model(**entry))
    return models


def run_study(output, layers=None, config=None, name="My model", pattern="Layer*.npy",
              labels=None, test_layers=None, test_labels=None, images=None, test_images=None,
              counts=None, repeats=10, subsets=5, qualitative_k=5, seed=1996, max_iter=1000,
              neighbors=5, test_examples=5, scaling="standard", compare_layers=True, kind="custom",
              resume=False, progress=print):
    if (layers is None) == (config is None):
        raise ValueError("Provide either --layers or --config")
    if repeats < 2 or subsets == 1 or subsets < 0:
        raise ValueError("Use at least two repeats, and zero or at least two subsets")
    if qualitative_k < 2 or qualitative_k > 20 or min(max_iter, neighbors, test_examples) < 1:
        raise ValueError("qualitative-k must be 2–20; iterations, neighbors and test examples must be positive")
    if counts is not None and (not counts or any(k < 2 for k in counts)):
        raise ValueError("Counts must contain integers of at least two")
    models = _config_models(config) if config else [discover_model(
        name, layers, pattern, labels, test_layers, test_labels, images, test_images, scaling, compare_layers, kind)]
    model_ids = [slug(model.name) for model in models]
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("Model names must be distinct after filename sanitization")
    # Validate everything before creating output or starting expensive fitting.
    actual_counts = sorted(set((list(range(2, 21)) if counts is None else counts) + [qualitative_k]))
    for model in models:
        n = model.layers[0].shape[0]
        if max(actual_counts) > n:
            raise ValueError(f"{model.name}: largest count {max(actual_counts)} exceeds {n} samples; set --counts")
        if subsets and n // subsets < qualitative_k:
            raise ValueError(f"{model.name}: each of {subsets} subsets needs at least {qualitative_k} samples; "
                             "reduce --subsets or use --subsets 0")
    out = Path(output).resolve()
    if out.exists() and not resume:
        raise ValueError(f"Output already exists: {out}. Choose a new folder, or use --resume.")
    if resume and out.exists() and not (out / "study.json").is_file():
        raise ValueError("--resume requires a folder created by latent-aa analyze")
    settings = {"repeats": repeats, "seed": seed, "max_iter": max_iter}
    study = {"title": "Latent-space archetypal analysis", "settings": {
        **settings, "counts": actual_counts, "subsets": subsets, "qualitative_k": qualitative_k,
        "neighbors": neighbors, "test_examples": test_examples}, "models": [], "status": "fitting"}
    resolved_inputs = [{"name": m.name, "layers": [{"name": l.name, "features": str(l.features),
                        "shape": list(l.shape), "test_features": str(l.test_features) if l.test_features else None}
                        for l in m.layers], **{key: str(getattr(m, key)) if getattr(m, key) else None
                        for key in ["labels", "test_labels", "images", "test_images"]},
                        "standardize": m.standardize, "compare_layers": m.compare_layers, "kind": m.kind,
                        "manifest_sha256": {key: digest(getattr(m, key)) for key in ["images", "test_images"]
                                            if getattr(m, key) is not None}} for m in models]
    # A configuration fingerprint prevents mixing settings or model sets when resuming.
    fingerprint = hashlib.sha256(json.dumps({"inputs": resolved_inputs, "settings": study["settings"]},
                                           sort_keys=True).encode()).hexdigest()
    if resume and (out / "study.json").is_file():
        previous = json.loads((out / "study.json").read_text(encoding="utf-8"))
        if previous.get("fingerprint") != fingerprint:
            raise ValueError("Report configuration changed. Resume with the same settings or choose a new output.")
    study["fingerprint"] = fingerprint
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "study.json", study)
    for model, model_id, resolved in zip(models, model_ids, resolved_inputs):
        record = {**resolved, "id": model_id, "layers": [], "layer_consistency": []}
        study["models"].append(record)
        model_dir = out / "fits" / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        splits = np.array_split(np.random.default_rng(seed).permutation(model.layers[0].shape[0]), subsets) if subsets else []
        np.savez_compressed(model_dir / "subset_indices.npz", **{f"subset{i}": indices for i, indices in enumerate(splits)})
        for layer in model.layers:
            progress(f"{model.name} / {layer.name}: {len(actual_counts)} counts x {repeats} runs; {subsets} subsets", flush=True)
            layer_dir = model_dir / slug(layer.name)
            fit_dir = _fit(layer.features, layer_dir / "full", actual_counts, settings,
                           model.labels, layer.test_features, model.test_labels, model.standardize, resume, progress)
            subset_dirs = []
            raw = load_features(layer.features)
            for index, indices in enumerate(splits):
                progress(f"  Subset {index + 1} of {subsets} ({len(indices)} samples)", flush=True)
                subset_file = layer_dir / f"subset{index}.npy"
                np.save(subset_file, raw[indices])
                subset_dirs.append(_fit(subset_file, layer_dir / f"subset{index}", [qualitative_k],
                                        settings, standardize=model.standardize, resume=resume))
            comparisons = consistency_rows(fit_dir, subset_dirs, raw, qualitative_k, repeats)
            item = {**asdict(layer), "features": str(layer.features), "shape": list(layer.shape),
                    "test_features": str(layer.test_features) if layer.test_features else None,
                    "fit": fit_dir.relative_to(out).as_posix(),
                    "subsets": [p.relative_to(out).as_posix() for p in subset_dirs],
                    "consistency": comparisons}
            record["layers"].append(item)
            write_csv(layer_dir / "consistency.csv", comparisons)
            summary = json.loads((fit_dir / "summary.json").read_text(encoding="utf-8"))
            write_csv(fit_dir / "runs.csv", summary["runs"])
            write_csv(fit_dir / "stability.csv", summary["stability"])
            write_json(out / "study.json", study)
        if model.compare_layers:
            progress(f"{model.name}: comparing compatible layers", flush=True)
            record["layer_consistency"] = _layer_comparisons(record, out, qualitative_k, repeats)
            write_csv(model_dir / "layer_consistency.csv", record["layer_consistency"])
        write_json(out / "study.json", study)
    study["status"] = "fitted"
    write_json(out / "study.json", study)
    from .figures import generate_figures
    progress("Exporting figures and tables", flush=True)
    generate_figures(out)
    progress(f"Saved figures to {out / 'figures'}", flush=True)
    return out
