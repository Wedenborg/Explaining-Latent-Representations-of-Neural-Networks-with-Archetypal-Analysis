"""Generate the paper's analysis figures and save their underlying data."""
from pathlib import Path
import json

import numpy as np

from .experiment import load_labels
from .inputs import read_manifest, slug
from . import paper_figures as plots
from .study import digest, write_csv, write_json


def generate_figures(results):
    out = Path(results).resolve()
    study = json.loads((out / "study.json").read_text(encoding="utf-8"))
    if study["status"] not in {"fitted", "complete"}:
        raise ValueError("Study fitting is incomplete. Rerun analyze with the same options and --resume.")
    settings = study["settings"]
    k = settings["qualitative_k"]
    entries, evaluation = [], []

    def add(model, title, paper, path=None, reason=None, note=""):
        entry = {"model": model, "title": title, "paper": paper, "status": "generated" if path else "unavailable",
                 "note": note, "reason": reason, "pdf": None}
        if path:
            path = Path(path)
            entry["pdf"] = path.relative_to(out).as_posix()
        entries.append(entry)

    add("Overview", "Analysis pipeline", "1",
        plots.plot_pipeline(study["models"], settings, out / "figures" / "pipeline"))
    for model in study["models"]:
        name, layers = model["name"], model["layers"]
        figure_dir = out / "figures" / model["id"]
        table_dir = out / "tables" / model["id"]
        table_dir.mkdir(parents=True, exist_ok=True)
        summaries = [json.loads((out / layer["fit"] / "summary.json").read_text(encoding="utf-8")) for layer in layers]
        for key, checksum in model.get("manifest_sha256", {}).items():
            if digest(model[key]) != checksum:
                raise ValueError(f"{name}: {key} manifest changed since fitting. Restore it or use a new output folder.")
        # Labels must still match the saved fit; never silently recolor an old analysis with changed labels.
        for key in ["labels", "test_labels"]:
            if model[key] is not None:
                metadata_key = key
                if any(d["metadata"]["inputs"][metadata_key]["sha256"] != digest(model[key]) for d in summaries):
                    raise ValueError(f"{name}: {key} changed since fitting. Restore the input or run a new analysis.")
        labels = load_labels(model["labels"], layers[0]["shape"][0]) if model["labels"] else None
        records = read_manifest(model["images"], layers[0]["shape"][0]) if model["images"] else None
        test_samples = None
        if layers[0]["test_features"]:
            first = out / layers[0]["fit"] / f"k{k}_run0_test_S.npy"
            test_samples = np.load(first, allow_pickle=False).shape[1]
        test_labels = load_labels(model["test_labels"], test_samples) if model["test_labels"] else None
        test_records = read_manifest(model["test_images"], test_samples) if model["test_images"] else None
        names = [layer["name"] for layer in layers]
        add(name, "Reconstruction and stability · all layers", "2a, C.1, C.5",
            plots.plot_curves(summaries, names, figure_dir / "reconstruction-stability"),
            note="Shading shows population standard deviation. Stability uses all unique pairs of repeated fits.")
        add(name, "Consistency across runs and independent subsets", "2b, D.1",
            plots.plot_consistency(layers, figure_dir / "subset-consistency"),
            note=(f"K = {k}. Subsets are compared after restoring the full layer's feature coordinates. "
                  + (f"{settings['subsets']} non-overlapping subsets." if settings["subsets"] else
                     "Full-run baseline only; enable --subsets 5 for the subset comparison.")))
        if not settings["subsets"]:
            add(name, "Independent-subset comparison", "2b, D.1", reason="Use --subsets 5 to fit independent subsets.")
        comparable = any(r["layer1"] != r["layer2"] for r in model["layer_consistency"])
        if comparable:
            add(name, "Consistency across layers", "5",
                plots.plot_layer_matrix(layers, model["layer_consistency"], figure_dir / "layer-consistency"),
                note="Only equal-width layers are compared, assuming corresponding feature coordinates. "
                     "Per-layer scaling follows the analysis configuration; variance uses both layers. "
                     "Grey cells have incompatible dimensions. Disable with --no-compare-layers if axes do not correspond.")
        else:
            add(name, "Consistency across layers", "5", reason=(
                "Requires at least two layers with equal dimensions and corresponding feature axes; "
                "layer comparison must be enabled."))
        if labels is not None:
            for count in settings["counts"]:
                add(name, f"Class alignment · K = {count}", "D.2",
                    plots.plot_class_nmi(summaries, names, count, figure_dir / f"class-nmi-k{count}"))
        else:
            add(name, "Class alignment", "D.2", reason="Add training labels.npy in feature row order.")
        if labels is not None and test_labels is not None:
            for count in settings["counts"]:
                add(name, f"Held-out prediction · K = {count}", "2c, D.3",
                    plots.plot_accuracy(summaries, names, count, figure_dir / f"accuracy-k{count}"),
                    note="Five neighbors, or the number of training samples if fewer than five; "
                         "held-out features use training scaling and fixed training archetypes.")
        else:
            add(name, "Held-out prediction", "2c, D.3", reason="Add matching test layers plus training and test labels.")
        for layer, data in zip(layers, summaries):
            layer_name = layer["name"]
            layer_figures = figure_dir / slug(layer_name)
            layer_tables = table_dir / slug(layer_name)
            layer_tables.mkdir(parents=True, exist_ok=True)
            add(name, f"{layer_name} · reconstruction and stability", "2a, C.1, C.5",
                plots.plot_curves([data], [layer_name], layer_figures / "curves"))
            for count in settings["counts"]:
                rows = [r for r in data["runs"] if r["run"] != "kmeans" and r["k"] == count]
                ve, ve_std = plots.stats([r["ve"] for r in rows])
                nmi, nmi_std = plots.stats([r["nmi"] for r in data["stability"] if r["k"] == count])
                evaluation.append({"model": name, "layer": layer_name, "k": count,
                                   "ve_mean": ve, "ve_std": ve_std,
                                   "stability_mean": nmi if np.isfinite(nmi) else None,
                                   "stability_std": nmi_std if np.isfinite(nmi_std) else None})
            best = min((r for r in data["runs"] if r["run"] != "kmeans" and r["k"] == k), key=lambda r: r["sse"])
            fit_dir = out / layer["fit"]
            with np.load(fit_dir / f"k{k}_run{best['run']}.npz") as fit:
                s = fit["S"]
            note = f"K = {k}; run {best['run']} has the smallest training reconstruction error."
            image_paper = "3, C.2–C.4, C.6–C.8"
            if model.get("kind") == "pretrained":
                image_paper = "D.5" if model["standardize"] else "D.4"
            write_csv(layer_tables / "training-weights.csv", [
                {"sample": i, **{f"A{j + 1}": float(v) for j, v in enumerate(weights)}} for i, weights in enumerate(s.T)])
            if records is not None:
                add(name, f"{layer_name} · archetype examples", image_paper,
                    plots.plot_archetype_images(s, records, settings["neighbors"],
                        f"{name} · {layer_name} · archetype examples", layer_figures / "archetype-examples"),
                    note=note + " Examples are nearest to each simplex vertex in full weight space. "
                    "Pretrained normalized/raw comparisons use separate model entries and scaling settings.")
                nearest = plots.nearest_archetypes(s, settings["neighbors"])
                write_csv(layer_tables / "archetype-examples.csv", [
                    {"archetype": a + 1, "rank": rank + 1, "sample": int(index),
                     "image": records[index]["path"], "label": records[index]["label"]}
                    for a, indices in enumerate(nearest) for rank, index in enumerate(indices)])
            else:
                add(name, f"{layer_name} · archetype examples", image_paper,
                    reason="Add an images.csv containing path (and optional label), in training feature row order.")
            add(name, f"{layer_name} · simplex and midpoint examples", "4",
                plots.plot_simplex(s, labels, records, f"{name} · {layer_name} · archetype weights",
                                   layer_figures / "simplex"),
                note=note + (" Vertex and pairwise midpoint images use distances in full K-dimensional weight space."
                             if records else "Add images.csv to include vertex and midpoint images."))
            if records is None:
                add(name, f"{layer_name} · vertex and midpoint images", "4", reason="Add training images.csv.")
            if layer["test_features"]:
                st = np.load(fit_dir / f"k{k}_run{best['run']}_test_S.npy", allow_pickle=False)
                selected = plots.choose_test_examples(test_labels, st.shape[1], settings["test_examples"])
                add(name, f"{layer_name} · held-out simplex", "6",
                    plots.plot_test_simplex(s, st, test_labels, records, test_records, selected,
                        f"{name} · {layer_name} · held-out projections", layer_figures / "test-simplex"), note=note)
                add(name, f"{layer_name} · held-out archetype weights", "6 (additional view)",
                    plots.plot_test_weights(st, selected, f"{layer_name} · test archetype weights",
                                           layer_figures / "test-weights"), note=note)
                write_csv(layer_tables / "test-weights.csv", [
                    {"sample": i, **{f"A{j + 1}": float(v) for j, v in enumerate(weights)}}
                    for i, weights in enumerate(st.T)])
                nearest = plots.nearest_test_neighbors(s, st, selected, settings["neighbors"])
                write_csv(layer_tables / "test-neighbors.csv", [
                    {"test_sample": int(index), "rank": rank + 1, "training_sample": int(neighbor)}
                    for index, indices in zip(selected, nearest) for rank, neighbor in enumerate(indices)])
                if test_records is not None and records is not None:
                    add(name, f"{layer_name} · held-out nearest neighbors", "7",
                        plots.plot_test_neighbors(s, st, records, test_records, selected, settings["neighbors"],
                            f"{name} · {layer_name} · nearest training neighbors", layer_figures / "test-neighbors"),
                        note="Nearest neighbors are computed in full archetype weight space.")
                else:
                    add(name, f"{layer_name} · held-out image neighbors", "7",
                        reason="Add images.csv to both training and test layer folders.")
                    add(name, f"{layer_name} · held-out image thumbnails", "6",
                        reason="Add training and test images.csv for the full image view.")
            else:
                add(name, f"{layer_name} · held-out explanations", "6, 7",
                    reason="Add --test-layers with matching layer filenames; add image CSVs for visual examples.")
    for standardize, paper in [(False, "D.4"), (True, "D.5")]:
        if not any(m.get("kind") == "pretrained" and m["standardize"] == standardize for m in study["models"]):
            add("Overview", "Pretrained archetypes · " + ("standardized" if standardize else "raw"), paper,
                reason="Supply pretrained layer arrays as a model entry with kind='pretrained' and scaling='" +
                       ("standard" if standardize else "none") + "'.")
    write_csv(out / "archetype-evaluation.csv", evaluation)
    add("Overview", "Archetype count evaluation", "Tables B.1–B.2", reason=None,
        note="archetype-evaluation.csv contains every count. Choose K using variance explained and stability; "
             "the paper provides no universal automatic selection threshold.")
    entries[-1].update(status="generated", table="archetype-evaluation.csv")
    coverage = {"title": study["title"], "settings": settings, "figures": entries,
                "scope": "Analysis figures for the supplied models and layers, using the paper's metrics."}
    write_json(out / "figure_manifest.json", coverage)
    study["status"] = "complete"
    write_json(out / "study.json", study)
    return out / "figures"
