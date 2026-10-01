"""Fit the external estimator and evaluate saved neural features."""
from importlib.metadata import version
from pathlib import Path
import hashlib
import itertools
import json
import time

import numpy as np
import torch
from daaa import ArchetypalAnalysis
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from .metrics import soft_nmi, variance_explained


def load_features(path):
    x = np.load(path, allow_pickle=False)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Features must be a finite samples-by-features .npy matrix")
    return np.asarray(x, dtype=np.float64)


def load_labels(path, samples):
    y = np.load(path, allow_pickle=False)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or len(y) != samples:
        raise ValueError("Labels must contain one value per feature row")
    if y.dtype.kind not in "biufUS" or (y.dtype.kind in "f" and not np.isfinite(y).all()):
        raise ValueError("Labels must be finite numbers or strings")
    return y


def run(features, output, counts, repeats=10, seed=1996, max_iter=1000,
        labels=None, test_features=None, test_labels=None, standardize=True, progress=None):
    if repeats < 1 or max_iter < 1:
        raise ValueError("Repeats and max_iter must be positive")
    counts = sorted(set(counts))
    raw = load_features(features)
    if not counts or min(counts) < 2 or max(counts) > len(raw):
        raise ValueError("Archetype counts must be between 2 and the number of samples")
    y = None if labels is None else load_labels(labels, len(raw))
    if test_labels is not None and (test_features is None or y is None):
        raise ValueError("Test evaluation requires training labels, test features and test labels")
    scaler = StandardScaler(with_mean=standardize, with_std=standardize).fit(raw)
    x = scaler.transform(raw)
    if np.var(raw, axis=0).sum() == 0:
        raise ValueError("Features contain no variation")
    xt = torch.as_tensor(x.T.copy(), dtype=torch.float64)
    test = yt = None
    if test_features is not None:
        test = scaler.transform(load_features(test_features))
        if test_labels is not None:
            yt = load_labels(test_labels, len(test))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "scaler.npz",
                        mean=scaler.mean_ if standardize else np.zeros(raw.shape[1]),
                        scale=scaler.scale_ if standardize else np.ones(raw.shape[1]))
    rows, stability = [], []
    for k in counts:
        if progress is not None:
            progress(f"  Fitting {k} archetypes ({repeats} initializations)", flush=True)
        solutions = []
        for repeat in range(repeats):
            model = ArchetypalAnalysis(n_archetypes=k, distribution="frobenius",
                                      max_iter=max_iter, seed=seed + repeat, device="cpu")
            start = time.perf_counter()
            model.fit(xt)
            elapsed = time.perf_counter() - start
            c, s = model.C_.detach().cpu().numpy(), model.S_.detach().cpu().numpy()
            z = x.T @ c
            np.savez_compressed(out / f"k{k}_run{repeat}.npz", C=c, S=s, Z=z,
                                loss=np.asarray(model.loss_history_))
            row = {"k": k, "run": repeat, "seed": seed + repeat,
                   "seconds": elapsed, "ve": variance_explained(x.T, z @ s),
                   "sse": float(np.square(x.T - z @ s).sum())}
            if y is not None:
                classes, inverse = np.unique(y, return_inverse=True)
                onehot = np.eye(len(classes))[inverse].T
                row["class_nmi"] = soft_nmi(s, onehot)
                perm = np.random.default_rng(seed + repeat).permutation(len(y))
                row["permuted_class_nmi"] = soft_nmi(s, onehot[:, perm])
            if test is not None:
                st = model.transform(torch.as_tensor(test.T.copy(), dtype=torch.float64),
                                     PC=torch.as_tensor(z, dtype=torch.float64)).detach().cpu().numpy()
                np.save(out / f"k{k}_run{repeat}_test_S.npy", st)
                if yt is not None:
                    neighbors = min(5, len(y))
                    row["simplex_knn_accuracy"] = KNeighborsClassifier(neighbors).fit(s.T, y).score(st.T, yt)
                    row["latent_knn_accuracy"] = KNeighborsClassifier(neighbors).fit(x, y).score(test, yt)
            rows.append(row)
            solutions.append(s)
        for a, b in itertools.combinations(range(repeats), 2):
            stability.append({"k": k, "run1": a, "run2": b, "nmi": soft_nmi(solutions[a], solutions[b])})
        km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(x)
        rows.append({"k": k, "run": "kmeans", "sse": float(km.inertia_),
                     "ve": variance_explained(x, km.cluster_centers_[km.labels_])})
    metadata = {"features": str(Path(features).resolve()),
                "features_sha256": hashlib.sha256(Path(features).read_bytes()).hexdigest(),
                "shape": list(raw.shape), "counts": counts, "repeats": repeats,
                "seed": seed, "max_iter": max_iter,
                "standardization": "training feature mean/std" if standardize else "none",
                "inputs": {name: {"path": str(Path(path).resolve()),
                                    "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                           for name, path in [("labels", labels), ("test_features", test_features),
                                              ("test_labels", test_labels)] if path is not None},
                "estimator_params": model.get_params(),
                "packages": {p: version(p) for p in ["distribution-agnostic-archetypal-analysis", "torch", "numpy", "scikit-learn"]}}
    # JSON represents undefined NMI as null, rather than nonstandard NaN.
    for row in rows + stability:
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
    (out / "summary.json").write_text(json.dumps({"metadata": metadata, "runs": rows,
                                                   "stability": stability}, indent=2), encoding="utf-8")
    return out
