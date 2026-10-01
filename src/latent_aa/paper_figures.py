"""Data-driven equivalents of the paper's figure families."""
from pathlib import Path
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


COLORS = ["#176d83", "#c76d38", "#8672ac", "#559c78", "#cf5263"]


def export(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    finally:
        plt.close(fig)
    return path.with_suffix(".pdf")


def stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return (float(np.mean(values)), float(np.std(values))) if values else (np.nan, np.nan)


def decorate(ax, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.15)


def curve(ax, xs, values, label, color=None, linestyle="-"):
    mean, std = np.array([stats(v) for v in values]).T
    ax.plot(xs, mean, "o", linestyle=linestyle, ms=3, label=label, color=color)
    ax.fill_between(xs, mean - std, mean + std, alpha=.12, color=color)


def plot_curves(summaries, names, path):
    fig, axes = plt.subplots(len(summaries), 2, figsize=(9, 2.7 * len(summaries)), squeeze=False)
    for index, (data, name) in enumerate(zip(summaries, names)):
        for method, color in [(False, COLORS[0]), (True, COLORS[1])]:
            rows = [r for r in data["runs"] if (r["run"] == "kmeans") == method]
            counts = sorted({r["k"] for r in rows})
            curve(axes[index, 0], counts, [[r["ve"] for r in rows if r["k"] == k] for k in counts],
                  "k-means" if method else "AA", color)
        counts = data["metadata"]["counts"]
        curve(axes[index, 1], counts, [[r["nmi"] for r in data["stability"] if r["k"] == k]
                                     for k in counts], "Across runs", COLORS[0])
        axes[index, 0].set_title(name, loc="left")
        decorate(axes[index, 0], "Archetypes / clusters", "Variance explained")
        decorate(axes[index, 1], "Archetypes", "Soft NMI across runs")
        axes[index, 0].legend(frameon=False)
    fig.tight_layout()
    return export(fig, path)


def plot_consistency(layers, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for comparison, color in [("full runs", COLORS[0]), ("independent subsets", COLORS[1])]:
        if any(r["comparison"] == comparison for layer in layers for r in layer["consistency"]):
            curve(ax, range(len(layers)), [[r["similarity"] for r in layer["consistency"]
                                           if r["comparison"] == comparison] for layer in layers],
                  comparison.capitalize(), color)
    ax.set_xticks(range(len(layers)), [l["name"] for l in layers], rotation=45, ha="right")
    decorate(ax, "Layer", "Archetype consistency (Eq. 4)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return export(fig, path)


def plot_class_nmi(summaries, names, k, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for key, label, color in [("class_nmi", "True labels", COLORS[0]),
                              ("permuted_class_nmi", "Shuffled labels", COLORS[1])]:
        curve(ax, range(len(names)), [[r.get(key) for r in d["runs"] if r["run"] != "kmeans" and r["k"] == k]
                                      for d in summaries], label, color)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    decorate(ax, "Layer", f"Class–simplex NMI · K = {k}")
    ax.legend(frameon=False)
    fig.tight_layout()
    return export(fig, path)


def plot_accuracy(summaries, names, k, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for key, label, color in [("latent_knn_accuracy", "Latent features", COLORS[1]),
                              ("simplex_knn_accuracy", f"Archetype weights · K = {k}", COLORS[0])]:
        curve(ax, range(len(names)), [[r.get(key) for r in d["runs"] if r["run"] != "kmeans" and r["k"] == k]
                                      for d in summaries], label, color)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    decorate(ax, "Layer", "Held-out 5-neighbor accuracy")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False)
    fig.tight_layout()
    return export(fig, path)


def plot_layer_matrix(layers, comparisons, path):
    names = [l["name"] for l in layers]
    matrix = np.full((len(names), len(names)), np.nan)
    for i, left in enumerate(names):
        for j, right in enumerate(names):
            rows = [r["similarity"] for r in comparisons if {r["layer1"], r["layer2"]} == {left, right}]
            if rows:
                matrix[i, j] = stats(rows)[0]
    fig, ax = plt.subplots(figsize=(max(5, len(names) * .4), max(4.5, len(names) * .4)))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    values = matrix[np.isfinite(matrix)]
    im = ax.imshow(matrix, cmap=cmap, vmin=min(0, float(values.min())), vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Consistency across layers · mean across run pairs")
    fig.colorbar(im, ax=ax, label="Archetype consistency (Eq. 4)")
    fig.tight_layout()
    return export(fig, path)


def image_array(record, size=160):
    with Image.open(record["path"]) as image:
        image = image.convert("RGB")
        image.thumbnail((size, size))
        return np.asarray(image).copy()


def nearest_archetypes(s, neighbors):
    """Euclidean distance in full K-dimensional weight space, never the 2D display."""
    return np.argsort(cdist(np.eye(s.shape[0]), s.T), axis=1)[:, :neighbors]


def plot_archetype_images(s, records, neighbors, title, path):
    nearest = nearest_archetypes(s, neighbors)
    fig, axes = plt.subplots(len(nearest), nearest.shape[1], squeeze=False,
                             figsize=(nearest.shape[1] * 1.55, len(nearest) * 1.55))
    for archetype, indices in enumerate(nearest):
        for column, index in enumerate(indices):
            ax = axes[archetype, column]
            ax.imshow(image_array(records[index]))
            ax.set_title(f"A{archetype + 1} · #{index} {records[index]['label']}", fontsize=8)
            ax.axis("off")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return export(fig, path)


def vertices(k):
    angles = np.linspace(0, 2 * np.pi, k, endpoint=False) + np.pi / 2
    return np.column_stack([np.cos(angles), np.sin(angles)])


def polygon(ax, s, labels=None):
    v = vertices(s.shape[0])
    xy = s.T @ v
    if labels is None:
        ax.scatter(*xy.T, s=7, alpha=.25, color=COLORS[0], rasterized=True)
    else:
        classes, codes = np.unique(labels, return_inverse=True)
        colors = plt.get_cmap("tab20")(np.arange(len(classes)) % 20)
        for code, label in enumerate(classes):
            mask = codes == code
            ax.scatter(*xy[mask].T, s=7, alpha=.4, color=colors[code],
                       label=str(label) if len(classes) <= 12 else None, rasterized=True)
        if len(classes) <= 12:
            ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7,
                      markerscale=2, frameon=False)
    ax.plot(*np.vstack([v, v[0]]).T, color="#59626b", lw=.8)
    for index, point in enumerate(v):
        ax.annotate(f"A{index + 1}", point * 1.08, ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
    ax.axis("off")
    return v


def thumbnail(ax, record, point, zoom=.4, frame_color=None):
    kwargs = {"edgecolor": frame_color or "#ffffff", "linewidth": 2}
    ax.add_artist(AnnotationBbox(OffsetImage(image_array(record, 100), zoom=zoom), point,
                                frameon=frame_color is not None, bboxprops=kwargs))


def plot_simplex(s, labels, records, title, path):
    fig, ax = plt.subplots(figsize=(7.8, 6.5))
    v = polygon(ax, s, labels)
    if records is not None:
        nearest = nearest_archetypes(s, 1)[:, 0]
        for i, index in enumerate(nearest):
            thumbnail(ax, records[index], v[i] * 1.36)
        # Show the closest training example to every pairwise midpoint in weight space.
        for i, j in itertools.combinations(range(len(v)), 2):
            target = (np.eye(len(v))[i] + np.eye(len(v))[j]) / 2
            nearest_midpoint = np.argmin(np.linalg.norm(s.T - target, axis=1))
            point = (v[i] + v[j]) / 2
            thumbnail(ax, records[nearest_midpoint], point, zoom=.24)
    ax.set_title(title)
    fig.text(.5, .025, "Polygon projection of K-dimensional weights; distances may be distorted for K > 3.",
             ha="center", fontsize=8)
    return export(fig, path)


def choose_test_examples(labels, samples, count):
    count = min(samples, count)
    if labels is None:
        return np.arange(count)
    # Pick diverse classes first, then fill with the earliest remaining samples.
    _, first = np.unique(labels, return_index=True)
    chosen = sorted(first.tolist())[:count]
    chosen.extend(i for i in range(samples) if i not in chosen)
    return np.array(chosen[:count])


def plot_test_simplex(s, st, labels, records, test_records, selected, title, path):
    fig = plt.figure(figsize=(9, 8))
    layout = fig.add_gridspec(2, len(selected), height_ratios=[5, 1])
    ax = fig.add_subplot(layout[0, :])
    v = polygon(ax, st, labels)
    if records is not None:
        for i, index in enumerate(nearest_archetypes(s, 1)[:, 0]):
            thumbnail(ax, records[index], v[i] * 1.36)
    xy = st.T @ v
    if labels is not None:
        _, class_codes = np.unique(labels, return_inverse=True)
    for position, index in enumerate(selected):
        color = plt.get_cmap("tab20")(class_codes[index] % 20) if labels is not None else COLORS[position % len(COLORS)]
        ax.scatter(*xy[index], marker="X", s=130, color=color, edgecolor="white", linewidth=1, zorder=5)
        ax.annotate(f"T{index}", xy[index], xytext=(6, 5), textcoords="offset points", color=color)
        image_ax = fig.add_subplot(layout[1, position])
        if test_records is not None:
            image_ax.imshow(image_array(test_records[index]))
            image_ax.add_patch(Rectangle((0, 0), 1, 1, transform=image_ax.transAxes,
                                         fill=False, edgecolor=color, linewidth=3))
        image_ax.set_title(f"T{index}", color=color)
        image_ax.axis("off")
    ax.set_title(title)
    fig.text(.5, .01, "Test weights use fixed training archetypes. Polygon distances may be distorted for K > 3.",
             ha="center", fontsize=8)
    return export(fig, path)


def nearest_test_neighbors(s, st, selected, count):
    return NearestNeighbors(n_neighbors=min(count, s.shape[1])).fit(s.T).kneighbors(st[:, selected].T,
                                                                                  return_distance=False)


def plot_test_neighbors(s, st, records, test_records, selected, count, title, path):
    nearest = nearest_test_neighbors(s, st, selected, count)
    fig, axes = plt.subplots(len(selected), nearest.shape[1] + 1, squeeze=False,
                             figsize=(1.7 * (nearest.shape[1] + 1), 1.7 * len(selected)))
    for row, index in enumerate(selected):
        for col, (record, label) in enumerate([(test_records[index], f"Test #{index}")] +
                                            [(records[n], f"Train #{n}") for n in nearest[row]]):
            axes[row, col].imshow(image_array(record))
            axes[row, col].set_title(f"{label}\n{record['label']}", fontsize=8)
            axes[row, col].axis("off")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    return export(fig, path)


def plot_test_weights(st, selected, title, path):
    fig, ax = plt.subplots(figsize=(8, max(2.5, len(selected) * .5)))
    im = ax.imshow(st[:, selected].T, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(st.shape[0]), [f"A{i + 1}" for i in range(st.shape[0])])
    ax.set_yticks(range(len(selected)), [f"Test #{i}" for i in selected])
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Archetype weight")
    fig.tight_layout()
    return export(fig, path)


def plot_pipeline(models, settings, path):
    fig, ax = plt.subplots(figsize=(11, 2.5))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    texts = [f"Layer representations\n{len(models)} model(s) · {sum(len(m['layers']) for m in models)} layer(s)\nSamples × features",
             f"Archetypal analysis\n{len(settings['counts'])} counts · K = {min(settings['counts'])}–{max(settings['counts'])}\n{settings['repeats']} initializations",
             "Evaluation\nVariance explained · stability\nSample loadings · held-out projection"]
    for i, text in enumerate(texts):
        left = .015 + i * .335
        ax.add_patch(FancyBboxPatch((left, .23), .30, .54, boxstyle="round,pad=.005",
                                   facecolor="#edf4f5", edgecolor=COLORS[0]))
        ax.text(left + .15, .5, text, ha="center", va="center", fontsize=9)
        if i < 2:
            ax.annotate("", (.342 + i * .335, .5), (.323 + i * .335, .5),
                        arrowprops={"arrowstyle": "->", "color": COLORS[0], "lw": 1.5})
    return export(fig, path)
