"""PDF-only figure exporters."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_pdf(fig, path):
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError("Figures must use a .pdf extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_summary(summary, output):
    data = json.loads(Path(summary).read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for method, marker in [("AA", "o"), ("kmeans", "s")]:
        rows = [r for r in data["runs"] if (r["run"] == "kmeans") == (method == "kmeans")]
        ks = sorted({r["k"] for r in rows})
        values = [[r["ve"] for r in rows if r["k"] == k] for k in ks]
        means, std = np.array([np.mean(v) for v in values]), np.array([np.std(v) for v in values])
        axes[0].plot(ks, means, marker=marker, label=method)
        axes[0].fill_between(ks, means - std, means + std, alpha=.15)
    rows = [r for r in data["stability"] if r["nmi"] is not None]
    ks = sorted({r["k"] for r in rows})
    values = [[r["nmi"] for r in rows if r["k"] == k] for k in ks]
    axes[1].errorbar(ks, [np.mean(v) for v in values], yerr=[np.std(v) for v in values], marker="o")
    axes[0].set_ylabel("Variance explained (Eq. 2)")
    axes[1].set_ylabel("Soft NMI across runs (Eq. 3)")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Number of archetypes / clusters")
        ax.grid(alpha=.2)
    fig.tight_layout()
    save_pdf(fig, output)
