"""Metrics using the definitions in equations (2)--(4) of the paper."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def variance_explained(x, reconstruction):
    denominator = np.square(x).sum()
    if denominator == 0:
        raise ValueError("Variance explained is undefined for an all-zero matrix")
    return float(1 - np.square(x - reconstruction).sum() / denominator)


def _loadings(s):
    s = np.asarray(s, dtype=float)
    if s.ndim != 2 or s.shape[1] == 0 or not np.isfinite(s).all():
        raise ValueError("Loadings must be a finite K by N matrix")
    if (s < -1e-8).any() or not np.allclose(s.sum(axis=0), 1, atol=1e-6):
        raise ValueError("Loading columns must be nonnegative and sum to one")
    return np.maximum(s, 0)


def _mutual_information(s, t):
    joint = s @ t.T / s.shape[1]
    independent = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / independent[mask])))


def soft_nmi(s, t):
    """Eq. (3): uses soft loadings, without argmax clustering."""
    s, t = _loadings(s), _loadings(t)
    if s.shape[1] != t.shape[1]:
        raise ValueError("NMI requires the same samples in the same order")
    denominator = _mutual_information(s, s) + _mutual_information(t, t)
    if denominator <= 1e-14:
        return float("nan")  # No self-information; ratio is undefined.
    return float(2 * _mutual_information(s, t) / denominator)


def archetype_consistency(z, other, reference):
    """Eq. (4), with one-to-one minimum squared-distance matching.

    Arrays use samples/archetypes as rows. Both sets must be expressed
    in the same feature coordinate system and scaling.
    """
    if z.shape != other.shape:
        raise ValueError("Archetype matrices must have identical shapes")
    scale = np.var(reference, axis=0).mean()
    if scale == 0:
        raise ValueError("Reference variance is zero")
    cost = cdist(z, other, metric="sqeuclidean") / z.shape[1]
    rows, cols = linear_sum_assignment(cost)
    return float(1 - cost[rows, cols].mean() / scale)
