import json
import numpy as np
import pytest
from latent_aa.metrics import soft_nmi, variance_explained, archetype_consistency
from latent_aa.experiment import run
from latent_aa.plotting import plot_summary, save_pdf


def test_paper_metrics():
    s = np.array([[.9, .8, .2, .1], [.1, .2, .8, .9]])
    assert soft_nmi(s, s[::-1]) == pytest.approx(1)
    assert np.isnan(soft_nmi(np.ones((2, 4)) / 2, np.ones((2, 4)) / 2))
    x = np.array([[0., 1.], [2., 3.]])
    assert variance_explained(x, x) == 1
    assert archetype_consistency(x, x[::-1], x) == 1


def test_external_model_and_held_out_projection(tmp_path):
    rng = np.random.default_rng(5)
    train, test = rng.normal(size=(24, 4)), rng.normal(size=(6, 4))
    for name, array in [("train", train), ("test", test),
                        ("labels", np.arange(24) % 2), ("test_labels", np.arange(6) % 2)]:
        np.save(tmp_path / f"{name}.npy", array)
    result = run(tmp_path / "train.npy", tmp_path / "fit", [2], repeats=2, max_iter=5,
                 labels=tmp_path / "labels.npy", test_features=tmp_path / "test.npy",
                 test_labels=tmp_path / "test_labels.npy")
    artifact = np.load(result / "k2_run0.npz")
    assert artifact["C"].shape == (24, 2)
    assert artifact["S"].shape == (2, 24)
    np.testing.assert_allclose(artifact["C"].sum(axis=0), 1, atol=1e-5)
    np.testing.assert_allclose(artifact["S"].sum(axis=0), 1, atol=1e-5)
    scaler = np.load(result / "scaler.npz")
    np.testing.assert_allclose(scaler["mean"], train.mean(axis=0))
    projected = np.load(result / "k2_run0_test_S.npy")
    assert projected.shape == (2, 6)
    np.testing.assert_allclose(projected.sum(axis=0), 1, atol=1e-5)
    data = json.loads((result / "summary.json").read_text())
    assert len(data["stability"]) == 1
    assert 0 <= data["runs"][0]["simplex_knn_accuracy"] <= 1
    plot_summary(result / "summary.json", tmp_path / "figure.pdf")
    assert (tmp_path / "figure.pdf").read_bytes().startswith(b"%PDF")


def test_validation(tmp_path):
    np.save(tmp_path / "bad.npy", np.zeros((8, 3)))
    with pytest.raises(ValueError, match="variation"):
        run(tmp_path / "bad.npy", tmp_path / "out", [2])
    with pytest.raises(ValueError, match=".pdf"):
        save_pdf(None, tmp_path / "plot.png")


def test_explanation_pdf_export(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path
    from PIL import Image
    x = np.array([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    np.save(tmp_path / "features.npy", x)
    np.savez(tmp_path / "scaler.npz", mean=np.zeros(2), scale=np.ones(2))
    c = np.eye(4)[:, :3]
    np.savez(tmp_path / "fit.npz", C=c, Z=x.T @ c, S=np.full((3, 4), 1 / 3))
    for index in range(4):
        Image.new("RGB", (8, 8), color=(index * 60, 20, 100)).save(tmp_path / f"{index}.png")
    (tmp_path / "images.csv").write_text("path,label\n" + "".join(f"{i}.png,{i}\n" for i in range(4)))
    monkeypatch.setattr("sys.argv", ["plot_explanations.py", "--features", str(tmp_path / "features.npy"),
                                   "--fit", str(tmp_path / "fit.npz"), "--manifest", str(tmp_path / "images.csv"),
                                   "--output", str(tmp_path / "examples.pdf")])
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/plot_explanations.py"), run_name="__main__")
    for name in ["examples.pdf", "examples_loadings.pdf"]:
        assert (tmp_path / name).read_bytes().startswith(b"%PDF")
