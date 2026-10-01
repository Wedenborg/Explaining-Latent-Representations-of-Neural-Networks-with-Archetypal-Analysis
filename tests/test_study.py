import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from latent_aa.cli import main
from latent_aa.experiment import run
from latent_aa.inputs import discover_model
from latent_aa.paper_figures import nearest_archetypes, nearest_test_neighbors
from latent_aa.figures import generate_figures
from latent_aa.study import consistency_rows, run_study, _config_models


def make_inputs(root, images=True):
    rng = np.random.default_rng(8)
    for split, count in [("train", 16), ("test", 5)]:
        folder = root / split
        folder.mkdir(parents=True)
        np.save(folder / "labels.npy", np.arange(count) % 2)
        features = rng.normal(size=(count, 3))
        np.save(folder / "Layer2.npy", features)
        np.save(folder / "Layer10.npy", features * 1.1 + .3)
        if images:
            for i in range(count):
                Image.new("RGB", (8, 8), (i * 10, 50, 80)).save(folder / f"{i}.png")
            (folder / "images.csv").write_text("path,label\n" + "".join(f"{i}.png,c{i % 2}\n" for i in range(count)))
    return root


def test_full_analysis_and_resume(tmp_path, monkeypatch):
    data = make_inputs(tmp_path / "inputs")
    kwargs = dict(layers=data / "train", test_layers=data / "test", output=tmp_path / "report",
                  counts=[2], qualitative_k=2, repeats=2, subsets=2, max_iter=3,
                  name="Model <&>", neighbors=2, test_examples=2)
    out = run_study(**kwargs)
    study = json.loads((out / "study.json").read_text())
    assert study["status"] == "complete"
    layers = study["models"][0]["layers"]
    assert [l["name"] for l in layers] == ["Layer2", "Layer10"]
    comparisons = layers[0]["consistency"]
    assert sum(r["comparison"] == "full runs" for r in comparisons) == 1
    assert sum(r["comparison"] == "independent subsets" for r in comparisons) == 4
    with np.load(out / "fits" / "Model" / "subset_indices.npz") as indices:
        assert not set(indices["subset0"]) & set(indices["subset1"])
        assert sorted(np.concatenate([indices["subset0"], indices["subset1"]])) == list(range(16))
    manifest = json.loads((out / "figure_manifest.json").read_text())
    generated = [entry for entry in manifest["figures"] if entry["status"] == "generated"]
    for paper in ["1", "2a", "2b", "2c", "3", "4", "5", "6", "7", "D.1", "D.2", "D.3", "C.1", "C.8"]:
        assert any(paper in entry["paper"] for entry in generated)
    assert {entry["paper"] for entry in manifest["figures"] if entry["status"] == "unavailable"} == {"D.4", "D.5"}
    for entry in generated:
        if entry["pdf"]:
            assert (out / entry["pdf"]).read_bytes().startswith(b"%PDF")
    assert not list(out.rglob("*.html"))
    assert not list(out.rglob("*.svg"))
    for path in out.glob("tables/*/*/test-weights.csv"):
        weights = np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:]
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-5)
    summaries = {str(out / l["fit"]): (out / l["fit"] / "summary.json").read_bytes() for l in layers}
    def no_refit(*args, **kwargs):
        pytest.fail("Resume must reuse completed fits")
    monkeypatch.setattr("latent_aa.study.run", no_refit)
    run_study(**kwargs, resume=True)
    for path, expected in summaries.items():
        assert (Path(path) / "summary.json").read_bytes() == expected
    with pytest.raises(ValueError, match="configuration changed"):
        run_study(**{**kwargs, "max_iter": 4}, resume=True)
    np.save(data / "train" / "labels.npy", np.zeros(16, dtype=int))
    with pytest.raises(ValueError, match="changed since fitting"):
        generate_figures(out)


def test_preflight_rejects_bad_layers_without_output(tmp_path):
    data = make_inputs(tmp_path / "inputs", images=False)
    np.save(data / "train" / "Layer10.npy", np.zeros((3, 4)))
    with pytest.raises(ValueError, match="variation"):
        run_study(tmp_path / "report", layers=data / "train", counts=[2], qualitative_k=2)
    assert not (tmp_path / "report").exists()
    np.save(data / "train" / "Layer10.npy", np.arange(12).reshape(3, 4))
    with pytest.raises(ValueError, match="same samples"):
        discover_model("model", data / "train")
    with pytest.raises(SystemExit) as error:
        main(["analyze", "--layers", str(data / "train"), "--output", str(tmp_path / "report")])
    assert error.value.code == 2


def test_config_relative_paths_and_raw_pretrained(tmp_path):
    data = make_inputs(tmp_path / "inputs", images=False)
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = config_dir / "study.json"
    config.write_text(json.dumps({"models": [
        {"name": "Raw", "layers": "../inputs/train", "kind": "pretrained", "scaling": "none"},
        {"name": "Scaled", "layers": "../inputs/train", "compare_layers": False}]}))
    models = _config_models(config)
    assert models[0].layers[0].features == (data / "train" / "Layer2.npy").resolve()
    assert not models[0].standardize and models[0].kind == "pretrained"
    assert not models[1].compare_layers
    fitted = run(models[0].layers[0].features, tmp_path / "raw-fit", [2], max_iter=2, standardize=False)
    with np.load(fitted / "scaler.npz") as scaler:
        np.testing.assert_array_equal(scaler["mean"], np.zeros(3))
        np.testing.assert_array_equal(scaler["scale"], np.ones(3))


def test_unlabeled_test_projection(tmp_path):
    rng = np.random.default_rng(6)
    np.save(tmp_path / "train.npy", rng.normal(size=(10, 3)))
    np.save(tmp_path / "test.npy", rng.normal(size=(4, 3)))
    result = run(tmp_path / "train.npy", tmp_path / "fit", [2], repeats=1, max_iter=3,
                 test_features=tmp_path / "test.npy")
    s = np.load(result / "k2_run0_test_S.npy")
    assert s.shape == (2, 4)
    np.testing.assert_allclose(s.sum(axis=0), 1, atol=1e-5)
    summary = json.loads((result / "summary.json").read_text())
    assert "latent_knn_accuracy" not in summary["runs"][0]


def test_subset_consistency_restores_shared_coordinates(tmp_path):
    reference = np.array([[-2., -3.], [-1., -1.], [1., 1.], [2., 3.]])
    target = np.array([[-2., -3.], [2., 3.]])
    scalers = [(np.array([0., 0.]), np.array([2., 3.])),
               (np.array([4., 7.]), np.array([.5, 6.])),
               (np.array([-9., 2.]), np.array([4., .25]))]
    dirs = []
    for i, (mean, scale) in enumerate(scalers):
        folder = tmp_path / f"fit{i}"
        folder.mkdir()
        np.savez(folder / "scaler.npz", mean=mean, scale=scale)
        for r in range(2):
            np.savez(folder / f"k2_run{r}.npz", Z=((target - mean) / scale).T[:, ::-1 if r else 1])
        dirs.append(folder)
    rows = consistency_rows(dirs[0], dirs[1:], reference, 2, 2)
    assert len(rows) == 5
    assert all(r["similarity"] == pytest.approx(1) for r in rows)


def test_neighbors_use_weights_not_polygon_coordinates():
    s = np.array([[1., 0., .5], [0., 1., .5]])
    np.testing.assert_array_equal(nearest_archetypes(s, 2), [[0, 2], [1, 2]])
    test = np.array([[.9], [.1]])
    np.testing.assert_array_equal(nearest_test_neighbors(s, test, [0], 2), [[0, 2]])
