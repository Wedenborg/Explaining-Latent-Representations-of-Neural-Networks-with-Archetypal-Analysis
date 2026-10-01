"""Import selected legacy artifacts without importing the legacy AA solver.

Usage: python scripts/import_reference.py PATH_TO_LEGACY_REPO
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    root = Path(__file__).resolve().parents[1]
    artifacts = []
    # Overview plots, plus the first/last-layer qualitative galleries.
    paths = list((source / "figures").glob("*.png")) + list((source / "plots").glob("*.png"))
    for dataset in ["cub", "organcmnist"]:
        for model, last in [("vit", 12), ("dino", 12), ("resnet", 5)]:
            for layer in [1, last]:
                paths.extend((source / "plots").rglob(f"{dataset}_{model}_norm_layer{layer}_5arcs.png"))
    for path in sorted(set(paths)):
        destination = root / "figures" / "reference" / path.relative_to(source).with_suffix(".pdf")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            image.convert("RGB").save(destination, "PDF", resolution=300)
        artifacts.append({"source": path.relative_to(source).as_posix(),
                          "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "destination": destination.relative_to(root).as_posix(),
                          "conversion": "Raster PNG embedded in PDF at 300 dpi; no new experiment"})
    for name in ["nmi_results_cub_split0.csv", "nmi_results_organcmnist_split0.csv"]:
        path = source / name
        destination = root / "results" / "reference" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        artifacts.append({"source": name, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "destination": destination.relative_to(root).as_posix(), "conversion": "Unmodified CSV"})
    shutil.copyfile(source / "LICENSE", root / "docs" / "legacy-LICENSE.txt")
    (root / "docs" / "artifact_manifest.json").write_text(
        json.dumps({"source_repository": "LatentSpace_AA_Representations",
                    "artifacts": artifacts}, indent=2), encoding="utf-8")
    print(f"Imported {len(artifacts)} artifacts")


if __name__ == "__main__":
    main()
