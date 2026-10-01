"""Extract pooled hidden states from a Hugging Face vision checkpoint.

Manifest CSV: path,label with image paths relative to the CSV directory.
Use a fine-tuned checkpoint for paper experiments. No model training occurs.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", default="main", help="Prefer an immutable checkpoint commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    if not records or not {"path", "label"}.issubset(records[0]):
        parser.error("Manifest must contain path,label columns and at least one image")
    processor = AutoImageProcessor.from_pretrained(args.checkpoint, revision=args.revision)
    model = AutoModelForImageClassification.from_pretrained(args.checkpoint, revision=args.revision)
    model.to(args.device).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    features = None
    for start in range(0, len(records), args.batch_size):
        images = []
        for row in records[start:start + args.batch_size]:
            with Image.open(args.manifest.parent / row["path"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            hidden = model(**inputs, output_hidden_states=True).hidden_states
        if features is None:
            features = [[] for _ in hidden]
        for index, state in enumerate(hidden):
            if state.ndim == 4:
                pooled = state.mean(dim=(2, 3))
            elif state.ndim == 3:
                pooled = state[:, 1:].mean(dim=1)  # Exclude CLS token.
            else:
                raise ValueError(f"Unsupported hidden state shape: {state.shape}")
            features[index].append(pooled.cpu().numpy())
    for index, chunks in enumerate(features):
        np.save(args.output / f"Layer{index}.npy", np.concatenate(chunks))
    np.save(args.output / "labels.npy", np.array([r["label"] for r in records]))
    with (args.output / "images.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label"])
        writer.writeheader()
        writer.writerows({"path": str((args.manifest.parent / r["path"]).resolve()), "label": r["label"]}
                        for r in records)
    (args.output / "samples.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (args.output / "metadata.json").write_text(json.dumps({
        "checkpoint": args.checkpoint, "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "manifest": str(args.manifest.resolve()), "pooling": "spatial mean or patch mean excluding CLS",
        "layers": len(features), "samples": len(records)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
