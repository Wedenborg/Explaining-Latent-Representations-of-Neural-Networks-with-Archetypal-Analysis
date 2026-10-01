# Migration from the research workspace

Source: the author's local `LatentSpace_AA_Representations` repository, read without modification.

The old `LatentSpaceRun.py` calls `src.methods.AALS`; the new pipeline calls the external `daaa` estimator. None of the legacy AA solvers or neural AA layers are vendored here.

`scripts/import_reference.py` selects top-level overview plots and available first/last-layer normalized five-archetype galleries. PNGs are embedded in PDFs, retaining raster resolution. Two top-level NMI CSVs are copied unchanged. [The manifest](artifact_manifest.json) records source-relative paths, SHA-256 checksums, destinations, and conversions. Archived artifacts have not been mapped one-to-one to final published figure numbers.

```sh
python scripts/import_reference.py /path/to/LatentSpace_AA_Representations
```

The import refreshes the curated reference artifacts only. Data, weights, logs, exploratory notebooks, and approximately 140,000 result JSONs are excluded. The original MIT notice is retained in `legacy-LICENSE.txt`.

`paper.pdf` was retrieved from the PMLR-linked URL `https://raw.githubusercontent.com/mlresearch/v307/main/assets/wedenborg26a/wedenborg26a.pdf`. Its CC BY 4.0 notice remains in the PDF.

Archived artifacts and newly computed runs are kept in distinct paths. The maintained optimizer may differ numerically from the original AALS version; migration does not establish exact reproduction.
