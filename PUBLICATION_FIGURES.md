# Publication figures

This update preserves the 3,600-second MCS settings and existing dataset results.
Run from the repository root, with the analysis environment active:

```bash
.venv/bin/python prepare_manuscript.py
.venv/bin/python prepare_manuscript.py --render
```

The first command checks all 15 datasets, MCS search settings and search status,
and the manuscript outputs. The second rebuilds the BBBP map and tree in a
temporary directory, checks source hash, counts, class sizes and grouped-CV
metrics against saved results, and regenerates Figures 1–4 and Tables 1–2/S1–S4.
No MCS or SHAP-fragment search is repeated. Use the original analysis
environment if reconstruction fails the checks. Matching summary metrics do not
establish pointwise identity of the reconstructed embedding.

All four main figures are 174 mm wide, 600 dpi TIFFs with LZW compression.
Figure 1: UMAP groups and single-scaffold rules.
Figure 2: full-fit structural patterns (MCS / single-scaffold / SHAP fragment).
Figure 3: combined tree and scaffold splits.
Figure 4: grouped-CV macro-F1 across datasets; unavailable results are marked ×.
Figure 2 shows full-fit target F1, not held-out F1. MCS timeout results are
provisional, not complete searches. Generic drawings depict connectivity only.
Figures and tables are saved in `results/manuscript/`.

Existing per-dataset SI overviews remain independent 350 dpi TIFFs. To add
vertical spacing to old-format overviews (without recomputation), optionally run:

```bash
.venv/bin/python reflow_overviews.py
```

The script recognizes the already-spaced layout and skips it. It leaves all
dataset CSVs unchanged. Subsequent notebook runs use the revised figure code.
