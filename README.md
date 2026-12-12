# Interpreting nonlinear chemical-space maps

Identify chemical groups on Morgan-fingerprint UMAP maps, then compare common and characteristic structural patterns. Decision trees provide complementary scaffold/property conditions when a single structural rule is insufficient. No experimental endpoint labels are used.

## Run

Use Python 3.12.14 and the pinned requirements. From the repository root:

```bash
uv python install 3.12.14
uv venv --python 3.12.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/jupyter lab
```

Alternatively, create a Python 3.12.14 virtual environment with `python -m venv .venv`, activate it, install `requirements.txt`, and run `jupyter lab`.

Docker (optional):

```bash
docker build -t chemical-space .
docker run --rm -p 127.0.0.1:8888:8888 -v "$PWD/results:/work/results" chemical-space
```

Open the JupyterLab URL from the terminal. Run all cells of `notebooks/Chemical_Space_Interpretation.ipynb` (BBBP), followed by `notebooks/Chemical_Space_Interpretation_SI.ipynb` (14 other datasets). Only the dataset lists differ. Internet access is required for the public input files. All analyses start from the original structures and freshly computed UMAP; no saved embedding is used. MCS/SHAP comparisons add computational cost, particularly in the supplementary collections.

For unattended execution on a server with the environment already installed:

```bash
bash run_all.sh
```

Use `bash run_all.sh --push` to commit and push only the result files after successful completion (requires configured Git authentication). For an SSH session, use `nohup bash run_all.sh > ~/chemical-space.log 2>&1 < /dev/null &`. Executed notebook copies are temporary.

## Analysis

- Select unique, non-isomeric connectivity parents using RDKit (largest carbon-containing fragment, or largest fragment otherwise). Sample at most 20,000 parents using seed 42. Compute binary Morgan fingerprints (radius 2, 2,048 bits).
- UMAP: Jaccard distance, 25 neighbors, minimum distance 0, two dimensions, seed 42, one thread. DBSCAN: radius 0.25 on commonly scaled coordinates, minimum 15 samples. Nonfinite embeddings and noise are excluded from classification and reported separately.
- **MCS rules:** RDKit FMCS, 50% support among **all** training members of each group (no subsampling), ring-to-ring and complete rings, 3600-second timeout per group and fit. Verify that each returned SMARTS matches at least half of the search group. Record the search size, elapsed time, actual support and completion status. On timeout, a valid best-so-far SMARTS is retained only for provisional evaluation, not asserted to be maximal. This MCS baseline is inspired by De Jesus Silva et al.; an empty or below-witness result remains unresolved. The 3600-second limit is set in `core/structural_compare.py` (`MCS_TIMEOUT`); increasing it may improve completion but can make the study much slower.
- **Single-scaffold rules:** choose one Murcko-derived typed or generic query (or no-ring indicator) per group by maximum training one-vs-rest F1. Candidates require at least three training origins, ten matches and ten nonmatches. Measure prevalence in the group and outside it; an exclusive match is relative to the analyzed collection, not to all chemical space.
- **SHAP fragment rules:** MoVIZ-inspired comparison, not the original KNIME workflow. Fit a multiclass random forest on Morgan bits (64 trees, depth 8, minimum leaf 5, seed 42); compute tree-path-dependent SHAP on up to 64 training members per group. Rank eligible bits by mean signed SHAP contribution when present (absent bits contribute zero to this ranking). Choose the most frequent molecular environment associated with the highest positive bit in the sampled group, then evaluate the representative fragment SMARTS by actual substructure matching. Hashed bits can represent multiple environments; the bit ID and observed environment count are reported. The random forest's score is separate from the fragment-rule score.
- **Decision trees:** properties alone, scaffolds alone, and both (maximum depth 4, minimum leaf size 10, seed 42). Properties: MolWt, MolLogP, TPSA, HBD, HBA, rotatable bonds, aromatic rings, rings, heteroatoms and fraction sp3. The combined tree is a complementary explanation, not assumed to outperform the single-scaffold rules.

The same five-fold stratified group splits (seed 42; identical Morgan fingerprints kept together) are used for all model comparisons. MCS, scaffold and SHAP fragment selection use training molecules only within each fold. Overlapping structural rules are resolved by training precision, F1, group size and deterministic group ID; unmatched molecules receive the training majority label. The majority classifier is also reported. Pooled held-out accuracy, balanced accuracy and multiclass macro-F1 measure fidelity to fixed map labels. Independent one-vs-rest structural F1 (before conflict resolution) is reported separately. A dataset-level MCS score enters the main comparison only if all training groups were represented and all attempted searches passed the recorded checks. Otherwise the main MCS scores are NA, and best-effort scores appear separately in `provisional_*` columns. Per-group held-out MCS scores are likewise withheld when that group had an incomplete search; a provisional group F1 is retained separately. A non-cancelled empty return is unresolved. A supported complete benzene ring gives an independent six-bond lower bound. Each distinct returned SMARTS from the five training folds and the full group is also tested on the exact input molecules of each fit of that group. A candidate with more bonds and at least 50% support disproves the maximality of the returned pattern. A passing result has survived these checks; larger untested candidates may exist. Candidates from other fits are used only to assess search status. For any zero-bond return still passing the checks, we also enumerate non-ring bonds in its exact input parents. Each distinct combination of endpoint elements, endpoint ring membership and bond order counts once per parent. A one-bond query in at least half of the parents disproves a zero-bond maximum. The most frequent query and its hit count are recorded even when support is below the threshold. Full-fit structural drawings use all assigned molecules; descriptive prevalence outside a group includes unassigned molecules. The sensitivity check retains the original combined-tree evaluation under UMAP seeds 0 and 1 and DBSCAN radii 0.15–0.35; it does not rerun MCS/SHAP for alternative partitions.

## Outputs

Each dataset generates the following summaries and audit files in `results/<dataset>/`:

| File | Contents |
|---|---|
| `overview.tiff` | 350 dpi, lossless LZW: UMAP, combined tree, horizontal macro-F1 bars, and all groups' MCS/scaffold/SHAP patterns |
| `metrics.csv` | Classification scores for all eight models, independent structural-rule macro-F1, MCS completion counts and provisional scores, counts and source hash |
| `cluster_scaffold_summary.csv` | Full-fit query definitions, in/out prevalence, precision, F1, held-out binary scores, MCS search size, support, elapsed time, status and fold timeout counts, tree recall and original-space checks |
| `sensitivity.csv` | Partition and combined-tree sensitivity |
| `audit_members.csv.gz` | Parent structures, analysis indices, map groups and folds |
| `structure_audit.csv.gz` | Ordered FMCS inputs, raw return, prior and revised status, benzene count and supported cross-fit witnesses. Paired bit and SMARTS prevalence, F1 and disagreement on the same test rows |

BBBP also produces `scaffold_stability.csv`; SIDER produces `tree_changes.csv`. In `cluster_scaffold_summary.csv`, `contrast` flags candidates whose inside prevalence does not exceed outside prevalence. Pooled held-out raw bit and converted SMARTS results use identical folds and can be compared through the `cv_bit_*` and `cv_*` columns on SHAP rows. The bit is an encoding diagnostic, not a ninth classifier. On a fresh run, inspect these files before interpreting method differences.

Standalone article figures and tables are generated in `results/manuscript/`:

| Output | Contents |
|---|---|
| Figure_1.tiff | BBBP UMAP and DBSCAN groups |
| Figure_2.tiff | BBBP MCS, single-scaffold and SHAP fragment patterns |
| Figure_3.tiff | BBBP combined tree and split-query structures |
| Figure_4.tiff | Horizontal cross-dataset Macro-F1 comparison |
| Table_1.csv | Collection and map counts |
| Table_2.csv | BBBP model comparison |
| Table_S1.csv | All model metrics and search settings |
| Table_S2.csv | All structural rules and prevalence/held-out scores |
| Table_S3.csv | All sensitivity results |
| Table_S4.csv | MCS completion and timeout counts |

The 14 non-BBBP overview TIFFs serve as supplementary figures (in notebook dataset order). Figure_4 and the tables are created only after all 15 datasets have matching MCS settings and the BBBP standalone figures exist. Source downloads are temporary. The ordered analysis indices and parent SMILES are retained for reproducing the searches. Downloads and intermediate computations use an automatically removed temporary directory. Notebook tables and image previews are shown inline. Generic scaffold queries ignore atom and bond types; their drawings describe topology only. Exact scaffold matching is reconstructed from the saved scaffold SMILES and query type, not SMARTS alone. MCS and SHAP fragments use their reported SMARTS; drawings show an actual within-group match, not all SMARTS constraints. MCS search can remain incomplete even with a 3600-second budget, especially in large, diverse groups. Inspect search status and timeout counts before interpreting comparisons. NA is not zero performance. Increase the budget uniformly and rerun if necessary; do not choose time limits based on which method scores higher. The cross-dataset figure and tables require matching MCS settings. A dataset may take many hours: up to six searches per group (five validation folds plus full fit), each capped at 3600 seconds, in addition to the other analyses.

## Data and limitations

BBBP, BACE, ClinTox, SIDER, Tox21, ToxCast, ESOL, FreeSolv, Lipophilicity, HIV, MUV, PCBA, QM7, QM8 and QM9 are obtained from the DeepChem/MoleculeNet distributions specified in `core/acquire_datasets.py`. Five larger collections are sampled. PDBbind is excluded following the prior trial with no assigned groups; QM7b is outside the scope because its inspected distribution lacks explicit bonds. Dataset labels are unused. Collection overlap limits independence. Exact UMAP and time-limited MCS results can differ across environments. The results characterize the chosen partition, not prospective classification, causal mechanisms or improved active learning. The time-limited MCS and RF/SHAP implementations compare interpretive strategies; they are not head-to-head benchmarks of complete prior software.

References: Wu et al., *Chem. Sci.* 2018, [MoleculeNet](https://doi.org/10.1039/C7SC02664A); Moreira-Filho et al., *J. Cheminform.* 2024, [MoVIZ](https://doi.org/10.1186/s13321-024-00894-1); De Jesus Silva et al., *Helv. Chim. Acta* 2026, [Mapping Alkyne Chemical Space](https://doi.org/10.1002/hlca.202500166). Final article citation and archive DOI: to be added at release.
