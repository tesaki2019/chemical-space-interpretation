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

## What the notebooks measure

The analysis runs separately on each collection. After standardization and deduplication, up to 20,000 parent structures are sampled with seed 42. UMAP maps binary Morgan fingerprints (radius 2, 2,048 bits) using Jaccard distance, 25 neighbors, minimum distance 0 and seed 42. DBSCAN finds groups on the commonly scaled coordinates (radius 0.25, minimum 15 samples).

### One structural pattern per group

| Rule | How the training molecules determine the pattern |
|---|---|
| Single-scaffold | Choose the eligible query with the highest one-versus-rest F1. Typed Murcko queries retain atom and bond types. Generic queries match ring and linker connectivity. A separate indicator covers molecules with no ring scaffold. Candidates require three training origins, ten matches and ten nonmatches. |
| MCS | RDKit FMCS searches for a connected substructure in at least half of the training members of the group. Each fit uses all group members and has a 3,600-second limit. |
| SHAP fragment | A random forest fitted to Morgan bits supplies signed SHAP values. Select a bit with a positive contribution within the training group and match the SMARTS of its representative environment. This comparison uses the fragment-selection idea from MoVIZ. |

Read the **inside and outside prevalence** together. Inside prevalence measures coverage. Outside prevalence shows how often the pattern also occurs in the rest of this collection. The full-collection outside count includes unassigned molecules. Held-out results use assigned molecules only.

All three rules use the same five stratified folds, keeping identical fingerprints together (seed 42). Each fold selects patterns on its training molecules. The map groups remain fixed.

1. **Group-wise binary F1** evaluates whether a molecule matches the rule for one group. The collection summary averages the group F1 values with equal weight.
2. **Multiclass macro-F1** evaluates the final assignment of one group per molecule. Overlapping matches are resolved by training precision, F1, group size and then group ID. A molecule with no match receives the most frequent training label.

MCS scores affected by incomplete searches are reported in columns prefixed with `provisional_`. The audit records timeouts, empty or invalid queries and larger supported candidates identified by benzene, cross-fold or non-ring-bond checks. Passing these checks does not establish maximality. The SHAP bit and the converted SMARTS are also evaluated on the same held-out molecules to show the effect of the conversion.

### Complementary combined tree

A depth-four decision tree uses eligible scaffold indicators and ten molecular descriptors (minimum leaf size 10, seed 42). Its branches and leaf compositions show where several conditions help describe a group. Group-specific held-out recall and the tree's overall multiclass macro-F1 are reported separately. The tree is fitted to the same map labels using the same folds as the rules. It is a separate explanation, not a second stage that corrects a rule prediction.

## Where to find each result

| Result | File under `results/` |
|---|---|
| BBBP map, three sets of structures and combined tree (article figures) | `manuscript/Figure_1.tiff` through `Figure_3.tiff` |
| Included and excluded collections | `manuscript/Table_1.csv` |
| BBBP three-rule comparison | `manuscript/Table_2.csv` |
| The two F1 measures for each rule across 15 collections (supplement) | `manuscript/Figure_4.tiff` and `manuscript/Table_S1.csv` |
| Group-specific structures, inside/outside prevalence, binary F1, tree recall and bit-to-SMARTS checks | `manuscript/Table_S2.csv` |
| Map sensitivity to UMAP seed and DBSCAN radius, and MCS audit totals | `manuscript/Table_S3.csv`, `manuscript/Table_S4.csv` |
| BBBP scaffold stability and SIDER held-out combined-tree paths | `bbbp/scaffold_stability.csv`, `sider/combined_tree_paths.csv` |

Each collection has a 350 dpi `overview.tiff`, `metrics.csv`, `cluster_scaffold_summary.csv` and `sensitivity.csv`. The metrics file includes a row for each structural rule and a separate combined-tree row. The compressed `audit_members.csv.gz` and `structure_audit.csv.gz` files identify the molecules and searches behind the audit. Source downloads and intermediate calculations are temporary.

To check the saved results, run `.venv/bin/python prepare_manuscript.py`. The notebooks regenerate their tables and figures. Full MCS searches on large groups may take many hours.

## Data and limitations

BBBP, BACE, ClinTox, SIDER, Tox21, ToxCast, ESOL, FreeSolv, Lipophilicity, HIV, MUV, PCBA, QM7, QM8 and QM9 are obtained from the DeepChem/MoleculeNet distributions specified in `core/acquire_datasets.py`. Five larger collections are sampled. PDBbind is excluded following the prior trial with no assigned groups; QM7b is outside the scope because its inspected distribution lacks explicit bonds. Dataset labels are unused. Collection overlap limits independence. Exact UMAP and time-limited MCS results can differ across environments. The results characterize the chosen partition, not prospective classification, causal mechanisms or improved active learning. The time-limited MCS and RF/SHAP implementations compare interpretive strategies; they are not head-to-head benchmarks of complete prior software.

References: Wu et al., *Chem. Sci.* 2018, [MoleculeNet](https://doi.org/10.1039/C7SC02664A); Moreira-Filho et al., *J. Cheminform.* 2024, [MoVIZ](https://doi.org/10.1186/s13321-024-00894-1); De Jesus Silva et al., *Helv. Chim. Acta* 2026, [Mapping Alkyne Chemical Space](https://doi.org/10.1002/hlca.202500166). Final article citation and archive DOI: to be added at release.
