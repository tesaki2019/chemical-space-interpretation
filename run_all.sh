#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != "" && "${1:-}" != "--push" ]]; then
    echo "Usage: bash run_all.sh [--push]" >&2
    exit 2
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for notebook in Chemical_Space_Interpretation Chemical_Space_Interpretation_SI; do
    .venv/bin/python -m nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=-1 --output-dir="$tmp" "notebooks/$notebook.ipynb"
done
for file in Figure_{1,2,3,4}.tiff Table_{1,2,S1,S2,S3,S4}.csv; do
    test -s "results/manuscript/$file"
done
.venv/bin/python prepare_manuscript.py
echo "Completed: all datasets and manuscript figures/tables."
if [[ "${1:-}" == "--push" ]]; then
    git add -f -- results/*/overview.tiff results/*/metrics.csv \
        results/*/cluster_scaffold_summary.csv results/*/sensitivity.csv \
        results/manuscript/Figure_{1,2,3,4}.tiff results/manuscript/Table_{1,2,S1,S2,S3,S4}.csv
    git add -f -- results/*/audit_members.csv.gz results/*/structure_audit.csv.gz results/bbbp/scaffold_stability.csv results/sider/combined_tree_paths.csv
    git add -u -- results
    if ! git diff --cached --quiet; then
        git commit -m "Reproduce chemical-space results with 3600 s MCS budget"
    fi
    git push
fi
