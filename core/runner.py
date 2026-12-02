"""Shared workflow and compact report for the two publication notebooks."""
from pathlib import Path
import importlib.metadata as md
import json
import platform
import shutil
import tempfile
import warnings

import pandas as pd
from . import acquire_datasets as ac
from . import study_analysis as sa
from . import plot_study as pl
from . import structural_compare as sc

BASE = Path(__file__).resolve().parents[1]
DATASETS = [item[1] for item in ac.SPECS]
PUBLIC_FILES = ('overview.tiff', 'metrics.csv',
                'cluster_scaffold_summary.csv', 'sensitivity.csv')
ANALYSIS_PACKAGES = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'rdkit',
                     'umap-learn', 'numba', 'matplotlib', 'pillow', 'joblib', 'shap')
PRIMARY = 'scaffold_physchem_d4'
MODEL_NAMES = {'physchem_d4': 'Property-only tree', 'scaffold_only_d4': 'Scaffold-only tree',
               PRIMARY: 'Combined tree', 'scaffold_frequency': 'Single-scaffold rules',
               'majority_baseline': 'Majority baseline', 'mcs_rules': 'MCS rules',
               'shap_fragment_rules': 'SHAP fragment rules', 'shap_rf': 'Random forest (SHAP)'}




def analysis_versions():
    """Report only the Python version and libraries used in the analysis."""
    return pd.DataFrame([('Python', platform.python_version())] +
                        [(p, md.version(p)) for p in ANALYSIS_PACKAGES],
                        columns=['Software', 'Version'])


def combine_sensitivity(work):
    """One tidy table: seed and radius perturbations, with explicit test labels."""
    frames = []
    for file, test, parameter in [('cluster_seed_sensitivity.csv', 'UMAP seed', 'seed'),
                                  ('clustering_eps_sensitivity.csv', 'DBSCAN eps', 'eps')]:
        path = work / file
        if not path.exists():
            continue
        frame = pd.read_csv(path).rename(columns={parameter: 'value', 'ARI_vs_reference_all_rows': 'ARI_all'})
        frame.insert(0, 'test', test)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def publish(work, slug, stats):
    """Export four final files; no raw data or intermediate files in the repository."""
    metrics = pd.read_csv(work / 'model_metrics.csv')
    groups, extra = sc.compare_structures(work)
    # The new scaffold-rule evaluation must agree with the original five-fold model.
    metrics = metrics.merge(extra.drop(columns=['accuracy', 'balanced_accuracy', 'macro_f1']),
                            on='model', how='left')
    metrics = pd.concat([metrics, extra[extra.model != 'scaffold_frequency']], ignore_index=True)
    metrics['cv_status'] = metrics['cv_status'].fillna(metrics.macro_f1.notna().map({True: 'completed', False: 'not_applicable'}))
    metrics['mcs_timeout_seconds'] = sc.MCS_TIMEOUT
    metrics['mcs_search_scope'] = 'all_group_members'
    metrics['mcs_threshold'] = sc.MCS_THRESHOLD
    for key in ('n_raw', 'n_valid', 'n_unique_parents', 'source_sha256'):
        metrics[key] = stats.get(key)
    metrics['n_clusters'] = stats['n_clusters']
    metrics['n_analyzed'] = stats['n_analysed']
    metrics['n_unassigned'] = stats['n_unassigned']
    metrics['n_unembedded'] = stats['n_unembedded']
    report = work / f'{PRIMARY}_class_report.csv'
    if report.exists():
        recall = pd.read_csv(report, index_col=0)['recall']
        groups['tree_oof_recall'] = groups.cluster.astype(str).map(recall)
    checks = work / 'original_space_checks.csv'
    if checks.exists():
        groups = groups.merge(pd.read_csv(checks), on='cluster', how='left', validate='many_to_one')
    sensitivity = combine_sensitivity(work)
    cols = ['model','accuracy','balanced_accuracy','macro_f1','macro_binary_f1', 'n_leaves',
            'cv_status','cv_timeout_count','cv_search_count','cv_incomplete_count','cv_missing_rule_count',
            'provisional_accuracy','provisional_balanced_accuracy','provisional_macro_f1','provisional_macro_binary_f1',
            'mcs_timeout_seconds','mcs_search_scope','mcs_threshold','n_raw','n_valid','n_unique_parents',
            'n_analyzed','n_clusters','n_unassigned','n_unembedded','source_sha256']
    metrics = metrics.reindex(columns=cols)
    metrics.to_csv(work / 'metrics.csv', index=False)
    groups.to_csv(work / 'cluster_scaffold_summary.csv', index=False)
    sensitivity.to_csv(work / 'sensitivity.csv', index=False)
    pl.comparison_overview(pl.load_dataset(BASE, slug, out=work), groups, metrics,
                           work / 'overview', MODEL_NAMES)
    output = BASE / 'results' / slug
    output.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC_FILES:
        shutil.copy2(work / name, output / name)
    for obsolete in ('overview.png', 'overview.pdf'):
        (output / obsolete).unlink(missing_ok=True)
    print(f'  Saved: results/{slug}/ ({len(PUBLIC_FILES)} files)')
    return {'summary': stats, 'metrics': metrics, 'groups': groups,
            'sensitivity': sensitivity, 'output': output}


def run_dataset(slug):
    """Recompute one dataset; only the four final files are published."""
    slug = slug.lower().strip()
    spec = next((s for s in ac.SPECS if s[1] == slug), None)
    if spec is None:
        raise ValueError(f'Unknown dataset {slug!r}. Choose from {DATASETS}')
    print(f'Dataset: {slug.upper()}', flush=True)
    # A new run invalidates the aggregate figure until all results are checked again.
    (BASE / 'results' / 'model_comparison.tiff').unlink(missing_ok=True)
    # Downloaded inputs and intermediate files are confined to an OS temporary directory.
    with warnings.catch_warnings(), tempfile.TemporaryDirectory(prefix='chemical-space-') as temp:
        scratch = Path(temp)
        record = ac.acquire(spec, root=scratch)
        if record.get('status') != 'available':
            raise RuntimeError(f"Could not obtain {slug}: {record.get('error', record.get('attempts'))}")
        ac.save_manifest([record], root=scratch)
        warnings.filterwarnings('ignore', message=r'A few of your vertices were disconnected from the manifold.*',
                                category=UserWarning, module=r'umap\.umap_')
        warnings.filterwarnings('ignore', message=r'gradient function is not yet implemented for jaccard distance metric.*',
                                category=UserWarning, module=r'umap\.umap_')
        warnings.filterwarnings('ignore', message=r'IProgress not found\. Please update jupyter and ipywidgets.*',
                                module=r'tqdm\.auto')
        work = scratch / slug
        work.mkdir()
        stats = sa.run_dataset(slug, root=scratch, seeds=(0, 1),
                               max_parents=20000, skip_neighbors=False, out=work)
        result = publish(work, slug, stats)
    return result


def show_result(result):
    """Readable, stage-by-stage notebook output; no internal JSON or model dumps."""
    from IPython.display import display, Markdown, Image
    s, groups, metrics, sensitivity = (result[k] for k in ('summary', 'groups', 'metrics', 'sensitivity'))
    display(Markdown(f"### {s['name']} — results"))
    display(pd.DataFrame([
        ('Source records', s['n_raw']), ('Valid structures', s['n_valid']),
        ('Unique parent structures', s['n_unique_parents']), ('Analyzed parents', s['n_analysed']),
        ('Scaffold queries', s['scaffold_n_candidates']), ('DBSCAN groups', s['n_clusters']),
        ('Unassigned structures', s['n_unassigned']), ('Unembedded structures', s['n_unembedded'])], columns=['Data and map', 'Count']).set_index('Data and map'))
    display(Markdown('**Structural patterns** — full-fit prevalence and held-out one-vs-rest F1.'))
    columns = ['cluster', 'in_n', 'method', 'feature', 'in_rate', 'out_rate', 'target_f1',
               'cv_target_f1', 'status']
    table = groups[[c for c in columns if c in groups]].copy()
    table['method'] = table['method'].map(MODEL_NAMES)
    display(table.round(3))
    mcs = groups[groups.method == 'mcs_rules']
    if len(mcs):
        display(Markdown('**MCS search checks** — all group members, including in each training fold. Timeout or invalid-query scores are provisional.'))
        cols = ['cluster', 'search_n', 'search_support', 'search_seconds', 'status',
                'cv_search_folds', 'cv_timeout_folds', 'cv_incomplete_folds', 'cv_provisional_target_f1']
        display(mcs[[c for c in cols if c in mcs]].round(3))
    if 'tree_oof_recall' in groups:
        display(Markdown('**Combined tree** — held-out recall for each group.'))
        display(groups[['cluster', 'in_n', 'tree_oof_recall']].drop_duplicates().round(3))
    display(Markdown('**Explanation fidelity** — five-fold grouped cross-validation; fixed-map labels, not endpoint predictions. Macro binary F1 averages independent structural matches before resolving rule conflicts.'))
    table = metrics[['model', 'accuracy', 'balanced_accuracy', 'macro_f1', 'macro_binary_f1', 'cv_status']].copy()
    table['model'] = table['model'].map(MODEL_NAMES).fillna(table['model'])
    display(table.set_index('model').round(4))
    incomplete = metrics[(metrics.model == 'mcs_rules') & (metrics.cv_status == 'incomplete')]
    if len(incomplete):
        display(Markdown('**Provisional MCS scores (not included in the main comparison)** — at least one training search was incomplete.'))
        display(incomplete[['cv_search_count', 'cv_timeout_count', 'cv_incomplete_count',
                            'provisional_accuracy', 'provisional_balanced_accuracy', 'provisional_macro_f1',
                            'provisional_macro_binary_f1']].round(4))
    display(Markdown('**Sensitivity** — agreement with the primary partition (ARI) and tree fidelity.'))
    cols = ['test', 'value', 'n_clusters', 'n_noise', 'ARI_all', 'primary_macro_f1', 'used_feature_jaccard']
    display(sensitivity[[c for c in cols if c in sensitivity]].round(4))
    display(Markdown('**Overview** — map, tree, horizontal model comparison and structural queries.'))
    # Browsers cannot reliably display TIFF; create an in-memory preview only.
    from PIL import Image as PILImage
    from io import BytesIO
    with PILImage.open(result['output'] / 'overview.tiff') as image:
        image.thumbnail((1750, 2800))
        preview = BytesIO()
        image.convert('RGB').save(preview, format='PNG')
    display(Image(data=preview.getvalue(), width=1000))


def show_comparison():
    """Create the paper-wide score figure only when all 15 new results exist."""
    from IPython.display import display, Markdown, Image
    from PIL import Image as PILImage
    from io import BytesIO
    tables = {}
    for slug in DATASETS:
        path = BASE / 'results' / slug / 'metrics.csv'
        if not path.is_file():
            return
        table = pd.read_csv(path)
        if (set(table.model) != set(MODEL_NAMES)
                or 'mcs_search_scope' not in table
                or not table.mcs_search_scope.eq('all_group_members').all()
                or 'mcs_timeout_seconds' not in table
                or not table.mcs_timeout_seconds.eq(sc.MCS_TIMEOUT).all()
                or 'mcs_threshold' not in table
                or not table.mcs_threshold.eq(sc.MCS_THRESHOLD).all()):
            return  # Do not mix results from different MCS search settings.
        tables[slug] = table
    path = BASE / 'results' / 'model_comparison.tiff'
    pl.cross_dataset_comparison(tables, path, MODEL_NAMES)
    display(Markdown('**Cross-dataset comparison** — Macro-F1 across all 15 collections.'))
    with PILImage.open(path) as im:
        im.thumbnail((1500,1800)); preview = BytesIO(); im.convert('RGB').save(preview,format='PNG')
    display(Image(data=preview.getvalue(),width=1000))
