"""Check completed results and regenerate publication figures without rerunning MCS."""
import argparse
import csv
from pathlib import Path
import shutil
import tempfile

ROOT=Path(__file__).resolve().parent
DATASETS='bbbp bace clintox sider tox21 toxcast esol freesolv lipophilicity hiv muv pcba qm7 qm8 qm9'.split()
from core.manuscript import MODEL_NAMES, RULE_NAMES

DATA_FILES=('overview.tiff','metrics.csv','cluster_scaffold_summary.csv','sensitivity.csv','audit_members.csv.gz','structure_audit.csv.gz')
PAPER_FILES=tuple(f'Figure_{i}.tiff' for i in range(1,5))+tuple(f'Table_{i}.csv' for i in ('1','2','S1','S2','S3','S4'))

def check():
    completed=True;total_timeout=0
    for slug in DATASETS:
        folder=ROOT/'results'/slug
        missing=[f for f in DATA_FILES if not (folder/f).is_file() or not (folder/f).stat().st_size]
        if missing:
            print(f'{slug:15} MISSING: {", ".join(missing)}');completed=False;continue
        try:
            rows=list(csv.DictReader((folder/'metrics.csv').open()))
            if len(rows)!=len(MODEL_NAMES) or {r['model'] for r in rows}!=set(MODEL_NAMES): raise ValueError('unexpected model rows')
            if any(float(r['mcs_timeout_seconds'])!=3600 or float(r['mcs_threshold'])!=.5 or
                   r['mcs_search_scope']!='all_group_members' for r in rows):raise ValueError('not the 3600-second run')
            if any(r.get('protocol')!='review-3' or r.get('sampling_seed')!='42' for r in rows):
                raise ValueError('different sampling seed or audit protocol')
            mcs=next(r for r in rows if r['model']=='mcs_rules')
            timeout=int(float(mcs['cv_timeout_count'] or 0));total_timeout+=timeout
            with (folder/'cluster_scaffold_summary.csv').open() as f:
                full=[r for r in csv.DictReader(f) if r['method']=='mcs_rules']
            nfull=sum(r['status']=='timeout' for r in full)
            print(f'{slug:15} OK | MCS {mcs["cv_status"]} | CV timeouts {timeout} | full-fit timeouts {nfull}')
        except (ValueError,KeyError,StopIteration) as e:
            completed=False;print(f'{slug:15} INVALID: {e}')
    paper_missing=[f for f in PAPER_FILES if not (ROOT/'results/manuscript'/f).is_file() or not (ROOT/'results/manuscript'/f).stat().st_size]
    for name, expected in [('Table_2.csv', ['bbbp']), ('Table_S1.csv', DATASETS)]:
        path = ROOT/'results'/'manuscript'/name
        if name in paper_missing:
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f))
        counts = [(r.get('dataset','bbbp'), r['model']) for r in rows]
        if sorted(counts) != sorted((slug, label) for slug in expected for label in RULE_NAMES.values()):
            paper_missing.append(name + ' (unexpected methods or collections)')
    print(f'All 15 dataset outputs: {"OK" if completed else "NOT VERIFIED"}')
    print(f'Manuscript outputs: {"OK" if not paper_missing else "MISSING: "+", ".join(paper_missing)}')
    print(f'CV MCS timeouts across readable results: {total_timeout}')
    print('MCS search timeouts are not workflow failures; their scores are provisional.')
    return completed, not paper_missing

def render():
    from core import acquire_datasets as ac, study_analysis as sa, plot_study as pl, manuscript as ms
    from core.runner import MODEL_NAMES
    import pandas as pd
    import numpy as np
    import warnings
    base=ROOT/'results';saved=pd.read_csv(base/'bbbp/metrics.csv')
    patterns=pd.read_csv(base/'bbbp/cluster_scaffold_summary.csv')
    with tempfile.TemporaryDirectory(prefix='chemical-space-paper-') as tmp:
        scratch=Path(tmp);work=scratch/'bbbp';work.mkdir()
        spec=next(s for s in ac.SPECS if s[1]=='bbbp')
        print('Rebuilding only the BBBP map and tree; no MCS or SHAP fragment search.',flush=True)
        rec=ac.acquire(spec,root=scratch)
        if rec.get('status')!='available':raise RuntimeError('BBBP acquisition failed.')
        ac.save_manifest([rec],root=scratch)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message=r'A few of your vertices were disconnected from the manifold.*',category=UserWarning,module=r'umap\.umap_')
            stats=sa.run_dataset('bbbp',root=scratch,seeds=(),max_parents=20000,skip_neighbors=True,out=work)
        row=saved.iloc[0]
        for old,new in [('n_raw','n_raw'),('n_valid','n_valid'),('n_unique_parents','n_unique_parents'),
                        ('n_analyzed','n_analysed'),('n_clusters','n_clusters'),('n_unassigned','n_unassigned'),('n_unembedded','n_unembedded')]:
            if int(row[old])!=int(stats[new]):raise RuntimeError(f'BBBP mismatch: {old}; use the original server environment.')
        if str(row.source_sha256)!=str(stats['source_sha256']):raise RuntimeError('BBBP source hash mismatch.')
        expected=patterns.groupby('cluster').in_n.first().astype(int).to_dict()
        actual={int(k):int(v) for k,v in stats['cluster_sizes'].items()}
        if expected!=actual:raise RuntimeError('BBBP group size mismatch.')
        rebuilt=pd.read_csv(work/'model_metrics.csv').set_index('model')
        original=saved.set_index('model')
        for model in rebuilt.index:
            for metric in ('accuracy','balanced_accuracy','macro_f1'):
                if not np.isclose(rebuilt.at[model,metric],original.at[model,metric],rtol=0,atol=1e-10,equal_nan=True):
                    raise RuntimeError(f'BBBP mismatch: {model} {metric}; no figures replaced.')
        if 'tree_oof_recall' in patterns:
            report=pd.read_csv(work/'scaffold_physchem_d4_class_report.csv',index_col=0)['recall']
            report.index=report.index.astype(str)
            for c,v in patterns.groupby('cluster').tree_oof_recall.first().items():
                if not np.isclose(float(report.loc[str(c)]),v,rtol=0,atol=1e-10,equal_nan=True):
                    raise RuntimeError(f'BBBP group {c} tree recall mismatch.')
        print('BBBP source, counts, group sizes and grouped-CV metrics match.',flush=True)
        d=pl.load_dataset(ROOT,'bbbp',out=work)
        figures=scratch/'figures';figures.mkdir()
        pl.paper_figures(d,patterns,figures)
        tables={slug:pd.read_csv(base/slug/'metrics.csv') for slug in DATASETS}
        pl.cross_dataset_comparison(tables,figures/'Figure_4.tiff',MODEL_NAMES)
        # All four figures must have been rendered successfully before replacement.
        output=base/'manuscript';output.mkdir(exist_ok=True)
        for i in range(1,5):
            name=f'Figure_{i}.tiff';shutil.copy2(figures/name,output/name)
        if ms.aggregate(base,DATASETS,MODEL_NAMES,3600,.5,lambda *args: None) is None:
            raise RuntimeError('Could not aggregate manuscript tables.')
        print('Publication figures and manuscript tables updated. Dataset CSVs and SI overviews are unchanged.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render',action='store_true',help='Rebuild BBBP map/tree and render the BBBP figures and supplementary comparison.')
    args=parser.parse_args()
    ok,paper=check()
    if not ok:raise SystemExit(1)
    if args.render:render()
    elif not paper:raise SystemExit(1)
