"""Group-level checks for structural stability and tree interpretation."""
import json
import numpy as np
import pandas as pd
from . import study_analysis as sa


def inputs(work):
    assignments = pd.read_csv(work/'molecule_assignments.csv')
    with np.load(work/'feature_matrix.npz') as arrays:
        X, xs = arrays['X'], arrays['scaffold_presence']
    catalog = json.loads((work/'scaffold_catalog.json').read_text())
    origins = np.zeros(xs.shape, bool)
    for j, item in enumerate(catalog):
        origins[item['origins'], j] = True
    return assignments, X, xs, catalog, origins


def group_stability(work):
    a, X, xs, cat, origins = inputs(work)
    ref = a.cluster.to_numpy()
    def summarize(labels):
        ix = np.flatnonzero(labels >= 0)
        cols = sa.eligible_columns(ix, 'scaffold_only', xs, origins)
        if not len(ix):
            return {}
        _, rules = sa.frequency_predict(X[ix], labels[ix], X[ix], cols)
        result = {}
        for r in rules:
            c, col = r['cluster'], r['column']
            match, inside = X[:, col] > .5, labels == c
            result[c] = dict(query=cat[col-len(sa.PHYS)]['id'],
                             in_rate=match[inside].mean(),
                             out_rate=match[~inside].mean() if (~inside).any() else np.nan)
        return result
    base = summarize(ref)
    parts = [('seed', seed, pd.read_csv(work/f'seed_{seed}_assignments.csv').cluster.to_numpy())
             for seed in [0, 1]]
    parts += [('radius', eps, sa.cluster_map(a[['UMAP_0','UMAP_1']].to_numpy(), eps))
              for eps in [.15,.20,.30,.35]]
    rows = []
    for kind, value, alt in parts:
        trial = summarize(alt)
        left, right = np.unique(ref[ref>=0]), np.unique(alt[alt>=0])
        overlap = np.asarray([[sum((ref==i)&(alt==j)) for j in right] for i in left],int)
        nl = np.array([sum(ref==i) for i in left]); nr = np.array([sum(alt==j) for j in right])
        jac = overlap/(nl[:,None]+nr[None,:]-overlap)
        for k,i in enumerate(left):
            row = dict(parameter=kind,value=value,reference_group=i,reference_n=nl[k],
                       **{'reference_'+key:v for key,v in base.get(i,{}).items()})
            if len(right) and overlap[k].any():
                j = int(np.argmax(jac[k])); best = right[j]
                split = int(sum(overlap[k] >= .2*nl[k])) >= 2
                merge = int(sum(overlap[:,j] >= .2*nr[j])) >= 2
                unique_mutual = ((jac[k]==jac[k,j]).sum()==1 and (jac[:,j]==jac[k,j]).sum()==1
                                 and jac[k,j]==max(jac[:,j]))
                comparable = unique_mutual and jac[k,j]>.5 and not split and not merge
                row.update(alternative_group=best,intersection=overlap[k,j],jaccard=jac[k,j],
                           split=split,merge=merge,comparable=comparable,
                           **{'alternative_'+key:v for key,v in trial.get(best,{}).items()})
                if comparable and i in base and best in trial:
                    row['same_query'] = base[i]['query']==trial[best]['query']
            else:
                row['comparable'] = False
            rows.append(row)
    return pd.DataFrame(rows)


def combined_tree_paths(work):
    a, X, xs, _, origins = inputs(work)
    oof = pd.read_csv(work/'oof_predictions.csv')
    names = json.loads((work/'feature_names.json').read_text())
    y, folds = a.cluster.to_numpy(), a.cv_fold.to_numpy()
    rows = []
    for fold in sorted(set(folds)-{-1}):
        tr = np.flatnonzero((folds>=0)&(folds!=fold))
        te = np.flatnonzero(folds==fold)
        cols = sa.eligible_columns(tr,'scaffold_physchem',xs,origins)
        tree = sa.fit_tree(X[tr],y[tr],cols)
        pred = tree.predict(X[te][:,cols])
        if not np.array_equal(pred,oof.scaffold_physchem_d4.iloc[te]):
            raise ValueError('Fold tree does not reproduce the stored held-out predictions.')
        paths = tree.decision_path(X[te][:,cols])
        for i, idx in enumerate(te):
            conditions = []
            for node in paths.indices[paths.indptr[i]:paths.indptr[i+1]]:
                if tree.tree_.children_left[node] < 0:
                    continue
                c = cols[tree.tree_.feature[node]]
                t = tree.tree_.threshold[node]
                conditions.append(f'{names[c]} {"<=" if X[idx,c]<=t else ">"} {t:.8g}')
            rows.append(dict(fold=fold, actual=y[idx],
                             combined_tree=int(pred[i]), combined_path=' AND '.join(conditions)))
    columns = ['fold','actual','combined_tree','combined_path']
    paths = pd.DataFrame(rows, columns=columns)
    counts = paths.groupby(columns, sort=True).size().rename('n').reset_index()
    return counts.sort_values('n', ascending=False, kind='stable')
