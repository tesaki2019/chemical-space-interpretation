"""Lower bounds on FMCS size obtained by retesting archived same-group candidates."""
from collections import Counter
import math
import numpy as np
import pandas as pd
from rdkit import Chem

PROTOCOL = 'review-3'

def nonring_bond_patterns(mol):
    """Distinct one-bond SMARTS in one parent (element, ring status and bond order)."""
    operators = {'SINGLE': '-', 'DOUBLE': '=', 'TRIPLE': '#', 'AROMATIC': ':',
                 'QUADRUPLE': '$', 'DATIVE': '->'}
    patterns = set()
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        bond_type = str(bond.GetBondType())
        if bond_type not in operators:
            raise ValueError(f'Unsupported bond type in non-ring audit: {bond_type}')
        ends = [f"[#{atom.GetAtomicNum()}&{'R' if atom.IsInRing() else '!R'}]"
                for atom in (bond.GetBeginAtom(), bond.GetEndAtom())]
        if bond_type != 'DATIVE':
            ends.sort()
        patterns.add(ends[0] + operators[bond_type] + '&!@' + ends[1])
    return patterns

def cross_fit_audit(audit, members):
    """Test every distinct returned SMARTS on all six recorded input sets of its group.

    Bond count is the size criterion. A witness flags an archived answer only;
    neither the candidate nor its holdout information is used for classification.
    """
    audit = audit.copy()
    inputs = members.set_index('analysis_index', verify_integrity=True)
    is_mcs = audit.method.eq('mcs')
    if 'status_before_cross_fit' not in audit:
        audit['status_before_cross_fit'] = audit.status.where(is_mcs)
    audit.loc[is_mcs, 'status'] = audit.loc[is_mcs, 'status_before_cross_fit']
    for field in ['witness_fit', 'witness_smarts', 'nonring_smarts']:
        audit[field] = pd.Series(None, index=audit.index, dtype=object)
    for field in ['witness_bonds', 'witness_hits', 'candidate_count', 'nonring_hits', 'nonring_patterns_tested']:
        audit[field] = np.nan
    for group, rows in audit[is_mcs].groupby('cluster'):
        group_inputs = inputs[inputs.cluster.eq(group)]
        molecules = [Chem.MolFromSmiles(smiles) for smiles in group_inputs.parent_smiles]
        if any(m is None for m in molecules):
            raise ValueError(f'Unreadable archived parent in group {group}')
        candidates = {}
        for r in rows.itertuples():
            if pd.isna(r.raw_smarts) or not r.raw_smarts or r.raw_smarts in candidates:
                continue
            q = Chem.MolFromSmarts(r.raw_smarts)
            if q is None or q.GetNumBonds() != r.raw_bonds:
                raise ValueError(f'Invalid archived query in group {group}')
            hits = np.fromiter((m.HasSubstructMatch(q, useChirality=False) for m in molecules),
                               dtype=bool, count=len(molecules))
            candidates[r.raw_smarts] = (q.GetNumBonds(), str(r.fit), hits)
        bond_patterns = None
        for idx, r in rows.iterrows():
            ids = np.fromstring(str(r.member_indices), dtype=int, sep=' ')
            positions = group_inputs.index.get_indexer(ids)
            expected = group_inputs if str(r.fit)=='full' else group_inputs[group_inputs.cv_fold.ne(int(r.fit))]
            if (len(ids) != r.search_n or len(set(ids)) != len(ids) or
                    set(ids) != set(expected.index) or np.any(positions < 0)):
                raise ValueError(f'Input set mismatch in group {group}, fit {r.fit}')
            required = math.ceil(float(r.threshold) * len(ids))
            audit.at[idx, 'candidate_count'] = len(candidates)
            witnesses = []
            for smarts, (bonds, source, hits) in candidates.items():
                count = int(hits[positions].sum())
                if smarts == r.raw_smarts and not np.isclose(count/len(ids),r.search_support,rtol=0,atol=1e-12):
                    raise ValueError(f'Support mismatch in group {group}, fit {r.fit}')
                if bonds > r.raw_bonds and count >= required:
                    witnesses.append((bonds, count, smarts, source))
            if witnesses:
                bonds, count, smarts, source = max(witnesses)
                audit.loc[idx,['witness_fit','witness_smarts','witness_bonds','witness_hits']] = [source,smarts,bonds,count]
                if r.status in ('completed','single_member'):
                    audit.at[idx,'status'] = 'below_cross_fit_witness'
            if audit.at[idx,'status'] in ('completed','single_member') and r.raw_bonds == 0:
                if bond_patterns is None:
                    bond_patterns = [nonring_bond_patterns(mol) for mol in molecules]
                counts = Counter(pattern for pos in positions for pattern in bond_patterns[pos])
                audit.at[idx, 'nonring_patterns_tested'] = len(counts)
                audit.at[idx, 'nonring_hits'] = 0
                if counts:
                    smarts = max(counts, key=lambda pattern: (counts[pattern], pattern))
                    query = Chem.MolFromSmarts(smarts)
                    observed = sum(molecules[pos].HasSubstructMatch(query, useChirality=False)
                                   for pos in positions)
                    if observed != counts[smarts]:
                        raise ValueError(f'Bond SMARTS mismatch in group {group}, fit {r.fit}')
                    audit.at[idx, 'nonring_smarts'] = smarts
                    audit.at[idx, 'nonring_hits'] = observed
                    if observed >= required:
                        audit.at[idx, 'status'] = 'below_nonring_bond'
    return audit

def audit_tables(audit, groups, metrics):
    """Withhold group and collection scores when a newly identified fold fails."""
    groups, metrics = groups.copy(), metrics.copy()
    searches = audit[audit.method.eq('mcs')]
    full = searches[searches.fit.astype(str).eq('full')].set_index('cluster')
    cv = searches[~searches.fit.astype(str).eq('full')]
    flags = cv.status.eq('below_cross_fit_witness').groupby(cv.cluster).sum()
    bond_flags = cv.status.eq('below_nonring_bond').groupby(cv.cluster).sum()
    incomplete = ~cv.status.isin(['completed', 'single_member'])
    counts = incomplete.groupby(cv.cluster).sum()
    # A missing training group has no search record and still prevents a complete score.
    n_folds = cv.fit.nunique()
    if n_folds:
        observed = cv.groupby('cluster').size().reindex(full.index,fill_value=0)
        counts = counts.reindex(full.index,fill_value=0) + n_folds - observed
    group_mask = groups.method.eq('mcs_rules')
    witness_columns = ('witness_fit','witness_smarts','witness_bonds','witness_hits','nonring_smarts','nonring_hits',
                       'nonring_patterns_tested')
    for col in witness_columns:
        # CSV readers may infer a numeric source fold in collections with no full-fit witness.
        if col in ('witness_fit','witness_smarts','nonring_smarts'):
            groups[col] = (groups[col].astype(object) if col in groups
                           else pd.Series(None,index=groups.index,dtype=object))
        elif col not in groups:
            groups[col] = np.nan
    for idx, row in groups[group_mask].iterrows():
        result = full.loc[row.cluster]
        groups.at[idx,'status'] = result.status
        for col in witness_columns:
            groups.at[idx,col] = result[col]
        groups.at[idx,'cv_cross_fit_downgrades'] = flags.get(row.cluster,0)
        groups.at[idx,'cv_nonring_downgrades'] = bond_flags.get(row.cluster,0)
        if row.cluster not in counts:
            continue
        groups.at[idx,'cv_incomplete_folds'] = counts[row.cluster]
        if counts[row.cluster] and pd.notna(row.get('cv_target_f1')):
            groups.at[idx,'cv_provisional_target_f1'] = row.cv_target_f1
            for key in ('in_count','in_n','in_rate','out_count','out_n','out_rate','difference',
                        'all_positive_f1','contrast','precision','exclusive','target_f1'):
                groups.at[idx,'cv_'+key] = np.nan
    m = metrics.model.eq('mcs_rules')
    if len(cv):
        metrics.loc[m,'cv_incomplete_count'] = int(counts.sum())
        metrics.loc[m,'cv_cross_fit_downgrades'] = int(flags.sum())
        metrics.loc[m,'cv_nonring_downgrades'] = int(bond_flags.sum())
        if counts.sum():
            for col in ('accuracy','balanced_accuracy','macro_f1','macro_binary_f1'):
                available = m & metrics[col].notna()
                if available.any():
                    metrics.loc[available,'provisional_'+col] = metrics.loc[available,col]
                    metrics.loc[available,col] = np.nan
            metrics.loc[m,'cv_status'] = 'incomplete'
    if 'protocol' in metrics:
        metrics['protocol'] = PROTOCOL
    return groups, metrics
