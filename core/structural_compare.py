"""Compare structural explanations on the same fixed map and validation folds."""
from collections import Counter
import json
import hashlib
from time import monotonic
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFMCS, rdFingerprintGenerator, rdSubstructLibrary
from sklearn.ensemble import RandomForestClassifier
from . import study_analysis as sa
from .candidate_audit import cross_fit_audit, audit_tables

MCS_TIMEOUT = 3600  # seconds per group and fit; use all group members
MCS_THRESHOLD = 0.5
SHAP_MAX_PER_GROUP = 64
METHODS = ('mcs_rules', 'scaffold_frequency', 'shap_fragment_rules')


def select_mcs(mols, indices):
    """Find an MCS in all members of the training group (no subsampling)."""
    members = [mols[i] for i in indices]
    start = monotonic()
    if len(members) == 1:
        smarts = Chem.MolToSmarts(members[0])
        n_atoms, status = members[0].GetNumAtoms(), 'single_member'
    else:
        result = rdFMCS.FindMCS(members, threshold=MCS_THRESHOLD,
                               maximizeBonds=True, ringMatchesRingOnly=True, completeRingsOnly=True,
                               timeout=MCS_TIMEOUT)
        smarts, n_atoms = result.smartsString or '', result.numAtoms
        status = 'timeout' if result.canceled else ('completed' if n_atoms else 'no_rule')
    raw_smarts = smarts
    raw_atoms = n_atoms
    raw_bonds = members[0].GetNumBonds() if len(members) == 1 else result.numBonds
    canceled = False if len(members) == 1 else result.canceled
    seconds = monotonic() - start
    # Check the returned SMARTS against the entire search group, including after timeout.
    query = Chem.MolFromSmarts(smarts) if smarts else None
    support = (sum(m.HasSubstructMatch(query, useChirality=False) for m in members)
               if query is not None and query.GetNumAtoms() else 0)
    if smarts and (query is None or support / len(members) < MCS_THRESHOLD):
        # Do not use a pattern that fails its own search criterion.
        smarts, n_atoms = '', 0
        if status != 'timeout':
            status = 'invalid_query'
    # A complete benzene ring is a feasible connected witness under these
    # element/bond and complete-ring constraints. This is a lower bound only.
    benzene = Chem.MolFromSmarts('c1ccccc1')
    benzene_hits = sum(m.HasSubstructMatch(benzene) for m in members)
    if status == 'no_rule':
        status = 'unresolved_empty'
    elif status == 'completed' and benzene_hits >= MCS_THRESHOLD * len(members) and raw_bonds < 6:
        status = 'below_witness'
    members_hash = hashlib.sha256('\n'.join(Chem.MolToSmiles(m) for m in members).encode()).hexdigest()
    return {'feature': 'MCS', 'kind': 'mcs', 'query_smarts': smarts,
            'smiles': '', 'status': status, 'search_n': len(members),
            'search_seconds': round(seconds, 3), 'search_support': support / len(members),
            'n_atoms': n_atoms, 'raw_smarts': raw_smarts, 'raw_atoms': raw_atoms,
            'raw_bonds': raw_bonds, 'raw_canceled': canceled, 'benzene_hits': benzene_hits,
            'member_sha256': members_hash}


def morgan_fragment(mol, center, radius):
    """Return a fragment query and a canonical key for counting environments."""
    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(mol, radius, center))
    atoms = {center}
    for bond_id in bonds:
        bond = mol.GetBondWithIdx(bond_id)
        atoms.update((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    atoms = sorted(atoms)
    key = Chem.MolFragmentToSmiles(mol, atomsToUse=atoms, bondsToUse=bonds,
                                   canonical=True, isomericSmiles=False)
    query = Chem.MolFragmentToSmarts(mol, atomsToUse=atoms, bondsToUse=bonds,
                                     isomericSmarts=False)
    return key, query


def select_shap(mols, fp, labels, train):
    """MoVIZ-inspired RF/SHAP baseline, not an execution of the KNIME workflow.

    Rank bits by mean signed, present-bit contribution on training group members.
    Use the most frequent corresponding molecular environment in those members.
    Evaluate its actual SMARTS matches, not matches to the hashed bit.
    """
    import shap
    forest = RandomForestClassifier(n_estimators=64, max_depth=8,
                                    min_samples_leaf=5, random_state=42, n_jobs=1)
    forest.fit(fp[train], labels[train])
    if len(forest.classes_) < 2:
        return forest, {}
    support = fp[train].sum(axis=0)
    eligible = (support >= 10) & (support <= len(train) - 10)
    rng = np.random.default_rng(42)
    samples = {int(c): np.sort(rng.choice(train[labels[train] == c],
                   min(SHAP_MAX_PER_GROUP, int(np.sum(labels[train] == c))), replace=False))
               for c in forest.classes_}
    # Tree-path-dependent SHAP requires no held-out/background data.
    explainer = shap.TreeExplainer(forest, feature_perturbation='tree_path_dependent')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    selected = {}
    for c, sample in samples.items():
        values = explainer.shap_values(fp[sample], check_additivity=False)
        ci = int(np.flatnonzero(forest.classes_ == c)[0])
        # SHAP versions differ in the multi-output return convention.
        v = np.asarray(values[ci] if isinstance(values, list) else values[..., ci])
        if v.shape != fp[sample].shape:
            raise RuntimeError(f'Unexpected SHAP shape: {v.shape}')
        scores = np.where(eligible, (v * fp[sample]).mean(axis=0), -np.inf)
        if not np.isfinite(scores).any() or np.max(scores) <= 0:
            continue
        bit = int(np.argmax(scores))
        counts, queries = Counter(), {}
        for i in sample[fp[sample, bit] > 0]:
            extra = rdFingerprintGenerator.AdditionalOutput()
            extra.AllocateBitInfoMap()
            gen.GetFingerprint(mols[i], additionalOutput=extra)
            per_mol = set()
            for center, radius in extra.GetBitInfoMap().get(bit, ()):
                key, query = morgan_fragment(mols[i], center, radius)
                if query and Chem.MolFromSmarts(query) is not None:
                    per_mol.add(key)
                    queries.setdefault(key, query)
            counts.update(sorted(per_mol))
        if not counts:
            selected[c] = {'bit': bit, 'feature': f'Bit {bit}', 'status': 'no_query',
                           'kind': 'shap_fragment', 'query_smarts': ''}
            continue
        key = min(counts, key=lambda k: (-counts[k], k))
        selected[c] = {'bit': bit, 'feature': f'Bit {bit}', 'kind': 'shap_fragment',
                       'query_smarts': queries[key], 'smiles': key,
                       'status': 'completed', 'search_n': len(sample),
                       'n_bit_environments': len(counts), 'shap_score': float(scores[bit]),
                       'n_atoms': Chem.MolFromSmarts(queries[key]).GetNumAtoms()}
    return forest, selected


def example_fragment(mol, smarts):
    """Depict an actual match; the operational query remains the original SMARTS."""
    query = Chem.MolFromSmarts(smarts)
    if query is None or not query.GetNumAtoms():
        return ''
    atoms = mol.GetSubstructMatch(query, useChirality=False)
    if not atoms:
        return ''
    bonds = [mol.GetBondBetweenAtoms(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()]).GetIdx()
             for b in query.GetBonds()]
    return Chem.MolFragmentToSmiles(mol, atomsToUse=list(atoms), bondsToUse=bonds,
                                   isomericSmiles=False, canonical=True)


def binary_scores(truth, match):
    n_in, n_out = int(truth.sum()), int((~truth).sum())
    a, b = int((truth & match).sum()), int((~truth & match).sum())
    return {'in_count': a, 'in_n': n_in, 'in_rate': a/n_in if n_in else np.nan,
            'out_count': b, 'out_n': n_out, 'out_rate': b/n_out if n_out else np.nan,
            'difference': a/n_in-b/n_out if n_in and n_out else np.nan,
            'all_positive_f1': 2*n_in/(2*n_in+n_out) if n_in else 0.,
            'contrast': ('undefined' if not n_in or not n_out else 'not_enriched'
                         if a*n_out <= b*n_in else 'exclusive_in_sample' if b == 0 else 'higher_inside'),
            'precision': a/(a+b) if a+b else 0.,
            'exclusive': bool(a > 0 and n_out > 0 and b == 0),
            'target_f1': 2*a/(n_in+a+b) if n_in+a+b else 0.}


def resolve_rules(labels, train, test, rules, matches):
    """Identical conflict and majority fallback policy for all three rule models."""
    pred = np.full(len(test), Counter(labels[train]).most_common(1)[0][0], int)
    ranked = []
    for c, rule in rules.items():
        hits = matches[c]
        score = binary_scores(labels[train] == c, hits[train])
        if score['in_count']:
            ranked.append((score['precision'], score['target_f1'], score['in_n'], -c, c))
    for _, _, _, _, c in sorted(ranked):
        pred[matches[c][test]] = c
    return pred


def compare_structures(work):
    """Use the primary analysis's exact labels, features and fold assignments."""
    assigned = pd.read_csv(work / 'molecule_assignments.csv')
    labels = assigned.cluster.to_numpy(int)
    folds = assigned.cv_fold.to_numpy(int)
    ix = np.flatnonzero(labels >= 0)
    classes = np.unique(labels[ix])
    arrays = np.load(work / 'feature_matrix.npz')
    X, xs, fp = (arrays[k] for k in ('X', 'scaffold_presence', 'fingerprints'))
    catalog = json.loads((work / 'scaffold_catalog.json').read_text())
    mols = [Chem.MolFromSmiles(s) for s in assigned.parent_smiles]
    assert all(m is not None for m in mols)
    library = rdSubstructLibrary.SubstructLibrary(rdSubstructLibrary.MolHolder(), rdSubstructLibrary.PatternHolder())
    for mol in mols:
        library.AddMol(mol)
    origins = np.zeros(xs.shape, bool)
    for j, c in enumerate(catalog):
        origins[c['origins'], j] = True
    def match(rule):
        if 'column' in rule:
            return X[:, rule['column']] > .5
        q = Chem.MolFromSmarts(rule.get('query_smarts') or '')
        hits = np.zeros(len(labels), bool)
        if q is not None and q.GetNumAtoms():
            hits[list(library.GetMatches(q, useChirality=False, numThreads=1, maxResults=len(mols)))] = True
        return hits

    def fit_rules(train):
        if not len(train):
            return {method: {} for method in METHODS}, None
        cols = sa.eligible_columns(train, 'scaffold_only', xs, origins)
        _, sr = sa.frequency_predict(X[train], labels[train], X[train], cols)
        scaffold = {r['cluster']: {**catalog[r['column']-len(sa.PHYS)], 'column': r['column'],
                       'feature': catalog[r['column']-len(sa.PHYS)]['id'], 'status': 'completed'} for r in sr}
        mcs = {}
        for c in np.unique(labels[train]):
            members = train[labels[train] == c]
            r = select_mcs(mols, members)
            mcs[int(c)] = r
        forest, shap_rules = select_shap(mols, fp, labels, train)
        return dict(zip(METHODS, (mcs, scaffold, shap_rules))), forest

    valid = len(classes) >= 2 and set(folds[ix]) == set(range(5))
    pred = {m: np.full(len(labels), -99, int) for m in (*METHODS, 'shap_rf')}
    binary = {m: {int(c): np.zeros(len(labels), bool) for c in classes} for m in METHODS}
    audit = []
    raw_bits = {int(c): np.zeros(len(labels), bool) for c in classes}
    def audit_fit(rules, fold, train, test):
        for c in classes:
            c = int(c)
            members = train[labels[train] == c]
            mcs = rules['mcs_rules'].get(c)
            if mcs:
                audit.append(dict(fit=fold, cluster=c, method='mcs', **mcs,
                    member_indices=' '.join(map(str, members)), threshold=MCS_THRESHOLD,
                    timeout_s=MCS_TIMEOUT, rings_only=True, complete_rings=True))
            rule = rules['shap_fragment_rules'].get(c, {})
            bit = rule.get('bit')
            raw = fp[test, bit].astype(bool) if bit is not None else np.zeros(len(test),bool)
            query = match(rule)[test] if rule else np.zeros(len(test),bool)
            if fold != 'full':
                raw_bits[c][test] = raw
            audit.append(dict(fit=fold, cluster=c, method='bit_vs_query', bit=bit,
                query_smarts=rule.get('query_smarts',''), environment=rule.get('smiles',''),
                bit_only=int((raw & ~query).sum()), query_only=int((query & ~raw).sum()),
                **{'bit_'+k:v for k,v in binary_scores(labels[test]==c,raw).items()},
                **{'query_'+k:v for k,v in binary_scores(labels[test]==c,query).items()}))
    cv_timeouts = Counter()
    cv_incomplete = Counter()
    cv_searches = Counter()
    cv_missing = Counter()
    if valid:
        for fold in range(5):
            tr, te = ix[folds[ix] != fold], ix[folds[ix] == fold]
            assert not set(assigned.fp_group.iloc[tr]) & set(assigned.fp_group.iloc[te])
            rules, forest = fit_rules(tr)
            audit_fit(rules,fold,tr,te)
            pred['shap_rf'][te] = forest.predict(fp[te])
            for method, rr in rules.items():
                mm = {c: match(r) for c, r in rr.items()}
                pred[method][te] = resolve_rules(labels, tr, te, rr, mm)
                for c in classes:
                    c = int(c)
                    if c in mm:
                        binary[method][c][te] = mm[c][te]
                        status = rr[c].get('status')
                        cv_timeouts[method, c] += int(status == 'timeout')
                        cv_incomplete[method, c] += int(status in ('timeout', 'invalid_query','unresolved_empty','below_witness'))
                        if method == 'mcs_rules':
                            cv_searches[method, c] += 1
                        cv_missing[method, c] += int(not mm[c][tr[labels[tr] == c]].any())
                    else:
                        cv_missing[method, c] += 1
                        if method == 'mcs_rules':
                            cv_incomplete[method, c] += 1
        old = pd.read_csv(work/'oof_predictions.csv').scaffold_frequency.to_numpy()
        assert np.array_equal(pred['scaffold_frequency'][ix], old[ix]), 'Scaffold rule predictions changed'
    full, forest = fit_rules(ix)
    audit_fit(full,'full',ix,np.arange(len(labels)))
    audit = cross_fit_audit(pd.DataFrame(audit), assigned) if audit else pd.DataFrame(columns=['method','fit','cluster','status'])
    audit.to_csv(work / 'structure_audit.csv.gz',index=False)
    assigned[['analysis_index','parent_smiles','cluster','cv_fold']].to_csv(work/'audit_members.csv.gz',index=False)
    rows = []
    for method in METHODS:
        for c in classes:
            c = int(c)
            r = full[method].get(c, {})
            hits = match(r) if r else np.zeros(len(labels), bool)
            display_smiles = ''
            inside_hits = np.flatnonzero(hits & (labels == c))
            if method != 'scaffold_frequency' and len(inside_hits) and r.get('query_smarts'):
                display_smiles = example_fragment(mols[inside_hits[0]], r['query_smarts'])
            row = {'cluster': c, 'method': method, 'feature': r.get('feature', ''),
                   'kind': r.get('kind', ''), 'smiles': r.get('smiles', ''), 'display_smiles': display_smiles,
                   'query_smarts': r.get('query_smarts', ''),
                   'status': r.get('status', 'no_rule'), 'search_n': r.get('search_n'),
                   'search_seconds': r.get('search_seconds'), 'search_support': r.get('search_support'),
                   'n_atoms': r.get('n_atoms'), 'n_bit_environments': r.get('n_bit_environments'),
                   'shap_score': r.get('shap_score'), **binary_scores(labels == c, hits),
                   'cv_timeout_folds': cv_timeouts[method, c] if valid else np.nan,
                   'cv_incomplete_folds': cv_incomplete[method, c] if valid else np.nan,
                   'cv_search_folds': cv_searches[method, c] if valid and method == 'mcs_rules' else np.nan,
                   'cv_missing_rule_folds': cv_missing[method, c] if valid else np.nan}
            if valid:
                if method == 'shap_fragment_rules':
                    row.update({'cv_bit_'+k:v for k,v in binary_scores(labels[ix]==c,raw_bits[c][ix]).items()})
                scores = binary_scores(labels[ix] == c, binary[method][c][ix])
                # A timeout/invalid query makes this group's held-out MCS score provisional.
                incomplete = cv_incomplete[method, c] > 0
                row.update({'cv_'+k: np.nan if incomplete else v for k,v in scores.items()})
                row['cv_provisional_target_f1'] = scores['target_f1'] if incomplete else np.nan
            rows.append(row)
    groups = pd.DataFrame(rows, columns=None if rows else ['cluster','method','feature','kind','smiles','query_smarts','status','in_count','in_n','in_rate','out_count','out_n','out_rate','difference','precision','target_f1','cv_timeout_folds','cv_missing_rule_folds','cv_incomplete_folds','cv_search_folds'])
    new_metrics = []
    for method in (*METHODS, 'shap_rf'):
        scores = sa.metrics(labels[ix], pred[method][ix]) if valid else dict(accuracy=np.nan, balanced_accuracy=np.nan, macro_f1=np.nan)
        row = {'model': method, **scores, 'macro_binary_f1': np.nan,
               'cv_timeout_count': np.nan, 'cv_missing_rule_count': np.nan,
               'cv_incomplete_count': np.nan, 'cv_search_count': np.nan,
               'cv_status': 'completed' if valid else 'not_applicable'}
        if valid and method in METHODS:
            tab = groups[groups.method == method]
            row['cv_timeout_count'] = tab.cv_timeout_folds.sum()
            row['cv_incomplete_count'] = tab.cv_incomplete_folds.sum()
            row['cv_missing_rule_count'] = tab.cv_missing_rule_folds.sum()
            if method == 'mcs_rules':
                row['cv_search_count'] = tab.cv_search_folds.sum()
            binary_f1 = tab.cv_target_f1.fillna(tab.cv_provisional_target_f1).mean()
            if row['cv_incomplete_count']:
                # Retain best-effort scores for diagnosis, but never rank them as exact MCS.
                row['cv_status'] = 'incomplete'
                row.update({'provisional_'+k: v for k,v in scores.items()})
                row['provisional_macro_binary_f1'] = binary_f1
                row.update({k: np.nan for k in scores})
            else:
                row['macro_binary_f1'] = binary_f1
        new_metrics.append(row)
    return audit_tables(audit, groups, pd.DataFrame(new_metrics))
