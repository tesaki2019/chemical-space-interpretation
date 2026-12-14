"""Assemble manuscript tables from the same final dataset outputs."""
from pathlib import Path
import pandas as pd

RULE_NAMES = {
    'scaffold_frequency': 'Single-scaffold rules',
    'mcs_rules': 'MCS rules',
    'shap_fragment_rules': 'SHAP fragment rules',
}
TREE = 'scaffold_physchem_d4'
MODEL_NAMES = {**RULE_NAMES, TREE: 'Combined tree'}


def rule_scores(frame):
    """Two held-out F1 measures for each structural method, with MCS status."""
    columns = ['model', 'macro_binary_f1', 'macro_f1', 'cv_status',
               'provisional_macro_binary_f1', 'provisional_macro_f1']
    return frame.set_index('model').loc[list(RULE_NAMES)].reset_index()[columns]


FIGURES = tuple(f'Figure_{i}.tiff' for i in range(1, 5))
TABLES = ('Table_1.csv', 'Table_2.csv', 'Table_S1.csv', 'Table_S2.csv',
          'Table_S3.csv', 'Table_S4.csv')


def aggregate(results, datasets, model_names, timeout, threshold, plot):
    """Do not combine old search settings or missing paper panels."""
    output = results / 'manuscript'
    tables, groups, sensitivity = {}, [], []
    for slug in datasets:
        folder = results / slug
        files = ('metrics.csv', 'cluster_scaffold_summary.csv', 'sensitivity.csv', 'overview.tiff')
        if not all((folder / f).is_file() for f in files):
            return None
        table = pd.read_csv(folder / files[0])
        if ('sampling_seed' not in table or 'protocol' not in table or
                not table.sampling_seed.eq(42).all() or not table.protocol.eq('review-3').all()):
            return None
        if (len(table) != len(model_names) or set(table.model) != set(model_names)
                or not table.mcs_search_scope.eq('all_group_members').all()
                or not table.mcs_timeout_seconds.eq(timeout).all()
                or not table.mcs_threshold.eq(threshold).all()):
            return None
        tables[slug] = table
        groups.append(pd.read_csv(folder / files[1]).assign(dataset=slug))
        sensitivity.append(pd.read_csv(folder / files[2]).assign(dataset=slug))
    if not all((output / f).is_file() for f in FIGURES[:3]):
        return None
    metrics = pd.concat([t.assign(dataset=slug) for slug, t in tables.items()], ignore_index=True)
    structural = pd.concat(groups, ignore_index=True)
    counts = ['dataset', 'n_raw', 'n_valid', 'n_unique_parents', 'n_analyzed',
              'n_clusters', 'n_unassigned', 'n_unembedded']
    def named(frame, column='model'):
        frame = frame.copy()
        frame[column] = frame[column].map(model_names).fillna(frame[column])
        return frame
    def write(frame, filename):
        if 'dataset' in frame:
            frame = frame[['dataset'] + [c for c in frame if c != 'dataset']]
        frame.to_csv(output / filename, index=False, na_rep='NA')
    included = metrics[counts].drop_duplicates().assign(disposition='Included')
    excluded = pd.DataFrame([{'dataset':'PDBbind','disposition':'Excluded: no DBSCAN groups in exploratory map'},
                             {'dataset':'QM7b','disposition':'Excluded: no explicit bonds in inspected source'}])
    write(pd.concat([included,excluded],ignore_index=True), 'Table_1.csv')
    write(named(rule_scores(tables['bbbp'])), 'Table_2.csv')
    rule_tables = [rule_scores(table).assign(dataset=slug) for slug, table in tables.items()]
    write(named(pd.concat(rule_tables, ignore_index=True)), 'Table_S1.csv')
    write(named(structural, 'method'), 'Table_S2.csv')
    write(pd.concat(sensitivity, ignore_index=True), 'Table_S3.csv')
    mcs = metrics.loc[metrics.model.eq('mcs_rules'), ['dataset', 'mcs_timeout_seconds',
        'mcs_threshold', 'cv_status', 'cv_search_count', 'cv_timeout_count',
        'cv_incomplete_count', 'cv_cross_fit_downgrades', 'cv_nonring_downgrades', 'cv_missing_rule_count', 'provisional_macro_f1']].copy()
    full = structural[structural.method.eq('mcs_rules')]
    full = full.groupby('dataset').status.agg(full_search_count='size',
        full_timeout_count=lambda x: x.eq('timeout').sum(),
        full_unresolved_count=lambda x: x.isin(['unresolved_empty','below_witness','below_cross_fit_witness','below_nonring_bond']).sum(),
        full_empty_count=lambda x: x.eq('unresolved_empty').sum(),
        full_benzene_downgrades=lambda x: x.eq('below_witness').sum(),
        full_cross_fit_downgrades=lambda x: x.eq('below_cross_fit_witness').sum(),
        full_nonring_downgrades=lambda x: x.eq('below_nonring_bond').sum(),
        full_passed_count=lambda x: x.isin(['completed','single_member']).sum(),
        full_invalid_count=lambda x: x.eq('invalid_query').sum()).reset_index()
    write(mcs.merge(full, on='dataset', how='left'), 'Table_S4.csv')
    path = output / FIGURES[3]
    plot(tables, path, model_names)
    return path
