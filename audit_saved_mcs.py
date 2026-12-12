"""Recheck stored MCS candidates without rerunning UMAP or FMCS."""
import argparse
from pathlib import Path
import pandas as pd
from core.candidate_audit import cross_fit_audit, audit_tables

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path,help='Input folder with one directory per collection')
    parser.add_argument('output',type=Path,help='Separate destination for revised CSV files')
    args = parser.parse_args()
    inputs = sorted(args.results.glob('*/structure_audit.csv.gz'))
    if not inputs or args.results.resolve() == args.output.resolve():
        parser.error('Supply an input containing audit records and a different output folder.')
    for path in inputs:
        folder = path.parent
        output = args.output / folder.name
        audit = cross_fit_audit(pd.read_csv(path,dtype={'fit':str}),
                                pd.read_csv(folder/'audit_members.csv.gz'))
        groups, metrics = audit_tables(audit,pd.read_csv(folder/'cluster_scaffold_summary.csv'),
                                       pd.read_csv(folder/'metrics.csv'))
        output.mkdir(exist_ok=True,parents=True)
        audit.to_csv(output/path.name,index=False)
        groups.to_csv(output/'cluster_scaffold_summary.csv',index=False)
        metrics.to_csv(output/'metrics.csv',index=False)
        print(folder.name, flush=True)

if __name__ == '__main__':
    main()
