"""Reproducible interpretation of fixed chemical maps with scaffold/property trees.

This is descriptive map-label fidelity, not prospective property prediction.
All scientific settings are recorded in STUDY_CONFIG and per-dataset outputs.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMBA_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, rdFingerprintGenerator, rdSubstructLibrary
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.cluster import DBSCAN
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
PHYS = ['MolWt','MolLogP','TPSA','HBD','HBA','RotB','AromaticRings','RingCount','Heteroatoms','FractionCSP3']
STUDY_CONFIG = {
    'fingerprint': {'method':'Morgan','radius':2,'bits':2048,'includeChirality':False},
    'umap': {'n_neighbors':25,'min_dist':0.0,'n_components':2,'metric':'jaccard','n_jobs':1},
    'primary_seed':42, 'replication_seeds':[0,1],
    'sampling_seed':42, 'max_unique_parents':20000,
    'clustering':{'method':'DBSCAN','eps':0.25,'min_samples':15,'normalization':'center and divide both axes by common root-mean-axis-variance'},
    'tree':{'max_depth':4,'min_samples_leaf':10,'class_weight':None,'random_state':42},
    'scaffold_gate':{'min_training_origins':3,'min_training_matches':10,'min_training_nonmatches':10},
    'cv':{'method':'StratifiedGroupKFold','n_splits':5,'shuffle':True,'random_state':42,'groups':'identical Morgan fingerprints'},
    'preprocessing':'RDKit sanitization; largest carbon-containing fragment (or largest fragment if none contains carbon); canonical non-isomeric SMILES; duplicate connectivity parents removed; no explicit uncharging or tautomer canonicalization',
    'scope':'Conditional fidelity to labels defined by an embedding of the full analysed sample; no endpoint labels are used.'
}
RDLogger.DisableLog('rdApp.*')

def log(event, **kw):
    # Public notebooks report completed stages rather than internal JSON.
    if event == 'prepared':
        print(f"  1. Structures: {kw['n_raw']:,} records, {kw['n_analysed']:,} parents", flush=True)
    elif event == 'features':
        print(f"  2. Features: {kw['scaffold_candidates']:,} scaffold queries and {len(PHYS)} descriptors", flush=True)
    elif event == 'primary_complete':
        print(f"  3. Map and models: {kw['clusters']} groups", flush=True)
    elif event == 'stability':
        print(f"  4. Sensitivity: seed {kw['seed']} completed", flush=True)

def write_json(path, obj):
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=convert,allow_nan=False))

def read_manifest(root=ROOT):
    return json.loads((root/'data/metadata/dataset_manifest.json').read_text())['datasets']

def cache_signature(path, expected):
    """Reject stale cache metadata; archived pre-release caches are sealed once."""
    if path.exists():
        if json.loads(path.read_text())!=expected:
            raise ValueError(f'Cache signature changed for {path.name}; request a full rebuild with force=True / --force.')
    else:
        write_json(path,expected)

def get_entry(slug, root=ROOT):
    return next(x for x in read_manifest(root) if x['slug']==slug)

def choose_parent(smiles):
    mol=Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumHeavyAtoms()==0:return None,0
    frags=Chem.GetMolFrags(mol,asMols=True,sanitizeFrags=True)
    ordered=sorted(frags,key=lambda m:(-int(any(a.GetAtomicNum()==6 for a in m.GetAtoms())),
        -m.GetNumHeavyAtoms(),Chem.MolToSmiles(m,isomericSmiles=False)))
    parent=ordered[0]
    return Chem.MolToSmiles(parent,isomericSmiles=False),len(frags)

def prepare_dataset(entry, root=ROOT, max_parents=20000, force=False, out=None):
    out=Path(out) if out is not None else root/'results'/entry['slug']
    out.mkdir(parents=True,exist_ok=True)
    prep=out/'preprocessing.json'
    if prep.exists() and not force:
        saved=json.loads(prep.read_text())
        if saved.get('sampling_seed') != STUDY_CONFIG['sampling_seed']:
            raise ValueError('Sampling seed changed; rebuild the dataset.')
        if saved['max_unique_parents']!=max_parents:raise ValueError('Cached cap differs; use --force or a different output root.')
        if saved['source_sha256']!=hashlib.sha256((root/entry['structure_path']).read_bytes()).hexdigest():
            raise ValueError('Source content changed; use --force to rebuild all dependent outputs.')
        if saved['preprocessing']!=STUDY_CONFIG['preprocessing']:
            raise ValueError('Preprocessing policy changed; use --force.')
        return pd.read_csv(out/'parents.csv'),saved
    path=root/entry['structure_path']
    if not str(entry['structure_format']).startswith('csv'):
        raise ValueError(f'Expected a raw or SDF-derived CSV: {entry["structure_format"]}')
    id_col=entry.get('id_column');smi_col=entry['smiles_column']
    cols=[smi_col]+([id_col] if id_col and id_col!=smi_col else [])
    source=pd.read_csv(path,usecols=cols)
    rows=[];start=time.monotonic()
    raw_smiles=source[smi_col].to_numpy()
    raw_ids=source[id_col].astype(str).to_numpy() if id_col else np.arange(len(source)).astype(str)
    for i,(smi,sid) in enumerate(zip(raw_smiles,raw_ids)):
        try: parent,nfrags=choose_parent(smi)
        except Exception: parent,nfrags=None,0
        rows.append({'source_row':i,'source_id':sid,'smiles':str(smi),'parent_smiles':parent,'n_fragments':nfrags,'valid':parent is not None})
        if (i+1)%50000==0:log('preprocessing',dataset=entry['slug'],rows=i+1,seconds=round(time.monotonic()-start,1))
    mapping=pd.DataFrame(rows)
    valid=mapping[mapping.valid].copy()
    unique=valid.drop_duplicates('parent_smiles',keep='first').copy()
    # Selection is independent of all task labels, map coordinates, and model scores.
    rng=np.random.default_rng(STUDY_CONFIG['sampling_seed'])
    if len(unique)>max_parents:
        selected=np.sort(rng.choice(len(unique),max_parents,replace=False))
        parents=unique.iloc[selected].copy()
    else:parents=unique.copy()
    parents=parents.reset_index(drop=True)
    parents['analysis_index']=np.arange(len(parents))
    selected_map=dict(zip(parents.parent_smiles,parents.analysis_index))
    mapping['analysis_index']=mapping.parent_smiles.map(selected_map).fillna(-1).astype(int)
    mapping.to_csv(out/'source_mapping.csv.gz',index=False)
    unique[['source_row','source_id','parent_smiles']].to_csv(out/'all_unique_parents.csv.gz',index=False)
    parents.to_csv(out/'parents.csv',index=False)
    stats={'dataset':entry['slug'],'name':entry['name'],'n_raw':len(source),'n_valid':len(valid),
        'n_invalid':int((~mapping.valid).sum()),'n_multifragment_valid':int((valid.n_fragments>1).sum()),
        'n_unique_parents':len(unique),'n_duplicate_connectivities':len(valid)-len(unique),
        'n_analysed':len(parents),'max_unique_parents':max_parents,'sampled':len(unique)>max_parents,
        'sampling_seed':STUDY_CONFIG['sampling_seed'],'preprocessing':STUDY_CONFIG['preprocessing'],
        'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'parent_order_sha256':hashlib.sha256('\n'.join(parents.parent_smiles).encode()).hexdigest()}
    write_json(prep,stats);log('prepared',**stats)
    return parents,stats

def make_query(smi, generic=False):
    mol=Chem.MolFromSmiles(smi)
    if mol is None:return None
    if generic:
        p=Chem.AdjustQueryParameters();p.makeAtomsGeneric=True;p.makeBondsGeneric=True
        p.adjustDegree=False;p.adjustRingCount=False
        return Chem.AdjustQueryProperties(mol,p)
    return mol

def make_features(parents, out, force=False):
    feature_signature={'analysis_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'parent_order_sha256':hashlib.sha256('\n'.join(parents.parent_smiles).encode()).hexdigest(),
        'rdkit_version':importlib.metadata.version('rdkit'),'feature_parameters':STUDY_CONFIG,
        'physicochemical_columns':PHYS}
    if (out/'feature_matrix.npz').exists() and not force:
        arrays=np.load(out/'feature_matrix.npz')
        assert arrays['X'].shape[0]==len(parents) and arrays['fingerprints'].shape[0]==len(parents)
        cache_signature(out/'feature_cache_signature.json',feature_signature)
        return arrays['X'],arrays['scaffold_presence'],arrays['fingerprints'],json.loads((out/'scaffold_catalog.json').read_text()),json.loads((out/'feature_names.json').read_text())
    mols=[Chem.MolFromSmiles(s) for s in parents.parent_smiles]
    assert all(m is not None for m in mols)
    fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    fp=np.vstack([fpgen.GetFingerprintAsNumPy(m) for m in mols]).astype(np.uint8)
    assert np.all(fp.sum(axis=1)>0), 'An empty fingerprint needs an explicit handling rule.'
    props=np.array([[Descriptors.MolWt(m),Descriptors.MolLogP(m),rdMolDescriptors.CalcTPSA(m),
        Lipinski.NumHDonors(m),Lipinski.NumHAcceptors(m),Lipinski.NumRotatableBonds(m),
        Lipinski.NumAromaticRings(m),Lipinski.RingCount(m),Lipinski.NumHeteroatoms(m),
        rdMolDescriptors.CalcFractionCSP3(m)] for m in mols],float)
    origins=defaultdict(list);exact=[];generic=[];generic_status=[]
    for i,m in enumerate(mols):
        sc=MurckoScaffold.GetScaffoldForMol(m)
        if sc.GetNumHeavyAtoms()==0:
            exact.append('');generic.append('');generic_status.append('no_ring_scaffold');origins[('absence','')].append(i);continue
        a=Chem.MolToSmiles(sc,isomericSmiles=False)
        try:
            b=Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc),isomericSmiles=False)
            generic_status.append('ok')
        except (ValueError,RuntimeError) as exc:
            # Replacing a hypervalent atom by carbon can make the generic
            # framework invalid. Retain the molecule and its typed scaffold.
            b='';generic_status.append('unavailable_'+type(exc).__name__)
        exact.append(a);generic.append(b);origins[('exact',a)].append(i)
        if b:origins[('generic',b)].append(i)
    catalog=[];skipped_queries=[]
    # Any candidate passing a training-origin gate must occur >=3 times globally.
    # This computational prefilter therefore cannot introduce held-out-only queries.
    for (kind,smi),ix in sorted(origins.items()):
        if len(ix)<3:continue
        q=None if kind=='absence' else make_query(smi,kind=='generic')
        if kind!='absence' and q is None:
            skipped_queries.append({'kind':kind,'smiles':smi,'n_origins':len(ix),'reason':'scaffold_SMILES_failed_to_parse'})
            continue
        catalog.append({'id':f'S{len(catalog)+1:04d}','kind':kind,'smiles':smi,
            'query_smarts':None if q is None else Chem.MolToSmarts(q),
            'n_atoms':0 if q is None else q.GetNumAtoms(),'origins':ix})
    lib=rdSubstructLibrary.SubstructLibrary(rdSubstructLibrary.MolHolder(),rdSubstructLibrary.PatternHolder())
    for m in mols:lib.AddMol(m)
    xs=np.zeros((len(mols),len(catalog)),np.uint8)
    matching_start=time.monotonic()
    for j,c in enumerate(catalog):
        if c['kind']=='absence':xs[c['origins'],j]=1
        else:
            q=make_query(c['smiles'],c['kind']=='generic')
            hits=lib.GetMatches(q,useChirality=False,numThreads=1,maxResults=len(mols))
            xs[list(hits),j]=1
        if (j+1)%100==0:
            log('scaffold_matching',dataset=out.name,completed=j+1,total=len(catalog),seconds=round(time.monotonic()-matching_start,1))
    X=np.column_stack([props,xs]).astype(np.float32)
    assert np.isfinite(X).all()
    names=PHYS+[c['id'] for c in catalog]
    np.savez_compressed(out/'feature_matrix.npz',X=X,scaffold_presence=xs,fingerprints=fp)
    write_json(out/'feature_cache_signature.json',feature_signature)
    write_json(out/'scaffold_catalog.json',catalog);write_json(out/'feature_names.json',names)
    pd.DataFrame(skipped_queries,columns=['kind','smiles','n_origins','reason']).to_csv(out/'unavailable_scaffold_queries.csv',index=False)
    pd.DataFrame({'analysis_index':np.arange(len(mols)),'exact_scaffold':exact,'generic_framework':generic,
        'generic_status':generic_status,'no_ring_scaffold':[not x for x in exact]}).to_csv(out/'molecular_scaffolds.csv',index=False)
    log('features',dataset=out.name,n=len(mols),scaffold_candidates=len(catalog))
    return X,xs,fp,catalog,names

def normalize_map(z):
    finite=np.isfinite(z).all(axis=1)
    scale=np.sqrt(np.var(z[finite],axis=0).mean())
    if scale<=0:raise ValueError('Degenerate embedding')
    return (z-z[finite].mean(axis=0))/scale

def cluster_map(z, eps=0.25, min_samples=15):
    # UMAP can leave vertices with no non-unit Jaccard connection unembedded.
    # Keep these rows in provenance, and exclude them from density clustering.
    finite=np.isfinite(z).all(axis=1)
    if finite.sum()<2:return np.full(len(z),-1,int)
    labs=np.full(len(z),-1,int)
    labs[finite]=DBSCAN(eps=eps,min_samples=min_samples).fit_predict(normalize_map(z)[finite])
    order=sorted(set(labs)-{-1},key=lambda k:(-np.sum(labs==k),int(k)))
    renumber={old:i for i,old in enumerate(order)}
    return np.array([renumber.get(k,-1) for k in labs],int)

def embed(fp, out, seed=42, neighbors=25, force=False):
    path=out/f'embedding_seed{seed}_n{neighbors}.npy'
    signature={'fingerprint_sha256':hashlib.sha256(fp.tobytes()).hexdigest(),
        'umap_version':importlib.metadata.version('umap-learn'),'parameters':STUDY_CONFIG['umap'],
        'seed':int(seed),'n_neighbors_actual':min(neighbors,len(fp)-1),'shape':list(fp.shape)}
    meta=out/f'embedding_seed{seed}_n{neighbors}_signature.json'
    if path.exists() and not force:
        z=np.load(path);assert z.shape==(len(fp),2)
        cache_signature(meta,signature)
        return z
    import umap
    start=time.monotonic()
    mapper=umap.UMAP(n_neighbors=min(neighbors,len(fp)-1),min_dist=0.0,n_components=2,
        metric='jaccard',random_state=seed,n_jobs=1)
    z=mapper.fit_transform(sparse.csr_matrix(fp.astype(np.float32)))
    np.save(path,z)
    write_json(meta,signature)
    if seed==42 and neighbors==25:joblib.dump(mapper,out/'umap_model.joblib',compress=3)
    log('embedding',dataset=out.name,seed=seed,neighbors=neighbors,n=len(fp),seconds=round(time.monotonic()-start,2))
    return z

def metrics(y,p):
    if len(np.unique(y))<2:return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':None,'macro_f1':None}
    return {'accuracy':float(accuracy_score(y,p)),'balanced_accuracy':float(balanced_accuracy_score(y,p)),
        'macro_f1':float(f1_score(y,p,average='macro',zero_division=0))}

def eligible_columns(train, panel, xs, origins):
    base=np.arange(len(PHYS))
    if panel=='physchem':return base
    support=xs[train].sum(axis=0)
    ok=(origins[train].sum(axis=0)>=3)&(support>=10)&(support<=len(train)-10)
    sc=len(PHYS)+np.flatnonzero(ok)
    if panel=='scaffold_only':return sc
    return np.r_[base,sc]

def fit_tree(X,y,cols,depth=4):
    if len(cols)==0:
        # A zero-column scaffold panel has a transparent constant fallback.
        cols=np.array([],int);data=np.zeros((len(X),1))
    else:data=X[:,cols]
    tree=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=10,random_state=42).fit(data,y)
    return tree

def tree_predict(tree,X,cols):
    return tree.predict(X[:,cols] if len(cols) else np.zeros((len(X),1)))

def frequency_predict(Xtr,ytr,Xte,cols):
    """One present-scaffold rule per class, selected by training F1.

    Resolve multiple matching rules by training precision, then F1, then class
    count; use the training majority class if no selected scaffold is present.
    This is a simple frequency-based reference, not an optimal rule learner.
    """
    majority=Counter(ytr).most_common(1)[0][0]
    pred=np.full(len(Xte),majority,int);rules=[]
    if not len(cols):return pred,rules
    xx=Xtr[:,cols].astype(bool)
    support=xx.sum(axis=0)
    for c in sorted(np.unique(ytr)):
        truth=ytr==c;tp=xx[truth].sum(axis=0)
        f1=2*tp/np.maximum(support+truth.sum(),1)
        best=int(np.argmax(f1))
        if tp[best]>0:
            rules.append({'cluster':int(c),'column':int(cols[best]),'precision':float(tp[best]/support[best]),
                'f1':float(f1[best]),'class_count':int(truth.sum())})
    rules.sort(key=lambda r:(r['precision'],r['f1'],r['class_count'],-r['cluster']))
    for r in rules:pred[Xte[:,r['column']]>0.5]=r['cluster']
    return pred,rules

def node_records(tree,X,cols,labels,classes,names):
    data=X[:,cols] if len(cols) else np.zeros((len(X),1));paths=tree.decision_path(data)
    nodes=[]
    for node in range(tree.tree_.node_count):
        ids=np.flatnonzero(paths[:,node].toarray().ravel())
        counts={str(int(c)):int(np.sum(labels[ids]==c)) for c in classes}
        winner=int(tree.classes_[np.argmax(tree.tree_.value[node,0])]);f=int(tree.tree_.feature[node])
        nodes.append({'node':node,'left':int(tree.tree_.children_left[node]),'right':int(tree.tree_.children_right[node]),
            'feature':names[cols[f]] if f>=0 and len(cols) else None,'threshold':float(tree.tree_.threshold[node]),
            'n':len(ids),'counts':counts,'predicted_cluster':winner,
            'raw_prediction_fraction':counts[str(winner)]/len(ids) if len(ids) else 0.0})
    return nodes

def evaluate_labels(X,xs,catalog,names,groups,labels,out,save=True,depth=4):
    ix=np.flatnonzero(labels>=0);classes=np.unique(labels[ix]);n=len(labels)
    origins=np.zeros((n,len(catalog)),bool)
    for j,c in enumerate(catalog):origins[c['origins'],j]=True
    folds=np.full(n,-1,int);models={};allnodes={};rows=[];foldrows=[];used=[];allpred={}
    valid_cv=len(classes)>=2 and len(set(groups[ix]))>=5
    splits=[]
    if valid_cv:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
            splits=[(ix[a],ix[b]) for a,b in splitter.split(X[ix],labels[ix],groups[ix])]
        for k,(tr,te) in enumerate(splits):
            assert not(set(groups[tr])&set(groups[te]));folds[te]=k
    if not len(ix):
        empty_models=[(f'{p}_d{depth}',p,depth) for p in ['physchem','scaffold_only','scaffold_physchem']]
        empty_models += [('scaffold_frequency','scaffold_only',None),('majority_baseline','none',None)]
        rows=[{'model':key,'panel':panel,'max_depth':d,'n_leaves':0 if d is not None else None,
            'n_features':None,'accuracy':None,'balanced_accuracy':None,'macro_f1':None,
            'train_accuracy':None,'train_balanced_accuracy':None,'train_macro_f1':None} for key,panel,d in empty_models]
        allnodes={key:[] for key,panel,d in empty_models if d is not None}
        if save:
            pd.DataFrame(rows).to_csv(out/'model_metrics.csv',index=False)
            pd.DataFrame(columns=['model','fold','n_train','n_test','n_features','accuracy','balanced_accuracy','macro_f1']).to_csv(out/'fold_metrics.csv',index=False)
            pd.DataFrame(columns=['model','fit','fold','feature']).to_csv(out/'used_features.csv',index=False)
            write_json(out/'tree_nodes.json',allnodes);joblib.dump({},out/'models.joblib')
            frame=pd.DataFrame({'analysis_index':np.arange(n),'cluster':labels,'cv_fold':folds,'fp_group':groups})
            for key,panel,d in empty_models:
                frame[key]=np.nan
                if d is not None:(out/f'{key}_rules.txt').write_text('Not applicable: no assigned molecules under the fixed clustering settings.\n')
            frame.to_csv(out/'oof_predictions.csv',index=False)
            write_json(out/'scaffold_frequency_rules.json',[])
        return {'metrics':rows,'models':{},'nodes':allnodes,'predictions':{},'fold_ids':folds,'used_features':[],'valid_cv':False}
    for panel in ['physchem','scaffold_only','scaffold_physchem']:
        key=f'{panel}_d{depth}';pred=np.full(n,-99,int)
        for fold,(tr,te) in enumerate(splits):
            cols=eligible_columns(tr,panel,xs,origins)
            tree=fit_tree(X[tr],labels[tr],cols,depth)
            pred[te]=tree_predict(tree,X[te],cols)
            foldrows.append({'model':key,'fold':fold,'n_train':len(tr),'n_test':len(te),'n_features':len(cols),**metrics(labels[te],pred[te])})
            if len(cols):
                for f in sorted(set(tree.tree_.feature[tree.tree_.feature>=0])):
                    used.append({'model':key,'fit':'cv','fold':fold,'feature':names[cols[f]]})
        cols=eligible_columns(ix,panel,xs,origins)
        tree=fit_tree(X[ix],labels[ix],cols,depth);fitted=tree_predict(tree,X[ix],cols)
        sc=metrics(labels[ix],pred[ix]) if valid_cv else {'accuracy':None,'balanced_accuracy':None,'macro_f1':None}
        rows.append({'model':key,'panel':panel,'max_depth':depth,'n_leaves':int(tree.get_n_leaves()),'n_features':len(cols),
            **sc,**{'train_'+k:v for k,v in metrics(labels[ix],fitted).items()}})
        models[key]={'tree':tree,'columns':cols,'feature_names':[names[j] for j in cols]}
        allnodes[key]=node_records(tree,X[ix],cols,labels[ix],classes,names)
        allpred[key]=pred
        if len(cols):
            for f in sorted(set(tree.tree_.feature[tree.tree_.feature>=0])):
                used.append({'model':key,'fit':'all_clustered_rows','fold':-1,'feature':names[cols[f]]})
        if save:
            (out/f'{key}_rules.txt').write_text(export_text(tree,feature_names=[names[j] for j in cols] if len(cols) else ['constant']))
            if valid_cv:
                pd.DataFrame(classification_report(labels[ix],pred[ix],labels=classes,output_dict=True,zero_division=0)).T.to_csv(out/f'{key}_class_report.csv')
                pd.DataFrame(confusion_matrix(labels[ix],pred[ix],labels=classes),index=classes,columns=classes).to_csv(out/f'{key}_confusion.csv')
    for key in ['scaffold_frequency','majority_baseline']:
        pred=np.full(n,-99,int)
        for fold,(tr,te) in enumerate(splits):
            if key=='majority_baseline':pred[te]=Counter(labels[tr]).most_common(1)[0][0]
            else:
                cols=eligible_columns(tr,'scaffold_only',xs,origins)
                pred[te],_=frequency_predict(X[tr],labels[tr],X[te],cols)
        sc=metrics(labels[ix],pred[ix]) if valid_cv else {'accuracy':None,'balanced_accuracy':None,'macro_f1':None}
        rows.append({'model':key,'panel':'scaffold_only' if key=='scaffold_frequency' else 'none','max_depth':None,
            'n_leaves':None,'n_features':None,**sc})
        allpred[key]=pred
        if save and valid_cv:
            pd.DataFrame(classification_report(labels[ix],pred[ix],labels=classes,output_dict=True,zero_division=0)).T.to_csv(out/f'{key}_class_report.csv')
    if save:
        pd.DataFrame(rows).to_csv(out/'model_metrics.csv',index=False)
        pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False)
        pd.DataFrame(used).to_csv(out/'used_features.csv',index=False)
        write_json(out/'tree_nodes.json',allnodes);joblib.dump(models,out/'models.joblib')
        predframe=pd.DataFrame({'analysis_index':np.arange(n),'cluster':labels,'cv_fold':folds,'fp_group':groups})
        for k,p in allpred.items():predframe[k]=np.where((labels>=0)&valid_cv,p,np.nan)
        predframe.to_csv(out/'oof_predictions.csv',index=False)
        cols=eligible_columns(ix,'scaffold_only',xs,origins)
        _,rules=frequency_predict(X[ix],labels[ix],X[ix],cols)
        for r in rules:r['feature']=names[r['column']]
        write_json(out/'scaffold_frequency_rules.json',rules)
    return {'metrics':rows,'models':models,'nodes':allnodes,'predictions':allpred,'fold_ids':folds,'used_features':used,'valid_cv':valid_cv}

def neighborhood_check(fp,labels,groups,out,max_queries=1500):
    clustered=np.flatnonzero(labels>=0)
    if not len(clustered):
        pd.DataFrame(columns=['analysis_index','cluster','same_cluster_top5','chance_from_cluster_size','excess_over_size_baseline','nearest_distinct_fp_similarity','boundary_tie_count']).to_csv(out/'original_space_queries.csv',index=False)
        pd.DataFrame(columns=['cluster','n_queries','mean_top5_same_cluster','expected_from_size','excess_over_size_baseline','mean_nearest_distinct_fp_similarity']).to_csv(out/'original_space_checks.csv',index=False)
        return
    rng=np.random.default_rng(20261128)
    idx=np.sort(rng.choice(clustered,min(max_queries,len(clustered)),replace=False))
    # RDKit bulk similarity avoids a dense all-by-all distance matrix.
    bits=[DataStructs.CreateFromBitString(''.join('1' if b else '0' for b in row)) for row in fp]
    rows=[];allidx=np.arange(len(fp))
    for i in idx:
        sim=np.array(DataStructs.BulkTanimotoSimilarity(bits[i],bits))
        eligible=groups!=groups[i];sim[~eligible]=-1
        nvalid=int(eligible.sum());k=min(5,nvalid)
        if not k:continue
        boundary=np.partition(sim[eligible],-k)[-k]
        strictly=np.flatnonzero(eligible&(sim>boundary))
        tied=np.flatnonzero(eligible&(sim==boundary))
        order=np.r_[strictly,tied[:k-len(strictly)]]
        observed=float(np.mean(labels[order]==labels[i]))
        expected=float(np.mean(labels[eligible]==labels[i]))
        rows.append({'analysis_index':int(i),'cluster':int(labels[i]),'same_cluster_top5':observed,
            'chance_from_cluster_size':expected,'excess_over_size_baseline':observed-expected,'nearest_distinct_fp_similarity':float(sim[order].max()),
            'boundary_tie_count':int(len(tied))})
    tab=pd.DataFrame(rows);tab.to_csv(out/'original_space_queries.csv',index=False)
    agg=tab.groupby('cluster').agg(n_queries=('analysis_index','size'),mean_top5_same_cluster=('same_cluster_top5','mean'),
        expected_from_size=('chance_from_cluster_size','mean'),excess_over_size_baseline=('excess_over_size_baseline','mean'),
        mean_nearest_distinct_fp_similarity=('nearest_distinct_fp_similarity','mean')).reset_index()
    agg.to_csv(out/'original_space_checks.csv',index=False)

def rule_sets(bundle,X):
    tree=bundle['tree'];cols=bundle['columns'];pred=tree_predict(tree,X,cols)
    return {int(c):pred==c for c in tree.classes_}

def stability_analysis(fp,X,xs,catalog,names,groups,z,labels,ref,out,seeds,force=False):
    summary=[];matches=[];features=[]
    primary='scaffold_physchem_d4'
    ref_features={n['feature'] for n in ref['nodes'].get(primary,[]) if n['feature']}
    ref_sets=rule_sets(ref['models'][primary],X) if primary in ref['models'] else {}
    for seed in seeds:
        zz=embed(fp,out,seed=seed,force=force);yy=cluster_map(zz)
        trial=evaluate_labels(X,xs,catalog,names,groups,yy,out,save=False)
        both=(labels>=0)&(yy>=0)
        selected={n['feature'] for n in trial['nodes'].get(primary,[]) if n['feature']}
        union=ref_features|selected
        sc=next((m for m in trial['metrics'] if m['model']==primary),{})
        summary.append({'seed':seed,'n_clusters':len(set(yy)-{-1}),'n_noise':int(sum(yy<0)),
            'n_unembedded':int((~np.isfinite(zz).all(axis=1)).sum()),
            'ARI_all':float(adjusted_rand_score(labels,yy)),
            'ARI_nonnoise_both':float(adjusted_rand_score(labels[both],yy[both])) if both.sum()>1 else None,
            'primary_macro_f1':sc.get('macro_f1'),'primary_accuracy':sc.get('accuracy'),
            'used_feature_jaccard':len(ref_features&selected)/len(union) if union else None})
        alt_sets=rule_sets(trial['models'][primary],X) if primary in trial['models'] else {}
        for f in sorted(selected):features.append({'seed':seed,'feature':f})
        for k in sorted(set(labels)-{-1}):
            pairs=[(int(c),float(np.sum((labels==k)&(yy==c))/np.sum((labels==k)|(yy==c)))) for c in sorted(set(yy)-{-1})]
            if not pairs:continue
            c,j=max(pairs,key=lambda pair:pair[1]);a=ref_sets.get(k,np.zeros(len(labels),bool));b=alt_sets.get(c,np.zeros(len(labels),bool))
            u=int(np.sum(a|b))
            matches.append({'reference_cluster':int(k),'seed':seed,'best_match_cluster':c,'cluster_jaccard':j,
                'prediction_set_jaccard':float(np.sum(a&b)/u) if u else None,
                'reference_predicted_n':int(a.sum()),'matched_predicted_n':int(b.sum())})
        pd.DataFrame({'analysis_index':np.arange(len(labels)),'UMAP_0':zz[:,0],'UMAP_1':zz[:,1],'cluster':yy,
            'embedded':np.isfinite(zz).all(axis=1)}).to_csv(out/f'seed_{seed}_assignments.csv',index=False)
        write_json(out/f'seed_{seed}_tree_nodes.json',trial['nodes'])
        log('stability',dataset=out.name,**summary[-1])
    pd.DataFrame(summary).to_csv(out/'cluster_seed_sensitivity.csv',index=False)
    pd.DataFrame(matches,columns=['reference_cluster','seed','best_match_cluster','cluster_jaccard','prediction_set_jaccard','reference_predicted_n','matched_predicted_n']).to_csv(out/'cluster_seed_matches.csv',index=False)
    pd.DataFrame(features,columns=['seed','feature']).to_csv(out/'seed_used_features.csv',index=False)
    return summary

def run_dataset(slug,root=ROOT,seeds=(0,1),max_parents=20000,force=False,skip_neighbors=False,out=None):
    start=time.monotonic();entry=get_entry(slug,root)
    out=Path(out) if out is not None else root/'results'/slug
    parents,prep=prepare_dataset(entry,root,max_parents,force,out=out)
    X,xs,fp,catalog,names=make_features(parents,out,force)
    groups=np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in np.packbits(fp,axis=1)])
    z=embed(fp,out,force=force);labels=cluster_map(z)
    ref=evaluate_labels(X,xs,catalog,names,groups,labels,out)
    assigned=parents.copy();assigned['UMAP_0']=z[:,0];assigned['UMAP_1']=z[:,1];assigned['cluster']=labels
    embedded=np.isfinite(z).all(axis=1)
    assigned['embedded']=embedded
    assigned['assignment_status']=np.where(~embedded,'unembedded',np.where(labels<0,'dbscan_noise','clustered'))
    assigned['fp_group']=groups;assigned['cv_fold']=ref['fold_ids']
    for j,name in enumerate(PHYS):assigned[name]=X[:,j]
    assigned['no_ring_scaffold']=pd.read_csv(out/'molecular_scaffolds.csv').no_ring_scaffold
    assigned.to_csv(out/'molecule_assignments.csv',index=False)
    epsrows=[]
    for eps in [0.15,0.20,0.25,0.30,0.35]:
        yy=cluster_map(z,eps=eps)
        epsrows.append({'eps':eps,'n_clusters':len(set(yy)-{-1}),'n_noise':int(sum(yy<0)),
            'ARI_vs_reference_all_rows':float(adjusted_rand_score(labels,yy))})
    pd.DataFrame(epsrows).to_csv(out/'clustering_eps_sensitivity.csv',index=False)
    if not skip_neighbors:neighborhood_check(fp,labels,groups,out)
    core_summary={**prep,'n_molecules':len(parents),'n_unique_fp':len(set(groups)),
        'n_clusters':len(set(labels)-{-1}),'n_clustered':int(sum(labels>=0)),'n_noise':int(sum(labels<0)),
        'n_unassigned':int(sum(labels<0)),'n_unembedded':int((~embedded).sum()),
        'n_dbscan_noise':int(((labels<0)&embedded).sum()),
        'cluster_sizes':{str(int(k)):int(sum(labels==k)) for k in sorted(set(labels)-{-1})},
        'n_no_ring_scaffold':int(assigned.no_ring_scaffold.sum()),'primary_model':'scaffold_physchem_d4',
        'scaffold_n_candidates':len(catalog),'metrics':ref['metrics'],'valid_cv':ref['valid_cv'],
        'cluster_parameters':STUDY_CONFIG['clustering'],'tree_parameters':STUDY_CONFIG['tree'],
        'interpretation':STUDY_CONFIG['scope'],'seed_sensitivity':[],
        'replication_seeds_requested':list(seeds),'max_unique_parents_requested':max_parents,
        'duplicate_fp_label_conflict_groups':int(assigned.groupby('fp_group').cluster.nunique().gt(1).sum()),
        'status':'primary_complete'}
    molecular_scaffolds=pd.read_csv(out/'molecular_scaffolds.csv')
    core_summary['n_generic_framework_unavailable']=int(molecular_scaffolds.get('generic_status',pd.Series(dtype=str)).fillna('').str.startswith('unavailable').sum())
    unavailable_queries=out/'unavailable_scaffold_queries.csv'
    core_summary['n_scaffold_queries_unavailable']=len(pd.read_csv(unavailable_queries)) if unavailable_queries.exists() else 0
    write_json(out/'analysis_summary.json',core_summary)
    log('primary_complete',dataset=slug,clusters=core_summary['n_clusters'],metrics=ref['metrics'])
    sensitivity=stability_analysis(fp,X,xs,catalog,names,groups,z,labels,ref,out,seeds,force) if seeds else []
    core_summary.update(seed_sensitivity=sensitivity,status='complete',seconds=round(time.monotonic()-start,2))
    write_json(out/'analysis_summary.json',core_summary)
    log('dataset_complete',dataset=slug,seconds=core_summary['seconds'])
    return core_summary
