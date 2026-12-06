"""Publication figures for scaffold/property explanations of fixed UMAP clusters.

All drawings and annotations are derived from saved, executed analysis outputs.
No outcome/assay label is used here.  The script does not refit a model.
"""
from __future__ import annotations
from pathlib import Path
from io import BytesIO
import json, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parents[1]
INK = '#17212b'
GRAY = '#b9bec5'
BASE_COLORS = ['#637c92', '#d89000', '#0072b2', '#009e73', '#d55e00',
               '#b75994', '#8c8b23', '#7759a6', '#45a7d0', '#9b5840',
               '#447c6c', '#cc6b48', '#5968b7', '#bd7eac', '#739c36', '#956137',
               '#264653', '#e76f51', '#7699a0', '#936aaf', '#c3a73a', '#60743a', '#336d89', '#a94c5d']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
    'axes.labelcolor':INK,'axes.spines.top':False,'axes.spines.right':False,
    'savefig.facecolor':'white','figure.facecolor':'white','pdf.fonttype':42,
    'ps.fonttype':42})
RDLogger.DisableLog('rdApp.*')


def col(k):
    return GRAY if int(k)<0 else BASE_COLORS[int(k)%len(BASE_COLORS)]


def read_json(path, fallback=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else fallback


def read_csv(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def molecular_image(smiles, width=720, height=360,font_size=None,bond_width=None,query_smarts=None,generic=False,example=False):
    # Drawing typed SMARTS directly avoids implying an implicit hydrogen-count
    # constraint that was present only in the source scaffold SMILES.
    mol=Chem.MolFromSmarts(str(query_smarts)) if query_smarts else Chem.MolFromSmiles(str(smiles),sanitize=not example)
    if example and mol is not None:
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
    if mol is None: raise ValueError('Invalid depiction structure: '+str(query_smarts or smiles))
    rdDepictor.Compute2DCoords(mol)
    drawer=rdMolDraw2D.MolDraw2DCairo(width,height)
    opt=drawer.drawOptions(); opt.padding=.10;opt.bondLineWidth=2.4
    # Keep heteroatom labels readable on white at publication size.
    opt.updateAtomPalette({16:(.60,.42,.0),15:(.70,.30,.0)})
    if generic:
        # These are wildcard topologies, including macrocyclic paths whose
        # near-linear vertices RDKit otherwise labels with many C characters.
        opt.noAtomLabels=True;opt.includeRadicals=False
    opt.minFontSize=14;opt.maxFontSize=24
    if font_size is not None:opt.fixedFontSize=int(round(font_size))
    if bond_width is not None:opt.bondLineWidth=float(bond_width)
    drawer.DrawMolecule(mol);drawer.FinishDrawing()
    return np.asarray(Image.open(BytesIO(drawer.GetDrawingText())).convert('RGB'))


def depict_into_axes(ax,smiles,extent,width=900,font_points=8,query_smarts=None,generic=False,example=False):
    """Match the raster's aspect ratio to its physical frame; do not distort rings."""
    pos=ax.get_position();fw,fh=ax.figure.get_size_inches()
    physical_width=pos.width*fw*(extent[1]-extent[0])
    aspect=physical_width/(pos.height*fh*(extent[3]-extent[2]))
    height=max(160,int(round(width/aspect)))
    pixels_per_point=width/physical_width/72
    ax.imshow(molecular_image(smiles,width,height,font_size=font_points*pixels_per_point,
        bond_width=.55*pixels_per_point,query_smarts=query_smarts,generic=generic,example=example),extent=extent,aspect='auto')


def load_dataset(root,slug,out=None):
    base=Path(out) if out is not None else Path(root)/'results'/slug
    summary=read_json(base/'analysis_summary.json',{})
    if not summary: summary=read_json(base/'summary.json',{})
    molecules=read_csv(base/'molecule_assignments.csv')
    catalog_raw=read_json(base/'scaffold_catalog.json',[])
    catalog={r['id']:r for r in catalog_raw} if isinstance(catalog_raw,list) else catalog_raw
    metrics=read_csv(base/'model_metrics.csv')
    if metrics.empty:metrics=read_csv(base/'metrics.csv')
    primary=summary.get('primary_model','scaffold_physchem_d4')
    nodes_raw=read_json(base/'tree_nodes.json',{})
    nodes=nodes_raw.get(primary,[]) if isinstance(nodes_raw,dict) else nodes_raw
    best=read_csv(base/'cluster_scaffold_summary.csv')
    return dict(root=Path(root),base=base,slug=slug,name=summary.get('name',summary.get('dataset',slug)),
                summary=summary,molecules=molecules,catalog=catalog,metrics=metrics,
                primary=primary,nodes=nodes,best=best)


def score_text(v,fmt='.3f'):
    try:return format(float(v),fmt) if np.isfinite(float(v)) else 'NA'
    except (TypeError,ValueError):return 'NA'


def panel_label(ax,label,title):
    ax.text(0,1.025,label+'  '+title,transform=ax.transAxes,ha='left',va='bottom',
            fontsize=10.5,fontweight='bold')


def place_umap_labels(ax,xy,labs,featured,fontsize=8,marker_radius_points=1.6):
    """Put group labels in empty space and connect them to actual group points.

    Placement uses rendered label boxes in display coordinates, including a
    margin around every finite point and previously placed label.  A label is
    also kept outside its own group's bounding rectangle, so a large group's
    internal gaps are not used as label locations.  No molecular coordinate is
    modified; if needed, both view limits are expanded by the same factor.
    """
    finite=np.isfinite(xy).all(axis=1)
    groups={int(k):xy[(labs==k)&finite] for k in featured if np.any((labs==k)&finite)}
    if not groups:return []
    texts={k:ax.text(.5,.5,f'C{k}',transform=ax.transAxes,ha='center',va='center',
                    fontsize=fontsize,fontweight='bold',zorder=5,
                    bbox=dict(boxstyle='round,pad=.16',facecolor='white',
                              edgecolor=col(k),alpha=1.0,lw=.8)) for k in groups}
    for k,text in texts.items():text.set_gid(f'umap-label-{k}')
    fig=ax.figure
    # Equal-aspect axes with adjustable='datalim' finalize their limits on draw.
    fig.canvas.draw()
    selected=None
    for attempt in range(5):
        renderer=fig.canvas.get_renderer();points=ax.transData.transform(xy[finite])
        px_per_point=fig.dpi/72.0
        point_gap=(marker_radius_points+2.4)*px_per_point
        label_gap=2.0*px_per_point
        frame=ax.get_window_extent(renderer).padded(-3.0*px_per_point)
        sizes={}
        for k,text in texts.items():
            box=text.get_bbox_patch().get_window_extent(renderer)
            anchor=ax.transAxes.transform(text.get_position())
            sizes[k]=(np.array([box.width,box.height])/2,
                      np.array([(box.x0+box.x1)/2,(box.y0+box.y1)/2])-anchor)
        placed=[];selected=[]
        for k,group in groups.items():
            gp=ax.transData.transform(group);center=np.median(gp,axis=0)
            low=gp.min(axis=0);high=gp.max(axis=0);half,offset=sizes[k]
            # Close candidates on each cloud boundary, plus a full-frame grid
            # for crowded or irregularly shaped maps.  Sorting is deterministic.
            xx=np.linspace(frame.x0+half[0],frame.x1-half[0],41)
            yy=np.linspace(frame.y0+half[1],frame.y1-half[1],41)
            gx,gy=np.meshgrid(xx,yy)
            candidates=np.column_stack([gx.ravel(),gy.ravel()])
            near=np.array([[high[0]+half[0]+point_gap,center[1]],
                           [low[0]-half[0]-point_gap,center[1]],
                           [center[0],high[1]+half[1]+point_gap],
                           [center[0],low[1]-half[1]-point_gap]])
            candidates=np.vstack([near,candidates])
            lower=candidates-half;upper=candidates+half
            inside=((lower[:,0]>=frame.x0)&(upper[:,0]<=frame.x1)&
                    (lower[:,1]>=frame.y0)&(upper[:,1]<=frame.y1))
            outside=((upper[:,0]+point_gap<=low[0])|
                     (lower[:,0]-point_gap>=high[0])|
                     (upper[:,1]+point_gap<=low[1])|
                     (lower[:,1]-point_gap>=high[1]))
            candidates=candidates[inside&outside]
            order=np.argsort(np.sum((candidates-center)**2,axis=1),kind='stable')
            chosen=None
            for index in order:
                candidate=candidates[index];lo=candidate-half;hi=candidate+half
                if any(np.all(hi+label_gap>other_lo) and np.all(lo-label_gap<other_hi)
                       for other_lo,other_hi in placed):continue
                if np.any(np.all(points>=lo-point_gap,axis=1)&
                          np.all(points<=hi+point_gap,axis=1)):continue
                chosen=candidate;break
            if chosen is None:
                selected=None;break
            anchor_index=int(np.argmin(np.sum((gp-chosen)**2,axis=1)))
            position=ax.transAxes.inverted().transform(chosen-offset)
            placed.append((chosen-half,chosen+half))
            selected.append((k,position,group[anchor_index]))
        if selected is not None:break
        if attempt<4:
            # More whitespace is occasionally needed when points occupy nearly
            # the whole frame. Preserve the equal physical scale of both axes.
            for limits,setter in ((ax.get_xlim(),ax.set_xlim),(ax.get_ylim(),ax.set_ylim)):
                middle=(limits[0]+limits[1])/2;radius=(limits[1]-limits[0])*.59
                setter(middle-radius,middle+radius)
            fig.canvas.draw()
    if selected is None:
        for text in texts.values():text.remove()
        raise RuntimeError('Not enough empty space for non-overlapping UMAP labels; enlarge the map panel.')
    records=[]
    for k,position,anchor in selected:
        text=texts[k];text.set_position(position)
        connector=ax.annotate('',xy=anchor,xycoords='data',xytext=position,
            textcoords='axes fraction',annotation_clip=True,zorder=3,
            arrowprops=dict(arrowstyle='-',color=col(k),lw=.65,shrinkA=0,
                            shrinkB=marker_radius_points+.6,connectionstyle='arc3,rad=0'))
        connector.set_gid(f'umap-leader-{k}')
        records.append({'cluster':k,'text':text,'connector':connector,
                        'anchor_xy':anchor.copy(),'label_axes':position.copy()})
    # These attributes allow figure-only verification without loading a model.
    ax._umap_label_layout={'labels':records,'point_coordinates':xy[finite].copy(),
                           'marker_radius_points':marker_radius_points}
    fig.canvas.draw()
    return records


def draw_umap(ax,d,max_labels=8,show_counts=True,main=False,label_fontsize=8):
    df=d['molecules'];labs=df.cluster.to_numpy(int)
    xy=df[['UMAP_0','UMAP_1']].to_numpy(float)
    embedded=np.isfinite(xy).all(axis=1)
    counts=df[df.cluster>=0].groupby('cluster').size().sort_values(ascending=False)
    featured=list(counts.index[:max_labels]);is_other=(labs>=0)&~np.isin(labs,featured)&embedded
    # Color all assigned groups; label only the largest groups when space is limited.
    for k in counts.index[len(featured):]:
        ix=(labs==k)&embedded
        ax.scatter(xy[ix,0],xy[ix,1],s=3.2,c=col(k),alpha=.67,linewidths=0,rasterized=True)
    dbnoise=(labs<0)&embedded
    if dbnoise.any():ax.scatter(xy[dbnoise,0],xy[dbnoise,1],s=7,c='#b7bbc2',marker='x',linewidths=.4,rasterized=True)
    for k in featured:
        ix=(labs==k)&embedded
        ax.scatter(xy[ix,0],xy[ix,1],s=3.2 if len(df)>4000 else 5.5,c=col(k),alpha=.67,linewidths=0,rasterized=True)
    ax.set_xlabel('UMAP 1',fontsize=9 if main else 8);ax.set_ylabel('UMAP 2',fontsize=9 if main else 8)
    ax.tick_params(labelsize=8 if main else 7,length=2.5);ax.set_aspect('equal',adjustable='datalim')
    ax.grid(color='#ebedf0',lw=.4);ax.set_axisbelow(True)
    ncl=len(counts);unassigned=int(sum(labs<0));unembedded=int(sum(~embedded))
    if show_counts:
        ax.text(0,-.19,f'{len(df):,} parents | {ncl} groups'+(f' (largest {max_labels} labeled)' if ncl>max_labels else '')+f'\nUnassigned {unassigned:,} ({unassigned/len(df):.1%}); unembedded {unembedded:,}',
                transform=ax.transAxes,fontsize=7.7,ha='left',va='top')
    place_umap_labels(ax,xy,labs,featured,fontsize=label_fontsize)
    return featured


def tree_positions(nodes):
    byid={int(n['node']):n for n in nodes};depth={};leaves=[]
    def visit(i,level):
        depth[i]=level;n=byid[i]
        if n['left']<0:leaves.append(i)
        else:visit(int(n['left']),level+1);visit(int(n['right']),level+1)
    visit(0,0)
    y={n:float(len(leaves)-1-j) for j,n in enumerate(leaves)}
    def midpoint(i):
        if i not in y:y[i]=(midpoint(int(byid[i]['left']))+midpoint(int(byid[i]['right'])))/2
        return y[i]
    midpoint(0)
    return byid,depth,leaves,y


def draw_tree(ax,d,label_size=7.1,main=False):
    nodes=d['nodes'];ax.axis('off')
    if d.get('summary',{}).get('n_clusters',2)==0:
        ax.text(.5,.55,'Not applicable\nNo density cluster under fixed settings',transform=ax.transAxes,
                ha='center',va='center',fontsize=10);return []
    if not nodes:
        ax.text(.5,.5,'No nontrivial surrogate tree\nwas fitted',transform=ax.transAxes,
                ha='center',va='center',fontsize=11);return []
    if d.get('summary',{}).get('n_clusters',2)<2:
        ax.text(.5,.55,'One DBSCAN cluster\nSurrogate discrimination is undefined',transform=ax.transAxes,
                ha='center',va='center',fontsize=10);return []
    byid,depth,leaves,y=tree_positions(nodes)
    maxdepth=max(depth.values());nleaf=len(leaves)
    ax.set_xlim(-.56,maxdepth+.57);ax.set_ylim(-.55,max(nleaf-1,1)+.55)
    # In full binary trees this spacing retains all branches. Dataset overviews
    # depict every scaffold split on the same page as its short query ID.
    boxw=.83 if main else .85
    points_per_unit=ax.figure.get_figheight()*72*ax.get_position().height/(max(nleaf-1,1)+1.1)
    boxh=min(.86,max(.42,(label_size*2.4+3)/points_per_unit))
    uses=[]
    for i,n in byid.items():
        if n['left']<0:continue
        for child,left in [(int(n['left']),True),(int(n['right']),False)]:
            x0,x1=depth[i]+boxw/2,depth[child]-boxw/2
            ax.plot([x0,(x0+x1)/2,(x0+x1)/2,x1],[y[i],y[i],y[child],y[child]],
                    color='#a2aab2',lw=.75,zorder=0)
            lab=('0' if left else '1') if n.get('feature') in d['catalog'] else ('Y' if left else 'N')
            ax.text(x1-.025,y[child]+.12,lab,ha='right',va='bottom',fontsize=8 if main else 6.4,color='#56616b')
    for i,n in byid.items():
        leaf=n['left']<0;feature=n.get('feature');winner=int(n.get('predicted_cluster',0))
        border=col(winner) if leaf else '#7b8793'
        face='#f3f5f7' if not leaf else tuple(.91+.09*c for c in matplotlib.colors.to_rgb(col(winner)))
        ax.add_patch(FancyBboxPatch((depth[i]-boxw/2,y[i]-boxh/2),boxw,boxh,
            boxstyle='round,pad=.01,rounding_size=.035',facecolor=face,edgecolor=border,lw=.8,zorder=1))
        if leaf:
            frac=n.get('raw_prediction_fraction',None)
            if frac is None:
                ct=n.get('counts',{});frac=ct.get(str(winner),ct.get(winner,0))/max(n.get('n',1),1)
            label=f'C{winner}  n={n.get("n",0):,}\n{float(frac):.0%} C{winner}'
        elif feature in d['catalog']:
            c=d['catalog'][feature]
            label=(f'No ring scaffold?\nn={n.get("n",0):,}' if c.get('kind')=='absence' else f'{feature} present?\nn={n.get("n",0):,}')
            uses.append(feature)
        else:
            fname={'AromaticRings':'AromRings' if main else 'Arom. rings','FractionCSP3':'Fraction sp3',
                   'Heteroatoms':'Heteroatoms','RingCount':'Ring count'}.get(feature,feature or 'Feature')
            value=f'{float(n.get("threshold",0)):.2f}'
            if main:value=value.rstrip('0').rstrip('.')
            label=f'{fname} ≤ {value}\nn={n.get("n",0):,}'
        ax.text(depth[i],y[i],label,ha='center',va='center',fontsize=label_size,
                linespacing=1.35,zorder=2)
    guide=('0 / 1: query absent / present; Y / N: threshold true / false.\nLeaf values: raw counts and within-leaf class proportions.' if main
        else '0 / 1 = query absent / present; Y / N = threshold true / false. Leaf values are raw counts and purity.')
    ax.text(0,-.045,guide,transform=ax.transAxes,fontsize=8 if main else 7,ha='left',va='top')
    return list(dict.fromkeys(uses))


def draw_extra_tree_patterns(fig,rect,d,features):
    """A compact, inline translation of otherwise unexplained tree IDs."""
    if not features:return
    left,bottom,width,height=rect
    for j,fid in enumerate(features):
        cat=d['catalog'][fid];kind=cat['kind'];n=len(features)
        ax=fig.add_axes([left+j*width/n,bottom,width/n-.008,height])
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
        short={'generic':'generic','exact':'typed','absence':'no-ring flag'}.get(kind,kind)
        ax.text(.02,.99,f'{fid} | {short}',fontsize=7.2,ha='left',va='top',fontweight='bold')
        if kind=='absence':
            ax.text(.5,.42,'No ring scaffold',ha='center',va='center',fontsize=7.2)
        else:
            depict_into_axes(ax,cat['smiles'],[.01,.99,.02,.78],width=900,
                             query_smarts=cat.get('query_smarts') if kind=='exact' else None,
                             generic=kind=='generic')


def draw_structural_patterns(fig, groups, top_start):
    """Draw every group using identical panels in the overview and paper."""
    methods = [('mcs_rules', 'MCS'), ('scaffold_frequency', 'Single-scaffold'),
               ('shap_fragment_rules', 'SHAP fragment')]
    clusters = sorted(groups.cluster.unique()) if len(groups) else []
    width, height = fig.get_size_inches()
    def rect(x, top, w, h):
        return [x/width, 1-(top+h)/height, w/width, h/height]
    if not clusters:
        ax = fig.add_axes(rect(.45,top_start,13,1));ax.axis('off');ax.text(.5,.5,'No assigned groups',ha='center')
    for i,c in enumerate(clusters):
        row, block = divmod(i,2)
        left, top = .45 + block*6.75, top_start + row*1.65
        g = groups[groups.cluster==c]
        n = int(g.in_n.iloc[0])
        fig.text(left/width,1-top/height,f'C{c}  |  n={n:,}',color=col(c),fontweight='bold',fontsize=10,va='top')
        for j,(method,title) in enumerate(methods):
            ax = fig.add_axes(rect(left+j*2.15,top+.25,2.08,1.32));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
            r = g[g.method==method].iloc[0]
            status = str(r.status)
            sub = {'timeout': ' (timeout)', 'invalid_query': ' (invalid query)'}.get(status, '')
            ax.text(.5,.98,title+sub,ha='center',va='top',fontsize=8.5,fontweight='medium')
            if r.kind=='absence':
                ax.text(.5,.57,'No ring scaffold',ha='center',va='center',fontsize=8)
            elif r.query_smarts or (r.kind=='generic' and r.smiles):
                try:
                    example = method != 'scaffold_frequency' and bool(r.get('display_smiles', ''))
                    depict_into_axes(ax,r.display_smiles if example else r.smiles,[.03,.97,.20,.84],width=700,font_points=8,
                                     query_smarts=None if example or r.kind=='generic' else r.query_smarts,
                                     generic=r.kind=='generic', example=example)
                except (ValueError, RuntimeError):
                    ax.text(.5,.55,'See query in CSV',ha='center',va='center',fontsize=8)
            else:
                ax.text(.5,.55,'No query',ha='center',va='center',fontsize=8)
            ax.text(.5,.12,f'In {score_text(r.in_rate,".1%")} | out {score_text(r.out_rate,".1%")} | F1 {score_text(r.target_f1,".2f")}',
                    ha='center',va='center',fontsize=7.6)
            if r.kind=='generic':ax.text(.5,.03,'Generic topology',ha='center',va='center',fontsize=7)


def comparison_overview(d, groups, metrics, outpath, model_names):
    """Single publication image: map, combined tree, all group patterns and CV scores."""
    clusters = sorted(groups.cluster.unique()) if len(groups) else []
    nrows = max(1, math.ceil(len(clusters)/2))
    width, height = 14., 7.15 + 1.65*nrows
    fig = plt.figure(figsize=(width, height))
    def rect(x, top, w, h):
        return [x/width, 1-(top+h)/height, w/width, h/height]
    def label(x, top, text, size=11):
        fig.text(x/width, 1-top/height, text, va='top', fontweight='bold', fontsize=size)
    label(.45, .23, d['name'], 17)
    ax = fig.add_axes(rect(.65, .95, 3.5, 2.65))
    panel_label(ax, 'A', 'UMAP + DBSCAN')
    draw_umap(ax, d, max_labels=8)
    ax = fig.add_axes(rect(4.95, .95, 8.45, 4.1))
    panel_label(ax, 'B', 'Combined decision tree')
    used = draw_tree(ax, d, label_size=7.7)
    if used:
        label(4.95, 5.55, 'Tree scaffold queries', 9)
        draw_extra_tree_patterns(fig, rect(4.95, 5.73, 8.45, .82), d, used)
    ax = fig.add_axes(rect(1.95, 4.68, 2.45, 1.65))
    order = ['mcs_rules','scaffold_frequency','shap_fragment_rules','physchem_d4',
             'scaffold_only_d4','scaffold_physchem_d4','shap_rf','majority_baseline']
    tab = metrics.set_index('model').reindex(order)
    values = tab.macro_f1.to_numpy(float)
    colors = ['#8b9aab','#009e73','#cc79a7','#b2bac2','#d89000','#0072b2','#8868aa','#c7c7c7']
    y = np.arange(len(order))
    ax.barh(y, np.nan_to_num(values), color=colors, height=.68)
    ax.set_yticks(y, [model_names[m] for m in order], fontsize=7)
    ax.invert_yaxis(); ax.set_xlim(0,1.13); ax.set_xticks([0,.5,1]); ax.tick_params(axis='x',labelsize=7)
    ax.set_xlabel('Macro-F1 (grouped CV)',fontsize=8)
    ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    for i,v in enumerate(values):
        note = 'NA (incomplete)' if tab.iloc[i].get('cv_status') == 'incomplete' else score_text(v)
        ax.text((v if np.isfinite(v) else 0)+.018,i,note,va='center',fontsize=7)
    label(.45, 4.34, 'C  Classification fidelity', 10)
    label(.45, 6.80, 'D  Structural explanations (full-fit; MCS/SHAP show example matches; in/out prevalence)', 11)
    draw_structural_patterns(fig, groups, 7.15)
    path = Path(outpath).with_suffix('.tiff')
    fig.savefig(path,dpi=350,format='tiff',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def cross_dataset_comparison(tables, outpath, model_names):
    """Horizontal small multiples, with one common scale for all datasets."""
    order = ['mcs_rules', 'scaffold_frequency', 'shap_fragment_rules', 'physchem_d4',
             'scaffold_only_d4', 'scaffold_physchem_d4', 'shap_rf', 'majority_baseline']
    colors = ['#8b9aab','#009e73','#cc79a7','#b2bac2','#d89000','#0072b2','#8868aa','#c7c7c7']
    fig, axes = plt.subplots(math.ceil(len(tables)/3), 3, figsize=(13.5, 2.55*math.ceil(len(tables)/3)),
                             squeeze=False, sharex=True)
    for ax, (name, tab) in zip(axes.flat, tables.items()):
        ordered = tab.set_index('model').reindex(order)
        values = ordered.macro_f1.to_numpy(float)
        y = np.arange(len(order)); ax.barh(y,np.nan_to_num(values),height=.65,color=colors)
        ax.set_title(name.upper(),fontsize=10,fontweight='bold',loc='left')
        ax.set_yticks(y,[model_names[m] for m in order],fontsize=7)
        ax.invert_yaxis(); ax.set_xlim(0,1.15); ax.set_xticks([0,.5,1]); ax.tick_params(axis='x',labelbottom=True,labelsize=8)
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        for j,v in enumerate(values):
            note = 'NA (incomplete)' if ordered.iloc[j].get('cv_status') == 'incomplete' else score_text(v)
            ax.text((v if np.isfinite(v) else 0)+.02,j,note,va='center',fontsize=7)
    for ax in list(axes.flat)[len(tables):]:ax.axis('off')
    fig.supxlabel('Macro-F1 (five-fold grouped cross-validation; fixed map labels)',fontsize=10,y=.012)
    fig.tight_layout(rect=(0,.03,1,1),h_pad=1.5,w_pad=1.5)
    fig.savefig(outpath,dpi=350,format='tiff',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def paper_figures(d, groups, output):
    """Standalone BBBP panels, from the very same map, queries and tree."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def save(fig, number):
        fig.savefig(output / f'Figure_{number}.tiff', dpi=350, format='tiff',
                    pil_kwargs={'compression': 'tiff_lzw'})
        plt.close(fig)
    fig = plt.figure(figsize=(6.4, 5.5))
    ax = fig.add_axes([.13, .22, .81, .72])
    draw_umap(ax, d, max_labels=max(8, len(groups.cluster.unique())),
              main=True, label_fontsize=9)
    save(fig, 1)
    fig = plt.figure(figsize=(14, .65 + 1.65 * max(1, math.ceil(groups.cluster.nunique()/2))))
    fig.text(.032, .98, 'Full-fit structural patterns: within/outside prevalence and F1',
             va='top', fontsize=12, fontweight='bold')
    draw_structural_patterns(fig, groups, .65)
    save(fig, 2)
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_axes([.035, .25, .93, .70])
    used = draw_tree(ax, d, label_size=9, main=True)
    if used:
        fig.text(.035, .16, 'Tree scaffold queries', fontsize=10, fontweight='bold')
        draw_extra_tree_patterns(fig, [.035, .025, .93, .13], d, used)
    save(fig, 3)
