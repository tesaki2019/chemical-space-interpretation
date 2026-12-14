"""Publication artwork at final size (174 mm wide, 600 dpi)."""
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

WIDTH = 174 / 25.4
DPI = 600
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
         'font.size': 10, 'axes.labelsize': 11, 'xtick.labelsize': 10,
         'ytick.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
         'figure.facecolor': 'white', 'savefig.facecolor': 'white'}

def save(fig, path):
    fig.savefig(path, dpi=DPI, format='tiff', pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

def rect(height, x, top, w, h):
    return [x/WIDTH, 1-(top+h)/height, w/WIDTH, h/height]

def pattern(ax, r, pl):
    ax.set(xlim=(0,1), ylim=(0,1)); ax.axis('off')
    kind = str(r.kind)
    if kind == 'absence':
        ax.text(.5,.62,'No ring scaffold',ha='center',va='center',fontsize=10)
    elif kind == 'mcs' and r.n_atoms == 1 and r.query_smarts:
        ax.text(.5,.68,r.query_smarts,ha='center',va='center',fontsize=11)
    elif r.query_smarts or (kind=='generic' and r.smiles):
        example = r.method != 'scaffold_frequency' and bool(r.get('display_smiles',''))
        pl.depict_into_axes(ax, r.display_smiles if example else r.smiles,
            [.03,.97,.43,.99], width=1000, font_points=10,
            query_smarts=None if example or kind=='generic' else r.query_smarts,
            generic=kind=='generic',example=example)
    else:
        ax.text(.5,.65,'No query',ha='center',va='center',fontsize=10)
    status = {'timeout':' (timeout)', 'invalid_query':' (invalid)', 'unresolved_empty':' (unresolved)', 'below_witness':' (below bound)', 'below_cross_fit_witness':' (below bound)', 'below_nonring_bond':' (below bound)'}.get(str(r.status),'')
    generic = ' · any atom/bond' if kind=='generic' else ''
    ax.text(.5,.25,f'In {pl.score_text(r.in_rate,".1%")} | Out {pl.score_text(r.out_rate,".1%")}',
            ha='center',va='center',fontsize=11)
    ax.text(.5,.075,f'F1 {pl.score_text(r.target_f1,".2f")}{generic}{status}',
            ha='center',va='center',fontsize=10)

def paper_figures(d, groups, output):
    from . import plot_study as pl
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    groups=groups.copy()
    for c in ('smiles','display_smiles','query_smarts'):
        groups[c]=groups[c].fillna('')
    cl=sorted(groups.cluster.unique())
    with plt.rc_context(STYLE):
        # Fig. 1: map plus single-scaffold panel, all BBBP groups.
        h=4.20+1.63*math.ceil(len(cl)/3)
        if h>234/25.4: raise ValueError('Too many BBBP groups for one publication figure.')
        fig=plt.figure(figsize=(WIDTH,h))
        ax=fig.add_axes(rect(h,.70,.25,5.8,3.35))
        pl.draw_umap(ax,d,max_labels=len(cl),main=True,label_fontsize=11,show_counts=False)
        ax.set_xlabel('UMAP 1',fontsize=11);ax.set_ylabel('UMAP 2',fontsize=11)
        ax.tick_params(labelsize=10)
        fig.text(.025,.98,'a',fontsize=14,fontweight='bold',va='top')
        fig.text(.025,1-4.0/h,'b',fontsize=14,fontweight='bold',va='top')
        for i,c in enumerate(cl):
            j,k=divmod(i,3);x=.25+k*2.16;top=4.12+j*1.63
            r=groups[(groups.cluster==c)&(groups.method=='scaffold_frequency')].iloc[0]
            fig.text((x+1.03)/WIDTH,1-top/h,f'C{c}  (n = {int(r.in_n):,})',
                     ha='center',va='top',fontsize=11,fontweight='bold',color=pl.col(c))
            ax=fig.add_axes(rect(h,x,top+.25,2.06,1.30));pattern(ax,r,pl)
        save(fig,output/'Figure_1.tiff')
        structural_figure(groups,output)
        # Fig. 3: horizontal tree, compact wrapped nodes with 8.5 pt text.
        nodes=d['nodes']
        fig=plt.figure(figsize=(WIDTH,6.6))
        ax=fig.add_axes([.02,.30,.96,.67]);ax.axis('off')
        used=[]
        if nodes:
            byid,depth,leaves,y=pl.tree_positions(nodes)
            maxdepth=max(depth.values());nleaf=len(leaves)
            ax.set_xlim(-.52,maxdepth+.52);ax.set_ylim(-.48,max(nleaf-1,1)+.48)
            bw=.86;bh=.65
            for i,n in byid.items():
                if n['left']<0:continue
                for child,yes in [(int(n['left']),True),(int(n['right']),False)]:
                    x0=depth[i]+bw/2;x1=depth[child]-bw/2;mid=(x0+x1)/2
                    ax.plot([x0,mid,mid,x1],[y[i],y[i],y[child],y[child]],lw=.8,color='#808890',zorder=0)
                    lab=('0' if yes else '1') if n.get('feature') in d['catalog'] else ('Y' if yes else 'N')
                    ax.text(mid,y[child]+.18,lab,fontsize=8,ha='center',va='bottom')
            for i,n in byid.items():
                leaf=n['left']<0;f=n.get('feature');k=int(n['predicted_cluster'])
                border=pl.col(k) if leaf else '#71808d'
                count=f"n={n['n']:,}"
                if leaf:
                    frac=n.get('raw_prediction_fraction',n.get('counts',{}).get(str(k),0)/max(n['n'],1))
                    label=f'C{k}\n{count}\n{float(frac):.0%} C{k}'
                elif f in d['catalog']:
                    label=f'{f}\npresent?\n{count}';used.append(f)
                else:
                    name={'AromaticRings':'Arom. rings','FractionCSP3':'Fraction sp3','RingCount':'Ring count'}.get(f,f)
                    label=f'{name}\n≤ {float(n["threshold"]):.2f}\n{count}'
                ax.add_patch(FancyBboxPatch((depth[i]-bw/2,y[i]-bh/2),bw,bh,
                    boxstyle='round,pad=.015',facecolor='white',edgecolor=border,lw=1))
                ax.text(depth[i],y[i],label,ha='center',va='center',fontsize=8.5,linespacing=1.13)
        else: ax.text(.5,.5,'No tree available',ha='center')
        used=list(dict.fromkeys(used))
        if used:
            if len(used)>8: raise ValueError('Too many tree queries for one figure.')
            cols=min(4,len(used)); rows=math.ceil(len(used)/cols)
            for j,f in enumerate(used):
                k,l=divmod(j,cols)
                cat=d['catalog'][f];kind=cat['kind']
                ax=fig.add_axes([.025+l*.95/cols,.035+(rows-1-k)*.23/rows,.93/cols,.22/rows])
                ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
                ax.text(.5,.99,f'{f} · '+{'generic':'generic','exact':'typed','absence':'no ring'}.get(kind,kind),
                        fontsize=8,ha='center',va='top')
                if kind!='absence':
                    pl.depict_into_axes(ax,cat['smiles'],[.02,.98,.04,.81],width=1000,font_points=10,
                        query_smarts=cat.get('query_smarts') if kind=='exact' else None,generic=kind=='generic')
                else:ax.text(.5,.45,'No ring scaffold',ha='center',fontsize=8)
        save(fig,output/'Figure_3.tiff')

def overview_rule_scores(fig, top=4.74):
    """Add the heading and axes for panel C. Distances are in inches."""
    width, height = fig.get_size_inches()
    fig.text(.45 / width, 1 - (top + .10) / height, 'C  Structural rule comparison',
             va='top', fontsize=10, fontweight='bold')
    return fig.add_axes([1.85 / width, 1 - (top + 2.02) / height,
                         2.4 / width, 1.45 / height])


RULE_COLORS = {'scaffold_frequency': '#00835f', 'mcs_rules': '#607489',
               'shap_fragment_rules': '#a64883'}


def draw_rule_scores(ax, metrics, model_names):
    from .manuscript import rule_scores
    table = rule_scores(metrics)
    for i, row in enumerate(table.itertuples()):
        score = row.macro_f1
        if np.isfinite(score):
            ax.barh(i, score, color=RULE_COLORS[row.model], height=.58)
            ax.text(score + .02, i, f'{score:.3f}', va='center', fontsize=8)
        else:
            ax.text(.02, i, f'NA ({row.cv_status.replace("_", " ")})', va='center', fontsize=8)
    ax.set_yticks(range(len(table)), [model_names[k] for k in table.model], fontsize=8)
    ax.set_ylim(len(table) - .5, -.5)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, .5, 1])
    ax.tick_params(axis='x', labelsize=8)
    ax.set_xlabel('Held-out multiclass macro-F1', fontsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)


def cross_dataset_comparison(tables, outpath, model_names):
    """Compare structural rules before and after assigning one label per molecule."""
    from .manuscript import RULE_NAMES
    names = list(tables)
    dataset_names = {'esol': 'ESOL', 'freesolv': 'FreeSolv', 'lipophilicity': 'Lipophilicity',
                     'clintox': 'ClinTox', 'tox21': 'Tox21', 'toxcast': 'ToxCast'}
    y = np.arange(len(names))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 8.7), sharey=True)
        for ax, metric, title in zip(axes, ['macro_binary_f1', 'macro_f1'],
                                     ['Mean group-wise binary F1', 'Multiclass macro-F1']):
            for i, rule in enumerate(RULE_NAMES):
                scores = np.array([table.set_index('model').at[rule, metric] for table in tables.values()], float)
                pos = y + (i - 1) * .24
                available = np.isfinite(scores)
                ax.barh(pos[available], scores[available], height=.19, color=RULE_COLORS[rule],
                        label=model_names[rule])
                ax.scatter(np.full((~available).sum(), .018), pos[~available], marker='x',
                           color=RULE_COLORS[rule], s=17)
            ax.set_xlim(0, 1.02)
            ax.set_xticks([0, .5, 1])
            ax.set_yticks(y, [dataset_names.get(n, n.upper()) for n in names])
            ax.set_ylim(len(names) - .5, -.5)
            ax.set_title(title, fontsize=10, pad=9)
            ax.grid(axis='x', alpha=.24)
            ax.set_axisbelow(True)
        fig.subplots_adjust(left=.192, right=.975, bottom=.075, top=.88, wspace=.17)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=9,
                   handlelength=1.2, columnspacing=1.1, bbox_to_anchor=(.53, .975))
        fig.text(.19, .02, '×  Confirmed score unavailable. See Table S4 for MCS audit status.', fontsize=9)
        save(fig, outpath)


def structural_figure(groups, output):
    from . import plot_study as pl
    groups = groups.fillna({'query_smarts':'','display_smiles':'','smiles':''})
    cl = sorted(groups.cluster.unique())
    with plt.rc_context(STYLE):
        # Fig. 2: one row per group; no repeated method headings.
        h=.48+1.22*len(cl)
        if h>234/25.4: raise ValueError('Too many BBBP groups for one comparison figure.')
        fig=plt.figure(figsize=(WIDTH,h))
        methods=[('mcs_rules','MCS'),('scaffold_frequency','Single-scaffold'),('shap_fragment_rules','SHAP fragment')]
        for j,(_,label) in enumerate(methods):
            fig.text((.80+j*1.99+.98)/WIDTH,.98,label,ha='center',va='top',fontsize=11,fontweight='bold')
        for i,c in enumerate(cl):
            top=.40+i*1.22
            g=groups[groups.cluster==c]
            fig.text(.02,1-(top+.40)/h,f'C{c}\nn={int(g.in_n.iloc[0]):,}',
                     fontsize=10,va='center',color=pl.col(c),fontweight='bold')
            for j,(method,_) in enumerate(methods):
                ax=fig.add_axes(rect(h,.80+j*1.99,top,1.94,1.17))
                pattern(ax,g[g.method==method].iloc[0],pl)
        save(fig,output/'Figure_2.tiff')
