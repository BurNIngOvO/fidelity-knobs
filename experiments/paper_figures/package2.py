"""Actual ZIP5 K1 combined-figure plotting statements; explicit saved scalar inputs.
The historical producer generated the current PDF bytes; this portable export
preserves its plotting AST but records a new rendering environment/identity.
"""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__)
HERE=Path(__file__).resolve().parent
p.add_argument('--diagnostics',type=Path,default=HERE/'reference/k1_diagnostics_summary.csv')
p.add_argument('--controls',type=Path,default=HERE/'reference/k1_control_plot_data.csv')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():p.error('Use a new output directory')
def read(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))
    for row in rows:
        for key,value in list(row.items()):
            try:row[key]=float(value)
            except (ValueError,TypeError):pass
    return rows
diagnostics=read(a.diagnostics);controls=read(a.controls)
DATASETS={'car_hacking':'Car-Hacking','mirgu':'CAN-MIRGU','road':'ROAD'}
FIG=a.output.resolve();FIG.mkdir(parents=True)
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':10,'axes.titlesize':10,'axes.labelsize':10,
                     'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.65,'lines.linewidth':1.25,'savefig.facecolor':'white'})
colours=['#0072B2','#D55E00','#009E73']
markers=['o','s','^']
fig,axes=plt.subplots(1,2,figsize=(7.16,2.85))
for j,(ds,title) in enumerate(DATASETS.items()):
    rows=[r for r in diagnostics if r['dataset']==ds]
    x=np.array([r['level'] for r in rows])
    for ax,field,factor in [(axes[0],'duration_ratio',1),(axes[1],'zero_gap_fraction',100)]:
        y=np.array([r[field+'_median']*factor for r in rows])
        lo=np.array([r[field+'_min']*factor for r in rows]); hi=np.array([r[field+'_max']*factor for r in rows])
        ax.errorbar(x,y,yerr=[y-lo,hi-y],color=colours[j],marker=markers[j],markersize=4,
                    capsize=3,label=title,zorder=3)
axes[0].set_yscale('log'); axes[0].set_ylim(.85,85)
axes[0].set_yticks([1,2,5,10,20,50]); axes[0].set_yticklabels(['1','2','5','10','20','50'])
axes[0].set_ylabel('Duration / original duration'); axes[0].set_title('(a) Training duration')
axes[1].set_ylim(-1.5,53); axes[1].set_ylabel('Zero adjacent-message intervals (%)')
axes[1].set_title('(b) Global zero intervals')
for ax in axes:
    ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(['0','.25','.5','.75','1'])
    ax.set_xlabel(r'K1 level $\ell$'); ax.grid(axis='y',color='#dddddd',linewidth=.5)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.52,1.015))
fig.subplots_adjust(left=.085,right=.985,bottom=.17,top=.77,wspace=.36)
fig.savefig(FIG/'pkg2_k1_footprint.pdf'); fig.savefig(FIG/'pkg2_k1_footprint.png',dpi=180); plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(7.16,4.65))
probe_sets={'car_hacking':['timing_gmm','hybrid_timing','hybrid'],
            'mirgu':['timing_ks','hybrid_timing','hybrid'],'road':['hybrid']}
probe_names=['Timing probe','HybridTimingIDS','HybridIDS']
limits={'car_hacking':(-.83,.10),'mirgu':(-.37,.08),'road':(-.03,.12)}
legend_handles={}
for col,(ds,title) in enumerate(DATASETS.items()):
    for row,level in enumerate([.25,1.]):
        ax=axes[row,col]
        for probe in probe_sets[ds]:
            ix=2 if probe=='hybrid' else (1 if probe=='hybrid_timing' else 0)
            records=[]
            for condition in ['K1','Duration only','Restored']:
                found=[r for r in controls if r['dataset']==ds and r['probe']==probe and r['level']==level and r['condition']==condition]
                assert len(found)==1; records.append(found[0])
            y=np.array([r['mean_delta'] for r in records])
            line=ax.plot(range(3),y,color=colours[ix],marker=markers[ix],markersize=4,label=probe_names[ix])[0]
            legend_handles[ix]=line
            for x,r in enumerate(records):
                if r['test_status']=='tested':
                    ax.errorbar(x,r['mean_delta'],yerr=[[r['mean_delta']-r['ci95_lo']],[r['ci95_hi']-r['mean_delta']]],
                                color=colours[ix],capsize=3,linewidth=.8)
        ax.axhline(0,color='#555555',linestyle='--',linewidth=.7)
        ax.set_ylim(*limits[ds]); ax.set_xlim(-.42,2.42)
        ax.set_xticks(range(3)); ax.set_xticklabels(['K1','Duration\nonly','Restored'])
        ax.set_title(title+rf', $\ell={level:g}$')
        ax.grid(axis='y',color='#dddddd',linewidth=.5)
        if col==0: ax.set_ylabel(r'$\Delta$AUC from original')
fig.legend([legend_handles[i] for i in range(3)],probe_names,loc='upper center',ncol=3,
           frameon=False,bbox_to_anchor=(.51,1.005),columnspacing=1.5,handlelength=1.6)
fig.subplots_adjust(left=.11,right=.972,top=.87,bottom=.11,wspace=.43,hspace=.62)
for r in controls:
    if r['test_status']=='tested':
        assert limits[r['dataset']][0] <= r['ci95_lo'] <= r['ci95_hi'] <= limits[r['dataset']][1], r
fig.savefig(FIG/'pkg2_k1_duration_controls.pdf'); fig.savefig(FIG/'pkg2_k1_duration_controls.png',dpi=180); plt.close(fig)

(FIG/'plot_inputs.json').write_text(json.dumps({'diagnostics':str(a.diagnostics.resolve()),'diagnostics_sha256':hashlib.sha256(a.diagnostics.read_bytes()).hexdigest(),'controls':str(a.controls.resolve()),'controls_sha256':hashlib.sha256(a.controls.read_bytes()).hexdigest(),'diagnostic_groups':len(diagnostics),'control_cells':len(controls),'source_population':'archived scalar summaries; no new fits or inference'},indent=2),encoding='utf8')
