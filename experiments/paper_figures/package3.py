"""Actual ZIP5 DR combined-figure plotting statements, relocated saved JSON input."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,default=Path(__file__).with_name('reference')/'dr_comparison.json')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():p.error('Use a new output directory')
data=json.loads(a.input.read_text(encoding='utf8'));F=a.output.resolve();F.mkdir(parents=True)
order=[('car_hacking',1),('car_hacking',2),('car_hacking',4),('mirgu',1),('mirgu',3),('mirgu',4)]
rows=[]
plt.rcParams.update({'font.size':10.2,'axes.labelsize':10.2,'axes.titlesize':11,'xtick.labelsize':10.2,'ytick.labelsize':10.2,'legend.fontsize':10.2,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'})
fig,axes=plt.subplots(1,2,figsize=(7.16,3.25),sharey=True)
for ax,variant,title in zip(axes,['original','normalized'],['(a) Original DR','(b) Group-normalised DR']):
    for key,label,color,marker,shift in [('max','Maximum over grid','#176c8f','o',-.12),('endpoint','Endpoint only','#b76823','s',.12)]:
        means=[];lo=[];hi=[]
        for dataset,knob in order:
            values=[x for x in data['comparison'] if x['dataset']==dataset and x['knob']==knob and x['variant']==variant]
            assert len(values)==1
            r=values[0];m=r[key+'_mean'];low=r[key+'_ci_low'];high=r[key+'_ci_high']
            assert low<=m<=high and r[key+'_n_seeds']==10 and r[key+'_excluded']==0
            means.append(m);lo.append(m-low);hi.append(high-m)
            rows.append({'dataset':dataset,'knob':knob,'variant':variant,'definition':key,'mean':m,'ci_low':low,'ci_high':high,'n_seeds':10})
        ax.errorbar(means,np.arange(len(order))+shift,xerr=[lo,hi],fmt=marker,color=color,label=label,markersize=4,capsize=2.7,elinewidth=1.1,linewidth=0)
    ax.set_title(title,pad=10,loc='left');ax.set_xlim(-.01,1.03);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xticklabels(['0','.25','.50','.75','1'])
    ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False);ax.set_xlabel('Mean ratio (95% interval)')
    ax.set_yticks(range(6));ax.tick_params(axis='y',length=0)
axes[0].set_yticklabels([('Car-Hacking' if ds=='car_hacking' else 'CAN-MIRGU')+' / K'+str(k) for ds,k in order]);axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.62,1),ncol=2,frameon=False)
fig.subplots_adjust(left=.235,right=.98,bottom=.18,top=.79,wspace=.24)
target=F/'pkg3_dr_definition.pdf';fig.savefig(target);fig.savefig(F/'pkg3_dr_definition.png',dpi=180);plt.close(fig)
with (F/'plot_data.csv').open('w',encoding='utf-8',newline='') as out:
    writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(F/'plot_inputs.json').write_text(json.dumps({'input':str(a.input.resolve()),'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'points':len(rows),'source_population':'archived seed-ratio summaries; no new fits or inference'},indent=2),encoding='utf8')
