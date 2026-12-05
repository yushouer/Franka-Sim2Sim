"""Generate publication figures from saved evaluation results (no simulator)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ['nominal','mass_low','mass_high','pd_low','pd_high','combined_hard','combined_reverse']
LABELS = ['Nominal','Mass −30%','Mass +30%','PD −30%','PD +30%','Heavy / weak PD','Light / strong PD']
MODELS = ['reach_opt_v2','reach_dr_v1']
N = 256
# Exact counts reconstructed from the reported 256-case results; preview only.
REPORTED = [[226,201,211,191,214,79,134], [210,204,213,214,206,204,194]]

def load(path):
    m = json.loads((ROOT / 'results' / path / 'metrics.json').read_text())
    assert m['num_cases'] == N, path
    return m

def rate(path):
    return load(path)['success_rate_percent']

def save(fig, name, dest):
    fig.savefig(dest / (name + '.png'), dpi=220, bbox_inches='tight', facecolor='white')
    fig.savefig(dest / (name + '.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)

def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.20)
    ax.set_ylim(0, 108)
    ax.set_ylabel('Success rate (%)')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reported', action='store_true', help='Preview only: use counts from chat logs, not server files')
    args = p.parse_args()
    dest = ROOT / 'docs/figures'
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.titlesize':14,'axes.labelsize':11,'svg.fonttype':'none','figure.facecolor':'white'})
    if args.reported:
        ablation = np.array([[127,87,229],[140,98,232]]) * 100 / N
        sim = np.array([232,236,233]) * 100 / N
        dr = np.array(REPORTED) * 100 / N
    else:
        ablation = np.array([[rate(Path(m)/s) for m in ['reach_baseline','reach_opt_v1','reach_opt_v2']] for s in ['isaaclab_eval','isaaclab_test2027']])
        sim = np.array([rate(Path('reach_opt_v2')/s) for s in ['isaaclab_test2027','mujoco_test2027_60hz','mujoco_test2027_300hz']])
        dr = np.array([[rate(Path(m)/'robustness2028'/s) for s in SCENARIOS] for m in MODELS])
    # Figure 1: reward ablation
    fig,ax=plt.subplots(figsize=(8.4,4.7),layout='constrained')
    x=np.arange(3)
    for j,(v,label,c) in enumerate(zip(ablation,['Development · seed 2026','Independent · seed 2027'],['#8DA4B8','#246B91'])):
        bars=ax.bar(x+(j-.5)*.34,v,.34,label=label,color=c)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
    ax.set_xticks(x,['Baseline','V1: position','V2: pose balance'])
    style(ax); ax.set_title('Reward shaping improves pose-reaching success',loc='left',weight='bold')
    ax.legend(loc='upper left',frameon=False,fontsize=9)
    save(fig,'reward_ablation',dest)
    # Figure 2: transfer
    fig,ax=plt.subplots(figsize=(8.4,4.5),layout='constrained')
    bars=ax.bar(np.arange(3),sim,.58,color=['#246B91','#23806F','#83B6AD'])
    ax.bar_label(bars,fmt='%.2f%%',padding=4,fontsize=11)
    ax.set_xticks(np.arange(3),['Isaac Lab\n60 Hz','MuJoCo\n60 Hz','MuJoCo\n300 Hz'])
    style(ax); ax.set_title('Frozen PPO actor transfers across simulators',loc='left',weight='bold')
    ax.text(.02,.04,'Seed 2027 · 256 paired cases · 30 Hz policy',transform=ax.transAxes,color='#495867',fontsize=10)
    save(fig,'sim2sim_transfer',dest)
    # Figure 3: robustness
    fig,ax=plt.subplots(figsize=(10.6,5.2),layout='constrained')
    x=np.arange(7)
    for j,(v,label,c) in enumerate(zip(dr,['No additional DR','Mass + inertia + PD DR'],['#8DA4B8','#23806F'])):
        bars=ax.bar(x+(j-.5)*.36,v,.36,label=label,color=c)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,LABELS,rotation=19,ha='right')
    style(ax); ax.set_title('Domain randomization reduces worst-case degradation',loc='left',weight='bold')
    ax.legend(loc='upper left',frameon=False,fontsize=9,ncol=2)
    save(fig,'dr_robustness',dest)
    # Summary CSV, traceable source and actual point estimates
    with (dest/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['experiment','seed','condition','policy','success_percent','source'])
        source='reported_counts' if args.reported else 'metrics.json'
        for i,seed in enumerate([2026,2027]):
            for m,v in zip(['baseline','v1','v2'],ablation[i]): w.writerow(['reward',seed,'nominal',m,v,source])
        for label,v in zip(['isaac60','mujoco60','mujoco300'],sim): w.writerow(['transfer',2027,label,'v2',v,source])
        for m,vs in zip(MODELS,dr):
            for s,v in zip(SCENARIOS,vs): w.writerow(['robustness',2028,s,m,v,source])
    print('Mean perturbed:',dr[:,1:].mean(axis=1),'Worst:',dr[:,1:].min(axis=1))
    # Optional raw-trajectory comparison, only when full evaluation files exist.
    if not args.reported:
        for model in MODELS:
            for s in SCENARIOS:
                path=ROOT/'results'/model/'robustness2028'/s/'trajectories.npz'
                if not path.is_file():
                    print('Skipping trajectory figure (raw arrays unavailable).'); return
        fig,axs=plt.subplots(1,2,figsize=(10.4,4.3),layout='constrained')
        for m,label,c in zip(MODELS,['No additional DR','Combined DR'],['#8DA4B8','#23806F']):
            with np.load(ROOT/'results'/m/'robustness2028/combined_hard/trajectories.npz') as t:
                for ax,key,scale,threshold,unit in zip(axs,['position_error_m','orientation_error_rad'],[100,180/np.pi],[5,15],['cm','deg']):
                    a=t[key]*scale; assert a.shape==(256,120)
                    time=(np.arange(a.shape[1])+1)/30
                    ax.plot(time,np.median(a,axis=0),label=label,color=c,lw=2)
                    ax.fill_between(time,*np.percentile(a,[25,75],axis=0),color=c,alpha=.18)
                    ax.set(xlabel='Time (s)',ylabel=f'Error ({unit})'); ax.grid(alpha=.15); ax.spines[['top','right']].set_visible(False)
        for ax,th,title in zip(axs,[5,15],['Position tracking','Orientation tracking']):
            ax.axhline(th,ls='--',color='#666666',lw=1,label='Success threshold'); ax.set_title(title); ax.legend(frameon=False,fontsize=9)
        fig.suptitle('Combined hard: median and interquartile range (256 cases)',weight='bold')
        save(fig,'hard_tracking',dest)
    print('Saved figures to',dest)

if __name__=='__main__': main()
