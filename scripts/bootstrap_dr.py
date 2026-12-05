"""Paired case-cluster bootstrap across all fixed stress scenarios."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SCENARIOS=['nominal','mass_low','mass_high','pd_low','pd_high','combined_hard','combined_reverse']

def load(model):
    output=[]
    for scenario in SCENARIOS:
        with np.load(ROOT/'results'/model/'robustness2028'/scenario/'trajectories.npz') as t:
            np.testing.assert_array_equal(t['case_ids'],np.arange(256))
            output.append(t['success'].astype(float))
    return np.stack(output)

a,b=load('reach_opt_v2'),load('reach_dr_v1')
assert a.shape==b.shape==(7,256)
# Identical resampling indices for every scenario and both policies.
ids=np.random.default_rng(42).integers(0,256,size=(10000,256))
a_boot,b_boot=a[:,ids].mean(axis=-1),b[:,ids].mean(axis=-1)

def report(name,point,samples):
    low,high=np.percentile(samples*100,[2.5,97.5])
    return f'{name:<22} {point*100:+.2f} pp  95% CI [{low:+.2f}, {high:+.2f}]'

lines=[report(n,b[i].mean()-a[i].mean(),b_boot[i]-a_boot[i]) for i,n in enumerate(SCENARIOS)]
lines += [report('Mean perturbed',b[1:].mean()-a[1:].mean(),b_boot[1:].mean(axis=0)-a_boot[1:].mean(axis=0)),report('Worst-case',b[1:].mean(axis=1).min()-a[1:].mean(axis=1).min(),b_boot[1:].min(axis=0)-a_boot[1:].min(axis=0))]
lines += ['Fixed trained policies; intervals reflect test-case variability only.']
text='\n'.join(lines)+'\n'
print(text,end='')
path=ROOT/'docs/figures/dr_bootstrap.txt'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text)
