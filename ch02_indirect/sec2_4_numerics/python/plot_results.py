"""Plot the results produced by numerics.py; run from any directory."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
with (p/'convergence.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, problem, title in zip(axes, ('oscillator','goddard_bang'), ('Harmonic oscillator', 'Goddard powered arc')):
    for method, marker in [('RK4','o'),('RK45','s')]:
        values = [r for r in rows if r['problem']==problem and r['method']==method]
        ax.loglog([int(r['evaluations']) for r in values], [float(r['error']) for r in values], marker+'-', label=method)
    ax.set(xlabel='Right-hand-side evaluations', ylabel='Endpoint maximum error', title=title)
    ax.grid(True, which='both', alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(p/'convergence.pdf'); plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, name, title in zip(axes, ('oscillator','goddard_bang'), ('Harmonic oscillator','Goddard powered arc')):
    with (p/(name+'_steps.csv')).open(newline='') as f: values=list(csv.DictReader(f))
    ax.step([float(r['t']) for r in values],[float(r['step']) for r in values],where='post')
    ax.set(xlabel='Time',ylabel='Accepted step',title=title); ax.grid(True,alpha=.3)
fig.tight_layout(); fig.savefig(p/'adaptive_steps.pdf'); plt.close(fig)
data=json.loads((p/'results.json').read_text(encoding='utf8'))['ensemble']
keys=['1','2','4','8']; fig, ax=plt.subplots(figsize=(5,3.2))
ax.plot([int(k) for k in keys],[data['speedup'][k] for k in keys],'o-')
ax.set(xlabel='Workers',ylabel='Speedup relative to sequential',xticks=[1,2,4,8]); ax.grid(True,alpha=.3)
fig.tight_layout(); fig.savefig(p/'speedup.pdf'); plt.close(fig)
