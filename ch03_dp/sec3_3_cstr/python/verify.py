"""Refinement, cross-language trajectory checks, and reproducibility metadata."""
import csv, json, platform, subprocess
from pathlib import Path
import numpy as np
import cstr_dp as model

out=Path(__file__).resolve().parents[1]/'results'
base=out/'cstr_python.csv'
ref=np.genfromtxt(base,delimiter=',',names=True)
assert np.max(np.abs(model.dynamics(.7,1.15,0))) < 1e-14
assert np.all((ref['concentration']>=model.C0)&(ref['concentration']<=model.C1))
assert np.all((ref['temperature']>=model.T0)&(ref['temperature']<=model.T1))
assert set(ref['control']).issubset(set(model.CONTROLS))
assert model.in_goal(ref['concentration'][-1],ref['temperature'][-1])
grid=np.loadtxt(out/'cstr_python_grid.csv')
for language in ('julia','csharp'):
    other=np.genfromtxt(out/f'cstr_{language}.csv',delimiter=',',names=True)
    assert len(ref)==len(other)
    for name in ref.dtype.names:
        assert np.max(np.abs(ref[name]-other[name])) < 1e-12, (language,name)
    assert np.max(np.abs(grid-np.loadtxt(out/f'cstr_{language}_grid.csv')))<1e-9
print('Cross-platform trajectories agree to 1e-12.')

records=[]
for n,dt in ((41,.05),(61,.05),(81,.05),(61,.025)):
    model.N=n; model.DT=dt; model.H=round(6/dt)
    model.DC=(model.C1-model.C0)/(n-1);model.DTH=(model.T1-model.T0)/(n-1)
    v=model.solve();rows,reached=model.rollout(v)
    value=float(model.interp(v[0],np.array(.9),np.array(1.0)))
    records.append((n,dt,value,reached,rows[-1][0],rows[-1][1],rows[-1][2]))
    print('refinement',records[-1])
with (out/'cstr_refinement.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(('nodes_each_axis','dt','initial_value','goal_reached','goal_time','final_c','final_T'));w.writerows(records)
metadata={'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'python':platform.python_version(),'numpy':np.__version__,'julia':subprocess.check_output(['julia','--version'],text=True).strip(),'dotnet':subprocess.check_output(['dotnet','--version'],text=True).strip()}
(out/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
