"""Synchronous parallel Bellman sweeps with a persistent NumPy thread pool.

Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark."""
import csv, statistics, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cstr_dp as m

def run(workers):
    c,t=np.meshgrid(np.linspace(m.C0,m.C1,m.N),np.linspace(m.T0,m.T1,m.N),indexing='ij')
    goal=m.in_goal(c,t)
    transitions=[]
    for u in m.CONTROLS:
        dc,dt=m.dynamics(c,t,u);transitions.append((c+m.DT*dc,t+m.DT*dt))
    buffers=[np.where(goal,0.0,m.PENALTY),np.empty_like(c)]
    bounds=[(i*m.N//workers,(i+1)*m.N//workers) for i in range(workers)]
    def update(task):
        src,lo,hi=task
        cand=np.stack([m.DT+m.interp(buffers[src],x[lo:hi],y[lo:hi]) for x,y in transitions])
        buffers[1-src][lo:hi]=np.where(goal[lo:hi],0.0,np.min(cand,axis=0))
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(m.H): list(pool.map(update,[(k%2,lo,hi) for lo,hi in bounds]))
    return time.perf_counter()-start,buffers[m.H%2].copy()

if __name__=='__main__':
    reference=m.solve()[0]; rows=[]
    for count in (1,2,4,8,12,16,20,24):
        samples=[];error=0.0
        for repeat in range(3):
            sec,v=run(count);samples.append(sec)
            error=max(error,float(np.max(np.abs(v-reference))))
        assert error<1e-12,(count,error)
        sec=statistics.median(samples)
        print('workers',count,'median_seconds',sec,'max_difference',error,flush=True)
        rows.append((count,sec,error,*samples))
    path=Path(__file__).resolve().parents[1]/'results'/'cstr_parallel_python_h2.csv'
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('workers','median_seconds','speedup_from_one','max_abs_difference','sample1','sample2','sample3'))
        for count,sec,error,*samples in rows: w.writerow((count,sec,rows[0][1]/sec,error,*samples))
