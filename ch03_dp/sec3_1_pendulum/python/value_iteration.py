"""Finite-horizon semi-Lagrangian control of an upright pendulum.

theta is measured from the upright: positive gravity destabilizes theta=0.
The Bellman model is forward Euler with zero-order-held torque; rollout is RK4.
"""
import argparse
import json
import math
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

NTH, NW, DT, STEPS = 101, 81, 0.05, 200
WMAX, TARGET_TH, TARGET_W, FAILURE = 8.0, 0.15, 0.5, 100.0
CONTROLS = np.array([-3.0, 0.0, 3.0])


def rhs(x, u):
    return np.array([x[1], (u - .1*x[1] + 4.905*math.sin(x[0]))/.25])


def wrap(t):
    return (t + np.pi) % (2*np.pi) - np.pi


def build_problem(nth=NTH, nw=NW):
    th = -np.pi + np.arange(nth)*2*np.pi/nth
    w = np.linspace(-WMAX, WMAX, nw)
    thg, wg = np.meshgrid(th, w, indexing="ij")
    goal = (np.abs(thg) <= TARGET_TH) & (np.abs(wg) <= TARGET_W)
    x = (wrap(thg + DT*wg) + np.pi) * nth / (2*np.pi)
    ix = np.floor(x).astype(int) % nth
    fx = x-np.floor(x)
    transitions = []
    for u in CONTROLS:
        wn = wg + DT*(u - .1*wg + 4.905*np.sin(thg))/.25
        outside = np.abs(wn) > WMAX
        y = np.clip((wn+WMAX)*(nw-1)/(2*WMAX), 0, nw-1)
        iy = np.minimum(np.floor(y).astype(int), nw-2)
        fy = y-iy
        transitions.append((ix, (ix+1)%nth, iy, fx, fy, outside))
    return th, w, goal, transitions


def solve(nth=NTH, nw=NW, steps=STEPS, workers=1):
    th,w,goal,transitions=build_problem(nth,nw)
    v = np.full((nth,nw), FAILURE)
    v[goal] = 0
    policies = np.zeros((steps,nth,nw),dtype=np.int8)
    def update(bounds):
        start,end=bounds
        sl=slice(start,end)
        candidates=[]
        for i,j,l,fx,fy,out in transitions:
            i,j,l,fx,fy,out=(a[sl] for a in (i,j,l,fx,fy,out))
            interp = ((1-fx)*(1-fy)*v[i,l] + fx*(1-fy)*v[j,l]
                      + (1-fx)*fy*v[i,l+1] + fx*fy*v[j,l+1])
            candidates.append(np.where(out, FAILURE, DT+interp))
        best=candidates[0].copy()
        choice=np.zeros_like(best,dtype=np.int8)
        for a in (1,2):
            better=candidates[a] < best-1e-12
            best=np.where(better,candidates[a],best)
            choice=np.where(better,a,choice)
        return sl,np.where(goal[sl],0,best),np.where(goal[sl],0,choice)
    bounds=[(int(a),int(b)) for a,b in zip(np.linspace(0,nth,workers+1,dtype=int)[:-1],np.linspace(0,nth,workers+1,dtype=int)[1:]) if a<b]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(steps-1,-1,-1):
            new=np.empty_like(v)
            results=map(update,bounds) if workers==1 else pool.map(update,bounds)
            for sl,values,choice in results:
                new[sl]=values
                policies[k,sl]=choice
            v=new
    return th,w,v,policies


def rollout(policies, dt_sim=.005):
    # The policy is piecewise constant in time; nearest grid policy is used.
    nth,nw=policies.shape[1:]
    x=np.array([-np.pi,0.0]); rows=[]
    for k in range(len(policies)):
        if abs(wrap(x[0]))<=TARGET_TH and abs(x[1])<=TARGET_W:
            break
        i=int(np.floor((wrap(x[0])+np.pi)*nth/(2*np.pi)+.5))%nth
        j=int(np.clip(np.floor((x[1]+WMAX)*(nw-1)/(2*WMAX)+.5),0,nw-1))
        u=float(CONTROLS[policies[k,i,j]])
        for _ in range(round(DT/dt_sim)):
            rows.append((k*DT+_*dt_sim,wrap(x[0]),x[1],u))
            a=rhs(x,u); b=rhs(x+dt_sim*a/2,u); c=rhs(x+dt_sim*b/2,u); d=rhs(x+dt_sim*c,u)
            x += dt_sim*(a+2*b+2*c+d)/6
            x[0]=wrap(x[0])
        if abs(x[1])>WMAX: break
    reached=abs(wrap(x[0]))<=TARGET_TH and abs(x[1])<=TARGET_W
    return np.asarray(rows),x,bool(reached)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results')
    parser.add_argument('--workers',type=int,default=1,choices=(1,2,4,8))
    args=parser.parse_args()
    dest=Path(args.output); dest.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    th,w,v,p=solve(workers=args.workers)
    elapsed=time.perf_counter()-start
    rows,x,reached=rollout(p)
    np.savetxt(dest/'value.csv',v,delimiter=',')
    np.savetxt(dest/'policy_initial.csv',p[0],delimiter=',',fmt='%d')
    np.savetxt(dest/'rollout.csv',rows,delimiter=',',header='time,theta,omega,torque',comments='')
    info={'grid':[NTH,NW], 'dt':DT, 'steps':STEPS,'terminal_penalty':FAILURE,
          'value_sum':float(v.sum()),'policy_sum':int(p[0].sum()),'start_value':float(v[0,NW//2]),
          'workers':args.workers,'elapsed_seconds':elapsed,'goal_reached':reached,'final_state':x.tolist(),'rollout_time':len(rows)*.005}
    (dest/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2))

if __name__=='__main__':
    main()
