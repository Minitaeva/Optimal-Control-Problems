"""Finite-horizon semi-Lagrangian DP for a dimensionless, exothermic CSTR."""
import argparse
import csv
import math
import pathlib
import time
import numpy as np

N, H, DT = 61, 120, 0.05
C0, C1, T0, T1 = 0.3, 1.05, 0.85, 1.45
CONTROLS = (-0.4, 0.0, 0.4)
PENALTY, OUTSIDE = 50.0, 1.0e6
GOAL_C, GOAL_T, GOAL_RADIUS = 0.7, 1.15, 0.035
DC, DTH = (C1-C0)/(N-1), (T1-T0)/(N-1)

def dynamics(c, t, u):
    rate = (3.0/7.0)*np.exp(3.0*(1.0/1.15-1.0/t))*c
    return 1.0-c-rate, 1.0-t+0.5*rate+u

def interp(v, c, t):
    x, y = (c-C0)/DC, (t-T0)/DTH
    valid = (x >= 0) & (x <= N-1) & (y >= 0) & (y <= N-1)
    i = np.minimum(np.maximum(np.floor(x).astype(int), 0), N-2)
    j = np.minimum(np.maximum(np.floor(y).astype(int), 0), N-2)
    a, b = np.clip(x-i,0,1), np.clip(y-j,0,1)
    z = ((1-a)*(1-b)*v[i,j]+a*(1-b)*v[i+1,j]
         +(1-a)*b*v[i,j+1]+a*b*v[i+1,j+1])
    return np.where(valid,z,OUTSIDE)

def in_goal(c,t):
    return (np.abs(c-GOAL_C)<=GOAL_RADIUS) & (np.abs(t-GOAL_T)<=GOAL_RADIUS)

def solve():
    cs, ts = np.linspace(C0,C1,N), np.linspace(T0,T1,N)
    c,t=np.meshgrid(cs,ts,indexing='ij')
    goal=in_goal(c,t)
    transitions=[]
    for u in CONTROLS:
        dc,dt=dynamics(c,t,u)
        transitions.append((c+DT*dc,t+DT*dt))
    values=np.empty((H+1,N,N));values[H]=np.where(goal,0.0,PENALTY)
    for k in range(H-1,-1,-1):
        cand=np.stack([DT+interp(values[k+1],x,y) for x,y in transitions])
        values[k]=np.where(goal,0.0,np.min(cand,axis=0))
    return values

def rk4(c,t,u,h):
    a,b=dynamics(c,t,u); d,e=dynamics(c+h*a/2,t+h*b/2,u)
    f,g=dynamics(c+h*d/2,t+h*e/2,u); q,r=dynamics(c+h*f,t+h*g,u)
    return c+h*(a+2*d+2*f+q)/6, t+h*(b+2*e+2*g+r)/6

def rollout(values,c=0.9,t=1.0):
    rows=[]
    for k in range(H):
        if in_goal(c,t): break
        costs=[]
        for u in CONTROLS:
            dc,dt=dynamics(c,t,u)
            costs.append(DT+float(interp(values[k+1],np.array(c+DT*dc),np.array(t+DT*dt))))
        u=CONTROLS[int(np.argmin(costs))]; rows.append((k*DT,c,t,u))
        for _ in range(5): c,t=rk4(c,t,u,DT/5)
        if not (C0<=c<=C1 and T0<=t<=T1): raise RuntimeError('rollout left grid')
    rows.append((len(rows)*DT,c,t,0.0))
    return rows, bool(in_goal(c,t))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path,default=pathlib.Path('results'))
    args=ap.parse_args();start=time.perf_counter();values=solve();elapsed=time.perf_counter()-start
    rows,reached=rollout(values);args.output.mkdir(parents=True,exist_ok=True)
    np.savetxt(args.output/'cstr_python_grid.csv',values[0].ravel(),fmt='%.17g')
    with (args.output/'cstr_python.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(('time','concentration','temperature','control'));writer.writerows(rows)
    print('grid_nodes=%d horizon=%d dt=%.17g' % (N*N,H,DT))
    print('V0_initial=%.17g reached=%s time=%.17g c=%.17g T=%.17g' % (interp(values[0],np.array(.9),np.array(1.0)),reached,*rows[-1][:3]))
    print('value_sum=%.17g solve_seconds=%.9g' % (values[0].sum(),elapsed))
    if not reached: raise RuntimeError('goal not reached')

if __name__=='__main__': main()
