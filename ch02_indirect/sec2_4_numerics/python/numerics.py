"""Section 2.4: deterministic integration and shooting experiments.

Run: python numerics.py [--quick]. Results are written alongside this file.
The adaptive integrator uses Dormand--Prince 5(4), componentwise scaled
infinity-norm error control and a bounded, deterministic step controller.
"""
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import statistics
import sys
import time

OUT = Path(__file__).resolve().parent

def oscillator(t, y):
    return (y[1], -y[0])

def goddard(t, y):
    h, v, m = y
    drag = 310.0*v*v*math.exp(-500.0*(h-1.0))
    return (v, (3.5-drag)/m-1.0/(h*h), -7.0)

def combine(y, h, terms):
    return tuple(y[i] + h*sum(a*k[i] for a, k in terms) for i in range(len(y)))

def rk4(f, y0, t0, tf, step):
    y, t, n = tuple(y0), t0, 0
    while t < tf:
        h = min(step, tf-t)
        k1=f(t,y); k2=f(t+h/2,combine(y,h,[(.5,k1)]))
        k3=f(t+h/2,combine(y,h,[(.5,k2)])); k4=f(t+h,combine(y,h,[(1,k3)]))
        y=combine(y,h,[(1/6,k1),(1/3,k2),(1/3,k3),(1/6,k4)])
        n += 1; t = min(tf, t0 + n*step)
    return y, {'steps': n, 'evaluations': 4*n}

# Dormand--Prince tableau: the last stage is also the seventh function call.
A = ((), (1/5,), (3/40,9/40), (44/45,-56/15,32/9),
     (19372/6561,-25360/2187,64448/6561,-212/729),
     (9017/3168,-355/33,46732/5247,49/176,-5103/18656),
     (35/384,0,500/1113,125/192,-2187/6784,11/84))
C = (0,1/5,3/10,4/5,8/9,1,1)
B5 = (35/384,0,500/1113,125/192,-2187/6784,11/84,0)
B4 = (5179/57600,0,7571/16695,393/640,-92097/339200,187/2100,1/40)

def rk45(f, y0, t0, tf, rtol, atol=None, initial_step=None):
    atol = rtol if atol is None else atol
    t, y = t0, tuple(y0)
    h = initial_step if initial_step is not None else (tf-t0)/20
    accepted = rejected = 0
    history=[]
    while t < tf:
        h = min(h, tf-t)
        if h <= 1e-15*max(1.0,abs(t)):
            raise ArithmeticError('adaptive step underflow')
        ks=[]
        for i in range(7):
            stage=combine(y,h,list(zip(A[i],ks)))
            ks.append(f(t+C[i]*h,stage))
        high=combine(y,h,list(zip(B5,ks)))
        low=combine(y,h,list(zip(B4,ks)))
        err=max(abs(high[i]-low[i])/(atol+rtol*max(abs(y[i]),abs(high[i]))) for i in range(len(y)))
        if not math.isfinite(err): raise ArithmeticError('non-finite error estimate')
        if err <= 1:
            t += h; y=high; accepted += 1; history.append((t,h))
        else:
            rejected += 1
        h *= 5.0 if err == 0 else min(5.0,max(0.2,0.9*err**(-0.2)))
        if accepted+rejected > 1000000: raise ArithmeticError('step limit exceeded')
    return y, {'steps':accepted, 'rejected':rejected, 'evaluations':7*(accepted+rejected), 'history':history}

def safeguarded_newton(f, lo, hi, tol=1e-12, max_iter=100):
    flo, fhi=f(lo),f(hi)
    if flo*fhi > 0: raise ValueError('root is not bracketed')
    x=(lo+hi)/2
    for iteration in range(1,max_iter+1):
        fx=f(x)
        if abs(fx)<tol: return x,fx,iteration
        if flo*fx <= 0: hi,fhi=x,fx
        else: lo,flo=x,fx
        dx=1e-5*max(1,abs(x))
        derivative=(f(x+dx)-f(x-dx))/(2*dx)
        trial=x-fx/derivative if derivative and math.isfinite(derivative) else math.nan
        x=trial if math.isfinite(trial) and lo<trial<hi else (lo+hi)/2
    raise ArithmeticError('Newton did not converge')

def shoot(target):
    def residual(s): return rk4(oscillator,(1,s),0,1,.01)[0][0]-target
    return safeguarded_newton(residual,-4,4)

def ensemble_item(i):
    root,residual,_=shoot(.3 + i*.005)
    return root,residual

def maxerr(x,y): return max(abs(a-b) for a,b in zip(x,y))

def main():
    quick='--quick' in sys.argv
    ref, _=rk4(goddard,(1,0,1),0,.02,.000001)
    exact=(math.cos(10),-math.sin(10))
    rows=[]
    for name,f,y0,tf,truth,steps in [('oscillator',oscillator,(1,0),10,exact,(.2,.1,.05)),
                                    ('goddard_bang',goddard,(1,0,1),.02,ref,(.002,.001,.0005))]:
        for step in steps:
            y,info=rk4(f,y0,0,tf,step)
            rows.append(dict(problem=name,method='RK4',setting=step,error=maxerr(y,truth),**info))
        for tol in (1e-4,1e-6,1e-8,1e-10):
            y,info=rk45(f,y0,0,tf,tol)
            hist=info.pop('history')
            rows.append(dict(problem=name,method='RK45',setting=tol,error=maxerr(y,truth),**info))
            if tol == 1e-8:
                with (OUT/(name+'_steps.csv')).open('w',newline='') as file:
                    writer=csv.writer(file); writer.writerow(('t','step')); writer.writerows(hist)
    for name in ('oscillator','goddard_bang'):
        e=[x['error'] for x in rows if x['problem']==name and x['method']=='RK4']
        assert e[0]>e[1]>e[2], (name,e)
        e=[x['error'] for x in rows if x['problem']==name and x['method']=='RK45']
        assert e[-1]<e[0], (name,e)
    root,residual,it=shoot(.5)
    assert abs(residual)<1e-12 and abs(root-(.5-math.cos(1))/math.sin(1))<1e-8
    indices=list(range(64 if not quick else 8))
    baseline=[ensemble_item(i) for i in indices]
    timings={}
    for workers in (1,2,4,8):
        durations=[]
        for _ in range(1 if quick else 3):
            start=time.perf_counter()
            if workers==1: result=[ensemble_item(i) for i in indices]
            else:
                with mp.Pool(workers) as pool: result=pool.map(ensemble_item,indices)
            durations.append(time.perf_counter()-start)
            assert result==baseline
        timings[str(workers)]=statistics.median(durations)
    result={'platform':platform.platform(),'python':sys.version,'cpu_count':os.cpu_count(),
            'goddard_reference':ref,'experiments':rows,'shooting':{'root':root,'residual':residual,'iterations':it},
            'ensemble':{'size':len(indices),'checksum':sum(x[0] for x in baseline),'seconds':timings,
                        'speedup':{k:timings['1']/v for k,v in timings.items()},'repetitions':1 if quick else 3}}
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (OUT/'convergence.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=('problem','method','setting','error','steps','evaluations','rejected'))
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    mp.freeze_support(); main()
