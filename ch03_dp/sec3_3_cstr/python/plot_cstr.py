"""Render the initial Bellman value, policy and tested RK4 trajectory."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import cstr_dp as m

root=Path(__file__).resolve().parents[4]
out=root/'figures'/'ch03';out.mkdir(parents=True,exist_ok=True)
v=m.solve();cs=np.linspace(m.C0,m.C1,m.N);ts=np.linspace(m.T0,m.T1,m.N)
c,t=np.meshgrid(cs,ts,indexing='ij');cand=[]
for u in m.CONTROLS:
    dc,dt=m.dynamics(c,t,u);cand.append(m.DT+m.interp(v[1],c+m.DT*dc,t+m.DT*dt))
policy=np.argmin(np.stack(cand),axis=0);policy[m.in_goal(c,t)]=1
traj=np.genfromtxt(Path(__file__).resolve().parents[1]/'results'/'cstr_python.csv',delimiter=',',names=True)
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
im=ax[0].pcolormesh(cs,ts,np.minimum(v[0].T,6),shading='nearest',cmap='viridis');fig.colorbar(im,ax=ax[0],label='value (clipped at 6)')
ax[0].plot(traj['concentration'],traj['temperature'],'w.-',ms=3,lw=1);ax[0].set_title('Initial value and RK4 rollout')
im2=ax[1].pcolormesh(cs,ts,np.array(m.CONTROLS)[policy].T,shading='nearest',cmap='coolwarm',vmin=-.4,vmax=.4);fig.colorbar(im2,ax=ax[1],ticks=[-.4,0,.4],label='control')
ax[1].plot(traj['concentration'],traj['temperature'],'k.-',ms=3,lw=1);ax[1].set_title('Initial policy and rollout')
for a in ax:a.set(xlabel='concentration c',ylabel='temperature T')
fig.savefig(out/'cstr_value_policy.png',dpi=180);plt.close(fig)
