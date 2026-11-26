"""Plot the recorded value function, initial policy and verified rollout."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--results",default="results")
p.add_argument("--figures",default="figures/ch03")
a=p.parse_args()
source=Path(a.results); dest=Path(a.figures); dest.mkdir(parents=True,exist_ok=True)
value=np.loadtxt(source/"value.csv",delimiter=",")
policy=np.loadtxt(source/"policy_initial.csv",delimiter=",")
trajectory=np.loadtxt(source/"rollout.csv",delimiter=",",skiprows=1)
theta_path=trajectory[:,1].copy()
theta_path[np.r_[False, np.abs(np.diff(theta_path))>np.pi]]=np.nan
goal=(np.abs(-np.pi+np.arange(value.shape[0])*2*np.pi/value.shape[0])[:,None]<=.15) & (np.abs(np.linspace(-8,8,value.shape[1]))[None,:]<=.5)
control=np.ma.array(3*(policy-1),mask=goal)
fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for axis,data,title,cmap,limits in ((ax[0],value,"Value at t=0 (clipped at 10)","viridis",(0,10)),(ax[1],control,"Torque at t=0 (N m)","coolwarm",(-3,3))):
    im=axis.imshow(data.T,origin="lower",extent=(-np.pi,np.pi,-8,8),aspect="auto",cmap=cmap,vmin=limits[0],vmax=limits[1])
    axis.plot(theta_path,trajectory[:,2],color="white",lw=1.2)
    axis.set(xlabel=r"$\theta$ (rad)",ylabel=r"$\omega$ (rad/s)",title=title)
    fig.colorbar(im,ax=axis)
fig.savefig(dest/"pendulum_value_policy.png",dpi=200);plt.close(fig)
fig,ax=plt.subplots(3,1,figsize=(7,6),sharex=True,constrained_layout=True)
for axis,col,label in zip(ax,(1,2,3),(r"$\theta$ (rad)",r"$\omega$ (rad/s)",r"$u$ (N m)")):
    axis.plot(trajectory[:,0],trajectory[:,col]);axis.set_ylabel(label);axis.grid(alpha=.25)
ax[-1].set_xlabel("Time (s)")
fig.savefig(dest/"pendulum_rollout.png",dpi=200);plt.close(fig)
