"""Regenerate the four empirical vector figures in the Springer article.

Reads only frozen P4 result tables and archived selected control vectors.
Does not run HEOM, refit a model, optimize any pulse, or alter results.
Run from package root: python scripts/regenerate_figures.py
Requires numpy, pandas, matplotlib.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
EVIDENCE = ROOT / "evidence"
EVIDENCE.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.7,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.07,
})
COLORS={"CPTP-ME-robust":"#145A74", "GRAPE-HEOM-robust":"#AC6747", "GRU-robust":"#B54354"}

def save(figure, name):
    for ext in ("pdf", "svg", "png"):
        figure.savefig(OUT / (name + "." + ext), dpi=300)
    plt.close(figure)

def bath_means():
    x=pd.read_csv(DATA/'verification_with_cma.csv')
    g=pd.read_csv(DATA/'grape_verification.csv')
    g=g[g['set']=='heldout']
    data=pd.concat([x[['method','seed','theta_idx','F']],g[['method','seed','theta_idx','F']]],ignore_index=True)
    return data.groupby(['method','theta_idx'],as_index=False).F.mean()

average=bath_means()
view=average.pivot(index='theta_idx',columns='method',values='F')
assert len(view)==25

# Figure 4: comparisons at common bath points.
fig,axs=plt.subplots(1,2,figsize=(6.65,2.75),sharey=True)
for ax,base in zip(axs,['GRAPE-HEOM-robust','GRU-robust']):
    x=view['CPTP-ME-robust'];y=view[base]
    ax.scatter(x,y,s=25,facecolors='none',edgecolors=COLORS[base],linewidths=1.2)
    ax.plot([0.70,1],[0.70,1],ls=':',c='#555',lw=1.0)
    ax.set(xlim=(.70,.98),ylim=(.70,.98),xlabel='CPTP-ME verified fidelity',
           ylabel='Comparator verified fidelity' if ax==axs[0] else '',
           title='Comparator: '+('HEOM--GRAPE' if 'GRAPE' in base else 'GRU'))
    ax.text(.04,.96,f'25 bath samples; seed-averaged\nmean difference CPTP - baseline = {(x-y).mean():+.4f}',
            transform=ax.transAxes,ha='left',va='top',fontsize=7.6)
axs[1].set_ylabel('');fig.tight_layout(w_pad=2);save(fig,'paired_fidelity')

# Figure 5: predictions evaluated against independent HEOM verification.
ver=pd.read_csv(DATA/'verification_with_cma.csv')
ver=ver[ver.method.isin(['CPTP-ME-robust','GRU-robust'])]
fig,axs=plt.subplots(1,2,figsize=(6.7,2.75),sharex=True,sharey=True)
for ax,method in zip(axs,['CPTP-ME-robust','GRU-robust']):
    data=ver[ver.method==method]
    ax.scatter(data.F,data.F_hat,s=12,alpha=.5,color=COLORS[method],edgecolors='none')
    ax.plot([.78,1.04],[.78,1.04],'k:',lw=1.1)
    ax.axhline(1,color='#9A9A9A',ls='--',lw=.8)
    ax.set(xlim=(.78,1.04),ylim=(.78,1.04),xlabel='HEOM-verified fidelity',
           ylabel='Surrogate-predicted fidelity' if ax==axs[0] else '',
           title=method.replace('-robust',''))
    ax.text(.03,.98,f'{len(data)} pulse--bath pairs',transform=ax.transAxes,va='top',fontsize=7.5)
fig.tight_layout(w_pad=2);save(fig,'prediction_gap')

# Figure 6: paired robust minus nominal differences on the 25 bath points.
df=pd.DataFrame({'bath_index':view.index,
                 'robust_F':view['CPTP-ME-robust'].values,
                 'nominal_F':view['CPTP-ME-nominal'].values})
df['gain']=df.robust_F-df.nominal_F
df.to_csv(OUT/'robust_gain_plotdata.csv',index=False)
fig,ax=plt.subplots(figsize=(6.6,2.7))
ax.axhline(0,c='#666666',lw=0.8)
ax.vlines(df.bath_index,0,df.gain,color=COLORS['CPTP-ME-robust'],lw=1.5)
ax.scatter(df.bath_index,df.gain,s=17,color=COLORS['CPTP-ME-robust'])
ax.set(xlabel='Held-out bath index (fixed seed 12345)',
       ylabel='Mean verified fidelity gain\n(robust - nominal)',
       title='Incremental effect of robust pulse optimization')
ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
fig.tight_layout();save(fig,'robust_gain')

# Figure 7: pulse components from archived optimized control parameters.
state=json.loads((DATA/'state.json').read_text())
z_cptp=np.asarray(state['pulses']['CPTP-ME-robust|0']['z'])
z_grape=np.asarray(json.loads((DATA/'grape_seed0.json').read_text())['z'])
assert z_cptp.shape == z_grape.shape == (8,2)
u1=2*np.tanh(z_cptp);u2=2*np.tanh(z_grape)
times=np.arange(9)*.5
fig,axs=plt.subplots(2,1,figsize=(6.6,3.55),sharex=True)
for k,ax in enumerate(axs):
    ax.stairs(u1[:,k],times,lw=2,color=COLORS['CPTP-ME-robust'],label='CPTP-ME')
    ax.stairs(u2[:,k],times,lw=1.5,linestyle='--',color=COLORS['GRAPE-HEOM-robust'],label='HEOM--GRAPE')
    ax.set(ylabel=rf'$u_{"x" if k==0 else "y"}$',ylim=(-2.1,2.1));ax.grid(alpha=.2)
axs[0].legend(frameon=False,ncol=2);axs[1].set_xlabel('Control time (dimensionless units)')
fig.tight_layout(h_pad=.3);save(fig,'optimized_pulses')

filenames=['verification_with_cma.csv','grape_verification.csv','confirm_fresh_verification.csv',
           'gap.csv','final_paired_vs_cptp.csv','data.npz','state.json','grape_seed0.json']
with open(EVIDENCE/'figure_source_hashes.tsv','w',encoding='utf-8') as handle:
    for name in filenames:
        handle.write(name+'\t'+hashlib.sha256((DATA/name).read_bytes()).hexdigest()+'\n')
print('Regenerated 4 charts from archived result inputs, without simulation or optimization.')
