#!/usr/bin/env python3
"""Paper-specific legible redraws for selective prediction and stress curves."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results/photon'; OUT=ROOT/'paper/figures_ieee'; OUT.mkdir(exist_ok=True)
LEVELS=['0','1','2','3','4','5','X1']; X=np.arange(7)
def score(model,lev): return pd.read_csv(RES/'scores'/f'{model}__{"X1" if lev=="X1" else "L"+lev}.csv')
def outcome(model,lev):
 d=score(model,lev); y=d.y.to_numpy(int); pred=d.pred.to_numpy(int); ans=d.answer.astype(bool).to_numpy(); low=y==1
 return ans.mean(),(pred[ans]==y[ans]).mean(),(low&ans&(pred==1)).sum()/low.sum(),(low&~ans).sum()/low.sum(),(low&ans&(pred==0)).sum()/low.sum()
def curve(model,lev):
 d=score(model,lev); y=d.y.to_numpy(int); pred=d.pred.to_numpy(int); conf=(d.conf if 'conf' in d else abs(d.score-.5)).to_numpy(float)
 order=np.argsort(-conf,kind='stable'); c=(pred[order]==y[order]).astype(float); cov=np.arange(1,len(c)+1)/len(c); acc=np.cumsum(c)/np.arange(1,len(c)+1)
 idx=np.unique(np.clip((np.linspace(.05,1,80)*len(c)).astype(int)-1,0,len(c)-1)); return cov[idx],1-acc[idx]
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8})
# coverage-error
fig,axs=plt.subplots(1,3,figsize=(6.8,2.5),sharey=True)
for ax,lev,t in zip(axs,['0','4','X1'],['L0 clean','L4 severe attenuation','X1 out of family']):
 x,y=curve('distill2',lev); ax.plot(x,y,lw=1.8,color='#b2182b',label='confidence ordering')
 yy=[]; xx=np.linspace(.05,1,80)
 d=score('distill2',lev); base=(d.pred.to_numpy(int)!=d.y.to_numpy(int)).mean()
 ax.plot(xx,np.full_like(xx,base),ls='--',lw=1.2,color='0.35',label='random abstention')
 cov,aa,*_=outcome('distill2',lev); ax.scatter([cov],[1-aa],s=25,color='#2166ac',zorder=3,label='saved operating point')
 ax.set(title=t,xlabel='coverage'); ax.grid(alpha=.25); ax.set_xlim(.05,1)
axs[0].set_ylabel('error among answered'); axs[-1].legend(frameon=False,loc='upper right')
fig.tight_layout(); fig.savefig(OUT/'fig_coverage_error.png',dpi=220); plt.close(fig)
# low outcomes
rows=np.array([outcome('distill2',l)[2:] for l in LEVELS])
fig,ax=plt.subplots(figsize=(6.5,3.0)); bot=np.zeros(len(X))
for j,(lab,col) in enumerate([('low alert','#1a9850'),('unsure','#fdae61'),('called normal','#d73027')]):
 ax.bar(X,rows[:,j],bottom=bot,label=lab,color=col,width=.72); bot+=rows[:,j]
ax.set_xticks(X,['L0','L1','L2','L3','L4','L5','X1']); ax.set_ylim(0,1); ax.set_ylabel('share of truly low windows'); ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.14)); ax.grid(axis='y',alpha=.25)
for x,v in zip(X,rows[:,0]): ax.text(x,max(.03,v/2),f'{100*v:.0f}%',ha='center',va='center',fontsize=7)
fig.tight_layout(); fig.savefig(OUT/'fig_low_outcomes.png',dpi=220); plt.close(fig)
# stress curve at final size
T=pd.read_csv(RES/'TABLE.csv',dtype={'level':str})
models=[('chain_v1','chain v1','#7570b3'),('ctl_dc_lr','DC-colour control','#1b9e77'),('distill','PhotonDistill','#e7298a'),('distill2','PhotonDistill2','#d95f02')]
fig,axs=plt.subplots(2,2,figsize=(6.8,5.1),sharex=True)
ylims={'tm_bacc':(.42,.95),'auroc':(.42,.95),'acc_cov100':(.42,.95),'worst_person_tm':(.34,.95)}
for ax,(key,title) in zip(axs.ravel(),[('tm_bacc','time-matched balanced accuracy'),('auroc','AUROC'),('acc_cov100','forced accuracy'),('worst_person_tm','worst-person TM')]):
 for m,lab,col in models:
  vals=[]
  for lev in LEVELS:
   q=T[(T.model==m)&(T.level==lev)]; vals.append(float(q.iloc[0][key]) if len(q) else np.nan)
  ax.plot(X,vals,'o-',ms=3,lw=1.4,color=col,label=lab)
 ax.set(title=title,xticks=X,xticklabels=['L0','L1','L2','L3','L4','L5','X1'],ylim=ylims[key]); ax.grid(alpha=.25)
axs[1,0].set_xlabel('simulation level'); axs[1,1].set_xlabel('simulation level'); axs[0,0].legend(frameon=False,loc='lower left')
fig.tight_layout(); fig.savefig(OUT/'fig_stresscurve_paper.png',dpi=220); plt.close(fig)


# Paired stress gain, regenerated from the current TABLE.csv rather than a static PDF.
sel=['4','5','X1']; labs=['L4 (sim.)','L5 (sim.)','X1 (out of family)']
fig,ax=plt.subplots(figsize=(5.8,2.8))
vals=[]; los=[]; his=[]; better=[]
for lev in sel:
 q=T[(T.model=='distill2')&(T.level==lev)].iloc[0]
 vals.append(q.diff_vs_chain_v1); los.append(q.diff_lo); his.append(q.diff_hi); better.append(f"{int(q.n_people_improved)}/{int(q.n_people_compared)} better")
xx=np.arange(len(sel)); ax.axhline(0,color='black',lw=.9)
ax.errorbar(xx,vals,yerr=[np.array(vals)-np.array(los),np.array(his)-np.array(vals)],fmt='o',ms=4,lw=1.2,capsize=4,color='#2E6F9E')
for x,v,lo,hi,b in zip(xx,vals,los,his,better): ax.text(x,hi+.025,f'{v:+.3f}\n[{lo:+.3f}, {hi:+.3f}]\n{b}',ha='center',fontsize=7)
ax.set_xticks(xx,labs,fontsize=8); ax.set_ylabel('paired TM gain vs chain',fontsize=8); ax.tick_params(labelsize=7.5)
ax.set_ylim(min(0,min(los)-.06),max(his)+.13); ax.grid(axis='y',alpha=.25); ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT/'fig_stress_gain.png',dpi=220); plt.close(fig)

# PhotonDistill2 architecture, redrawn at final manuscript width.
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fig,ax=plt.subplots(figsize=(6.9,4.8)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
def bx(x,y,w,h,text,fc,ec,fs=7.4,bold=False):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.012',fc=fc,ec=ec,lw=1.0))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.25)
def ar(x0,y0,x1,y1,label=None,color='#555'):
 ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=9,lw=1.0,color=color,shrinkA=0,shrinkB=0))
 if label: ax.text((x0+x1)/2,(y0+y1)/2+0.018,label,ha='center',fontsize=6.5,color=color)
OR='#FFF4DE'; BL='#EAF2FA'; GN='#EAF5EF'; RS='#FCE8E6'; GY='#F2F2F2'
corange='#E69F00'; cblue='#0072B2'; cverm='#D55E00'; cgreen='#009E73'
ax.text(0,0.985,'Inference (per 10 s window, 2 s hop)',fontsize=8.5,fontweight='bold',va='top')
y=.73; h=.19
bx(.00,y,.15,h,'per-frame mean\nR, G, B\n30 Hz, flash on',OR,corange,7.2)
bx(.18,y,.23,h,'39 causal features\nbaseline-relative chain,\nsignal quality, respiratory',OR,corange,7.0)
bx(.44,y,.12,h,'impute,\nclip,\nstandardise\n(train stats)',GY,'#777',6.8)
bx(.59,y,.16,h,'student MLP\n3 seeds\nwidths 32/32/64\n2.4k/2.4k/6.9k params',BL,cblue,6.8,True)
bx(.78,y,.21,h,'low logit, SpO2 estimate,\nabstain logit\nanswer if mean\nsigmoid(abstain) >= 0.916',GN,cgreen,6.7)
for a,b in [(.15,.18),(.41,.44),(.56,.59),(.75,.78)]: ar(a,y+h/2,b,y+h/2)
ax.text(0,0.64,'Training only, inside every inner/outer person fold',fontsize=8.5,fontweight='bold',va='top')
y2=.30; h2=.25
bx(.00,y2,.17,h2,'clean training\nrecordings\n(five training people)',OR,corange,7.0)
bx(.20,y2,.22,h2,'physics-sampled distant-flash copies\nindependent random stream;\nno X1 effects',OR,corange,6.8)
bx(.45,y2,.20,h2,'fold-internal teachers\nchain: clean rows\nDC-colour LR:\ndegraded rows',GN,cgreen,6.8)
bx(.68,y2,.31,h2,'batch loss, normalised by composite class/row weights:\nclass-weighted BCE(label)\n+ lambda_kd T^2 class-weighted\nBCE(student/T, teacher/T)\n+ 0.3 row-weighted Huber(SpO2)\n+ 0.5 row-weighted BCE(abstain,\ndetached correctness)\npure KD omits the label term',RS,cverm,5.5)
ar(.17,y2+h2/2,.20,y2+h2/2); ar(.42,y2+h2/2,.45,y2+h2/2); ar(.65,y2+h2/2,.68,y2+h2/2,label=None)
ax.text(.555,.485,'soft targets',fontsize=6.4,color='#555',ha='center')

# gradient path
ax.plot([.835,.835,.67,.67],[y2,y2-.08,y2-.08,y-.015],color=cverm,ls='--',lw=1.0)
ax.add_patch(FancyArrowPatch((.67,y2-.08),(.67,y-.015),arrowstyle='-|>',mutation_scale=9,lw=1.0,color=cverm,shrinkA=0,shrinkB=0))
ax.text(.845,y2-.055,'gradients',fontsize=6.5,color=cverm,va='center')
ax.text(0,.17,'Nested selection: teacher set x lambda_kd {8,16,32,pure} x T {2,4}, then width H {16,32,64} x weight decay;\nepochs and abstain threshold tau by leave-one-inner-person-out validation. Exported weights are refit on all six people\nand are not the objects scored by the leave-one-person-out results.',fontsize=6.9,va='top',linespacing=1.35)
fig.tight_layout(pad=.35); fig.savefig(OUT/'fig_distill2_architecture.png',dpi=240); plt.close(fig)


# Combined primary-performance figure with unambiguous panel labels.
t=pd.read_csv(RES/'TABLE.csv'); t['level']=t['level'].astype(str)
def trow(model,level): return t[(t.model==model)&(t.level==level)].iloc[0]
c0=trow('chain_v1','0'); w0=trow('distill2','0')
d=pd.read_csv(RES/'scores'/'distill2__L0.csv')
fig=plt.figure(figsize=(7.0,3.1)); gs=fig.add_gridspec(1,3,width_ratios=[1.05,1.05,1.0],wspace=.38)
ax=fig.add_subplot(gs[0,0])
xs=[0,1]; vals=[c0.tm_bacc,w0.tm_bacc]; los=[c0.tm_lo,w0.tm_lo]; his=[c0.tm_hi,w0.tm_hi]
cols=['#9AA9BC','#2E6F9E']; ax.bar(xs,vals,color=cols,width=.62)
ax.errorbar(xs,vals,yerr=[np.array(vals)-los,np.array(his)-vals],fmt='none',ecolor='black',capsize=4,lw=1)
ax.axhline(.5,color='black',ls=':',lw=1); ax.text(1.42,.505,'chance',fontsize=6.8,va='bottom')
for x,v,lo,hi in zip(xs,vals,los,his): ax.text(x,hi+.018,f'{v:.3f}\n[{lo:.3f}, {hi:.3f}]',ha='center',fontsize=6.8)
ax.set_xticks(xs,['logistic chain v1\n(baseline)','PhotonDistill2\n(primary)'],fontsize=7.0); ax.set_ylim(.38,1.0); ax.set_ylabel('time-matched balanced accuracy',fontsize=7.3)
ax.tick_params(labelsize=6.8); ax.set_title('(a) clean-light TM',loc='left',fontsize=8.0)
ax.spines[['top','right']].set_visible(False)
ax=fig.add_subplot(gs[0,1])
# Reliability over forced-decision scores, only bins with at least 20 windows.
bins=np.linspace(0,1,11); inds=np.digitize(d.score,bins,right=True); pts=[]
for k in range(1,11):
 m=inds==k
 if m.sum()>=20: pts.append((d.score[m].mean(),d.y[m].mean(),m.sum()))
ax.plot([0,1],[0,1],ls=':',color='black',lw=1)
ax.plot([p[0] for p in pts],[p[1] for p in pts],marker='o',ms=3,lw=1.2,color='#2E6F9E')
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel('model score (bin mean)',fontsize=7.3); ax.set_ylabel('share low',fontsize=7.3)
ax.tick_params(labelsize=6.8); ax.set_title('(b) pooled reliability',loc='left',fontsize=8.0); ax.spines[['top','right']].set_visible(False)
ax=fig.add_subplot(gs[0,2])
y=d.y.to_numpy(); pr=d.pred.to_numpy(); cm=np.array([[((y==0)&(pr==0)).sum(),((y==0)&(pr==1)).sum()],[((y==1)&(pr==0)).sum(),((y==1)&(pr==1)).sum()]])
ax.imshow(cm/cm.sum(),cmap='Blues',vmin=0,vmax=.55)
for i in range(2):
 for j in range(2):
  ax.text(j,i,f'{cm[i,j]}\n({cm[i,j]/cm[i].sum():.2f})',ha='center',va='center',fontsize=7.2,color='white' if cm[i,j]/cm.sum()>.28 else 'black')
ax.set_xticks([0,1],['normal','low'],fontsize=7); ax.set_yticks([0,1],['normal','low'],fontsize=7)
ax.set_xlabel('forced decision',fontsize=7.3); ax.set_ylabel('reference',fontsize=7.3); ax.set_title('(c) forced confusion',loc='left',fontsize=8.0)
fig.tight_layout(pad=.45); fig.savefig(OUT/'fig_primary_performance.png',dpi=240); plt.close(fig)

print('wrote review figures')
