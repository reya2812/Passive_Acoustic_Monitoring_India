"""Post hoc: Perch-alone measurements by slice on test (P341). No fitting except b64 calibrate (Platt on val + global threshold)."""
import sys, json, numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"src"))
import b64_fitlib as L, b18_calibration as b18, b12_team_baselines as b12
B=L.Base(R/"preprocessing", R/"results/team_baselines", R/"results/learned_fusion")
S=B.P; cols=np.flatnonzero(B.has_p); W=B.W
# calibrate exactly as b64 (re-done to keep decisions)
va=np.flatnonzero(B.sp["val"]); Sv,Yv=np.nan_to_num(S[va],nan=-30.0),B.Y[va]
grp=np.full(S.shape[1],-1); gmap={t:i for i,t in enumerate(L.TAXA4)}; grp[cols]=[gmap[t] for t in B.tax4[cols]]
uf=np.unique(B.files[va]); rng=np.random.default_rng(L.SEED); fo=dict(zip(uf,rng.permutation(len(uf))%2)); fold=np.array([fo[f] for f in B.files[va]])
cvl={}
for lam in [0.1,1.0,10.0]:
    oof=np.zeros_like(Sv)
    for k in (0,1):
        al,b=b18.fit_platt(Sv[fold!=k],Yv[fold!=k],grp,lam); oof[fold==k]=b18.apply(Sv[fold==k],al,b)
    cvl[lam]=float(b18._nll(oof[:,cols],Yv[:,cols]).mean())
lam=min(cvl,key=cvl.get); al,b=b18.fit_platt(Sv,Yv,grp,lam); pth=b18.global_threshold(b18.apply(Sv,al,b),Yv,cols); zt=np.log(pth/(1-pth))
out={}
def prf(m,cc=cols):
    Z=b18.apply(np.nan_to_num(S[m],nan=-30.0),al,b)[:,cc]; Y=B.Y[m][:,cc]==1; D=Z>=zt
    tp=(D&Y).sum(); fp=(D&~Y).sum(); fn=(~D&Y).sum()
    return dict(n=int(m.sum()),pos=int(Y.sum()),P=tp/max(tp+fp,1),R=tp/max(tp+fn,1),F1=2*tp/max(2*tp+fp+fn,1))
for sp in ["test","test_region"]:
    m=B.sp[sp]; d=prf(m); d["cmAP"]=L.cm(B,S,sp,cols); empty=B.Y[m].sum(1)==0
    Z=b18.apply(np.nan_to_num(S[m],nan=-30.0),al,b)[:,cols]; d["empty_FA"]=float((Z>=zt)[empty].any(1).mean()); out[sp]=d
    for ot in ["none","time_only","time_freq","same_class_only"]:
        mm=m&(W.overlap_type==ot).to_numpy(); out[f"{sp}/ov/{ot}"]=prf(mm)
    for t in ["Aves","Amphibia","Mammalia"]:
        cc=cols[B.tax4[cols]==t]; e=prf(m,cc); e["cmAP"]=L.cm(B,S,sp,cc); e["n_sp"]=int((B.Y[m][:,cc].sum(0)>0).sum()); out[f"{sp}/tax/{t}"]=e
    for sb in sorted(W.snr_bin.dropna().unique()):
        mm=m&(W.snr_bin==sb).to_numpy(); out[f"{sp}/snr/{sb}"]=prf(mm)
    ntr=B.Y[B.sp["train"]].sum(0)
    for nm,cc in [("rare<20",cols[ntr[cols]<20]),("common>=20",cols[ntr[cols]>=20])]:
        e=prf(m,cc); e["cmAP"]=L.cm(B,S,sp,cc); e["n_sp"]=int((B.Y[m][:,cc].sum(0)>0).sum()); out[f"{sp}/train/{nm}"]=e
    for k in [1,2,3]:
        mm=m&((B.Y[:,cols].sum(1)==k) if k<3 else (B.Y[:,cols].sum(1)>=3)); out[f"{sp}/nspecies/{k}"]=prf(mm)
out["pth"]=float(pth)
print(json.dumps(out,indent=1,default=float))
