import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.argv=[""]; exec(open("make_mel_images.py").read().split("b=pd.read_csv")[0])
P=R+"preprocessing/data/processed/"
wb=pd.read_csv(P+"window_boxes.csv"); a=pd.read_csv(P+"boxes_a.csv")[["box_id","canonical_name"]]; name=dict(zip(a.box_id,a.canonical_name))
CN={"Orthotomus sutorius":"Common tailorbird","Cinnyris lotenius":"Loten's sunbird","Oriolus xanthornus":"Black-hooded oriole"}
wid="00011_kerala_20250810_608ea495_00025.000"; f,st=wid.rsplit("_",1)
x=load(f,float(st),5.0); M=logmel(x)
mlo,mhi=hz2mel(60),hz2mel(16000); toy=lambda hz:(hz2mel(np.clip(hz,60,16000))-mlo)/(mhi-mlo)*128
fig,ax=plt.subplots(figsize=(12,4.4),dpi=160)
ax.imshow(M,origin="lower",aspect="auto",cmap=CM,vmin=np.percentile(M,40),vmax=M.max(),extent=[0,5,0,128])
cols=["#1F6C9F","#9F2F2D","#346538","#956400"]; seen={}
for _,r in wb[wb.window_id==wid].iterrows():
    n=CN.get(name.get(r.box_id),name.get(r.box_id)); c=seen.setdefault(n,cols[len(seen)%4])
    ax.add_patch(Rectangle((r.t0,toy(r.f0)),r.t1-r.t0,toy(r.f1)-toy(r.f0),fill=False,ec=c,lw=2.6))
for n,c in seen.items(): ax.plot([],[],color=c,lw=3,label=n)
kt=[0.25,0.5,1,2,4,8,16]; ax.set_yticks([toy(k*1000) for k in kt]); ax.set_yticklabels([f"{k:g}" for k in kt])
ax.set_xlim(0,5); ax.set_ylim(0,128)
ax.set_xlabel("time (s)",fontsize=14,color="#787774"); ax.set_ylabel("kHz (mel scale)",fontsize=14,color="#787774"); ax.tick_params(labelsize=12,colors="#787774")
ax.legend(loc="lower right",frameon=True,facecolor="white",edgecolor="none",framealpha=.85,fontsize=14)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(OUT+"overlap_clip_mel.png",facecolor="white"); print(list(seen), M.shape)
