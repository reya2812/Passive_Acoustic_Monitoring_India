"""Clean assets for the animated video: the Kerala test clip as a borderless
log-mel image, its call boxes (normalised 0..1) and a waveform envelope."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.argv=[""]; exec(open("make_mel_images.py").read().split("b=pd.read_csv")[0])
P=R+"preprocessing/data/processed/"
wb=pd.read_csv(P+"window_boxes.csv"); a=pd.read_csv(P+"boxes_a.csv")[["box_id","canonical_name"]]; name=dict(zip(a.box_id,a.canonical_name))
CN={"Orthotomus sutorius":"Common tailorbird","Cinnyris lotenius":"Loten's sunbird","Oriolus xanthornus":"Black-hooded oriole"}
wid="00011_kerala_20250810_608ea495_00025.000"; f,st=wid.rsplit("_",1)
x=load(f,float(st),5.0); M=logmel(x)
mlo,mhi=hz2mel(60),hz2mel(16000); toy=lambda hz:(hz2mel(np.clip(hz,60,16000))-mlo)/(mhi-mlo)
fig=plt.figure(figsize=(15,5),dpi=100); ax=fig.add_axes([0,0,1,1]); ax.axis("off")
ax.imshow(M,origin="lower",aspect="auto",cmap=CM,vmin=np.percentile(M,40),vmax=M.max())
fig.savefig("img/v_clip_mel.png"); plt.close(fig)
boxes=[]
for _,r in wb[wb.window_id==wid].iterrows():
    boxes.append(dict(name=CN.get(name.get(r.box_id),name.get(r.box_id)),t0=r.t0/5,t1=r.t1/5,y0=float(toy(r.f0)),y1=float(toy(r.f1))))
n=400; seg=np.array_split(x,n); env=[[float(s.min()),float(s.max())] for s in seg]; m=max(abs(v) for e in env for v in e)
env=[[round(lo/m,3),round(hi/m,3)] for lo,hi in env]
json.dump(dict(clip=wid,boxes=boxes,env=env),open("img/v_clip.json","w"))
print(len(boxes),[ (b["name"],round(b["t0"],2),round(b["t1"],2)) for b in boxes])
