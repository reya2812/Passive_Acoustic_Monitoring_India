import numpy as np, pandas as pd, soundfile as sf, matplotlib, json, sys, os
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/"; A=R+"data/team_export/audio/ien_a/"; OUT=R+"video_deck/img/"
SR=32000
def hz2mel(f): return 2595*np.log10(1+f/700)
def mel2hz(m): return 700*(10**(m/2595)-1)
def melfb(n=128,nfft=1024,lo=60,hi=16000):
    f=np.linspace(0,SR/2,nfft//2+1); m=np.linspace(hz2mel(lo),hz2mel(hi),n+2); h=mel2hz(m); fb=np.zeros((n,len(f)))
    for i in range(n):
        a,b,c=h[i],h[i+1],h[i+2]; fb[i]=np.clip(np.minimum((f-a)/(b-a),(c-f)/(c-b)),0,None)
    return fb
FB=melfb()
def logmel(x):  # Perch 2.0 front end: 20 ms Hann window, 10 ms hop, FFT 1024, 128 HTK mel 60 Hz-16 kHz, log floor 1e-5 x0.1
    win=np.hanning(640); n=(len(x)-640)//320+1
    fr=np.stack([x[i*320:i*320+640]*win for i in range(n)]); S=np.abs(np.fft.rfft(fr,1024))
    return 0.1*np.log(np.maximum(FB@S.T,1e-5))
CM=LinearSegmentedColormap.from_list("w",["#FBFBFA","#C9C5BC","#6E6A62","#2F3437","#111111"])
def load(f,t0,dur):
    t0=max(0,t0); x,sr=sf.read(A+f+".flac",start=int(t0*SR),frames=int(dur*SR)); x=x.mean(1) if x.ndim>1 else x
    return np.pad(x,(0,int(dur*SR)-len(x)))
def save(M,path,w,h,lo=None):
    lo=np.percentile(M,45) if lo is None else lo
    fig=plt.figure(figsize=(w,h),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis("off")
    ax.imshow(M,origin="lower",aspect="auto",cmap=CM,vmin=lo,vmax=M.max()); fig.savefig(path,facecolor="#FBFBFA"); plt.close(fig)
b=pd.read_csv(R+"preprocessing/data/processed/boxes_a.csv")
sp={"Trochalopteron lineatum":"streaked","Psilopogon viridis":"barbet","Pitta brachyura":"pitta","Raorchestes beddomii":"frog","Macaca mulatta":"macaque"}
rng=np.random.default_rng(0); info={}
for s,key in sp.items():
    bb=b[(b.canonical_name==s)&(b.t1-b.t0<2.2)&(b.t1-b.t0>0.3)]; bb=bb.sample(min(120,len(bb)),random_state=0); best=None
    for _,r in bb.iterrows():
        c=(r.t0+r.t1)/2; x=load(r.file,c-1.25,2.5); M=logmel(x)
        mb=hz2mel(np.array([60,16000])); mm=np.linspace(mb[0],mb[1],128); band=(mel2hz(mm)>=max(r.f0,60))&(mel2hz(mm)<=r.f1)
        a=int((r.t0-(c-1.25))*100); z=max(int((r.t1-(c-1.25))*100),a+1); inb=M[band][:,a:z]; out=np.concatenate([M[band][:,:max(a-5,1)],M[band][:,z+5:]],1)
        score=(inb.mean()-np.median(out)) if inb.size and out.size and band.sum()>=6 else -9
        if best is None or score>best[0]: best=(score,r,M)
    sc,r,M=best; save(M,OUT+f"mel_{key}.png",3.2,2.8); info[key]=dict(file=r.file,t0=float(r.t0),t1=float(r.t1),n=len(bb),score=float(sc)); print(key,info[key],flush=True)
# slide 4: the Kerala overlap clip, exact 5 s window, waveform + 128x500 log-mel
f="00011_kerala_20250810_608ea495"; x=load(f,25.0,5.0); M=logmel(x)[:,:500]; print("logmel shape",M.shape)
save(M,OUT+"logmel_input.png",4.6,2.4)
fig=plt.figure(figsize=(4.6,2.4),dpi=200); ax=fig.add_axes([0,0,1,1]); ax.axis("off"); t=np.arange(len(x))/SR
ax.plot(t,x/np.abs(x).max(),color="#2F3437",lw=0.35); ax.set_xlim(0,5); ax.set_ylim(-1.05,1.05); fig.savefig(OUT+"wave_input.png",facecolor="#FFFFFF"); plt.close(fig)
json.dump(info,open(OUT+"../mel_sources.json","w"),indent=1)
