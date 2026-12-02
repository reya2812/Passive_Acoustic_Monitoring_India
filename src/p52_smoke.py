import sys; sys.path.insert(0,"src")
import numpy as np, torch, pandas as pd
import b59_sed_train as b
rng=np.random.default_rng(0)
x=torch.randn(4,64,501)*0.5; bg=np.random.randn(4,64,501).astype(np.float16)*0.5
y=b.robust_aug(x.clone(),bg,rng); print("aug ok", y.shape, torch.isfinite(y).all().item(), float((y-x).abs().mean()))
import b72_det_union as u
print(u.nms([(0,1,2),(0.1,1.1,1.5),(2,3,1)]))
G=pd.DataFrame({"window_id":["w1","w1","w2"],"t0":[0,2,1],"t1":[1,3,2],"file":["f","f","g"]})
print(u.evaluate({"w1":[(0,1,1),(4,4.5,1)],"w3":[(0,1,1)]},["w1","w2","w3"],G))
