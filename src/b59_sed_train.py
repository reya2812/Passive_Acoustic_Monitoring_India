"""Doc 42 stage 2: train the time-only call detector (CRNN, frame-wise BCE) and save frame scores.

--train det      -> model Ta (det half of train)
--train det,fit  -> model Tb (all train)
Empty training windows sub-sampled to at most the number of windows with calls (seed 1404, fixed once).
Checkpoint = best val frame AP; patience 8; max 40 epochs. Training augmentation: random roll in time (labels
rolled too), 2 frequency masks (<= 8 bands), 2 time masks (<= 20 frames, labels kept).
Saves best.pt, log.csv and P_{group}.npy (frame probabilities, float16) for fit / val / test / test_region.

--robust (doc 52 test B) adds, per training window: background mixing with an EMPTY window from a DIFFERENT
recording (p 0.7, background level -15..0 dB relative, log-domain sum so labels stay valid), random gain on the
whole window (x * U(0.7, 1.3), i.e. contrast change after median removal), and a band shift of -3..+3 mel bands
(p 0.5). Checkpointing and everything else unchanged.

Usage: python b59_sed_train.py <feat_dir> <out_dir> --train det|det,fit [--robust]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

SEED = 1404


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        L, c0 = [], 1
        for c in (32, 64, 128, 128):
            L += [nn.Conv2d(c0, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1),
                  nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d((2, 1)), nn.Dropout(0.1)]
            c0 = c
        self.cnn = nn.Sequential(*L)
        self.gru = nn.GRU(128 * 4, 128, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256, 1)

    def forward(self, x):                         # x [B, 64, T]
        h = self.cnn(x[:, None])                  # [B, 128, 4, T]
        h = h.flatten(1, 2).transpose(1, 2)       # [B, T, 512]
        return self.fc(self.gru(h)[0])[..., 0]    # [B, T]


def augment(x, y, rng):
    B, F, T = x.shape
    for i in range(B):
        s = int(rng.integers(T)); x[i] = torch.roll(x[i], s, -1); y[i] = torch.roll(y[i], s, -1)
        for _ in range(2):
            f = int(rng.integers(0, 9)); f0 = int(rng.integers(0, F - f + 1)); x[i, f0:f0 + f] = 0
            t = int(rng.integers(0, 21)); t0 = int(rng.integers(0, T - t + 1)); x[i, :, t0:t0 + t] = 0
    return x, y


def robust_aug(x, bg, rng):
    """x [B, F, T] float tensor (units of 10 dB, median-removed); bg: array of empty windows from other recordings."""
    B = x.shape[0]
    for i in range(B):
        if rng.random() < 0.7:
            b = torch.from_numpy(bg[i].astype(np.float32)); d = float(rng.uniform(-1.5, 0.0))
            x[i] = torch.log10(10 ** x[i] + 10 ** (b + d))
        x[i] = x[i] * float(rng.uniform(0.7, 1.3))
        if rng.random() < 0.5:
            k = int(rng.integers(-3, 4))
            if k:
                x[i] = torch.roll(x[i], k, 0)
                if k > 0: x[i, :k] = x[i, k:k + 1]
                else: x[i, k:] = x[i, k - 1:k]
    return x


@torch.no_grad()
def predict(m, X, dev, bs=256):
    m.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(m(torch.from_numpy(X[i:i + bs].astype(np.float32)).to(dev))).cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat"); ap.add_argument("out"); ap.add_argument("--train", default="det")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--robust", action="store_true")
    a = ap.parse_args()
    fd, out = Path(a.feat), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pandas as pd
    Xs, Ys, Rs, BG, BGr = [], [], [], [], []
    for g in a.train.split(","):
        X, Y = np.load(fd / f"X_{g}.npy"), np.load(fd / f"Y_{g}.npy")
        rec = pd.read_csv(fd / f"ids_{g}.csv").window_id.str.rsplit("_", n=1).str[0].to_numpy()
        has = Y.max(1) > 0
        emp = np.flatnonzero(~has); keep = np.concatenate([np.flatnonzero(has), rng.permutation(emp)[:has.sum()]])
        Xs.append(X[keep]); Ys.append(Y[keep]); Rs.append(rec[keep])
        if a.robust:
            bi = rng.permutation(emp)[:20000]; BG.append(X[bi]); BGr.append(rec[bi])
        print(f"train group {g}: {has.sum()} with calls + {min(len(emp), has.sum())} empty", flush=True)
    Xtr, Ytr, Rtr = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Rs)
    if a.robust:
        BG, BGr = np.concatenate(BG), np.concatenate(BGr)
        print(f"robust: {len(BG)} empty background windows", flush=True)
    Xv, Yv = np.load(fd / "X_val.npy"), np.load(fd / "Y_val.npy")
    m = CRNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.BCEWithLogitsLoss()
    best, bad, log = -1.0, 0, open(out / "log.csv", "w")
    log.write("epoch,train_loss,val_frame_ap,sec\n")
    for ep in range(a.epochs):
        m.train(); t0 = time.time(); perm = rng.permutation(len(Xtr)); tl = 0.0
        for i in range(0, len(perm), a.bs):
            j = perm[i:i + a.bs]
            x = torch.from_numpy(Xtr[j].astype(np.float32)); y = torch.from_numpy(Ytr[j].astype(np.float32))
            if a.robust:
                bi = rng.integers(0, len(BG), len(j))
                for r in range(3):                      # redraw backgrounds from the same recording
                    same = BGr[bi] == Rtr[j]
                    if not same.any(): break
                    bi[same] = rng.integers(0, len(BG), same.sum())
                x = robust_aug(x, BG[bi], rng)
            x, y = augment(x, y, rng)
            x, y = x.to(dev), y.to(dev)
            loss = lossf(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(j)
        sched.step()
        Pv = predict(m, Xv, dev)
        ap_ = average_precision_score(Yv.ravel(), Pv.astype(np.float32).ravel())
        log.write(f"{ep},{tl / len(perm):.4f},{ap_:.4f},{time.time() - t0:.0f}\n"); log.flush()
        print(f"epoch {ep}: train loss {tl / len(perm):.4f}  val frame AP {ap_:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if ap_ > best:
            best, bad = ap_, 0; torch.save(m.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True); break
    m.load_state_dict(torch.load(out / "best.pt"))
    print(f"best val frame AP {best:.4f}", flush=True)
    for g in ["fit", "val", "test", "test_region"]:
        np.save(out / f"P_{g}.npy", predict(m, np.load(fd / f"X_{g}.npy"), dev))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
