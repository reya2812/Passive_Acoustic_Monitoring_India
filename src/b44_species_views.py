"""Doc 28: species-conditioned views (SC = time+frequency, SB = frequency only) for frozen Perch.

Profiles (train boxes only): species-level, frequency-annotated, f_high < 16 kHz, >= 5 boxes, species has a Perch class.
  band = [q10(f_low) - 200, q90(f_high) + 200] Hz, widened symmetrically to >= 1 kHz, clipped to [20, 15900];
  L = median box duration clipped to [0.5, 3.0] s.
Candidates: per window, top K=5 profiled species ranked by LF-1 per-species percentile of val scores (as CSR).
Localisation (SC): band-pass, 50 ms frame energy, moving average over L, centre at the max, segment = centre +- L/2,
  plus 0.25 s context each side, clipped to the window. View = -20 dB outside segment, then band-pass (as V5).
SB: the window band-passed to the species band.

Commands:
  l0     <out>                        L0 localisation gate on train windows (no Perch) + 40-crop figure
  s0     <out>                        S0 candidate coverage on val (no Perch)
  score  <out> --splits val --shard k/n [--threads 2] [--limit N]   Perch scores of SC/SB views (sharded, resumable)
Repo, learned-fusion dir and name map are fixed project paths below.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "preprocessing"
LFDIR = ROOT / "results/learned_fusion"
TDIR = ROOT / "results/team_baselines"
NAME_MAP = ROOT / "data/baselines/name_map/name_map.csv"
BOXES = ROOT / "data/derived/call_level/boxes_call_level.csv"
SR, N, WIN, K, SEED = 32000, 160000, 5.0, 5, 1404
CTX, ATT, FR = 0.25, 0.1, 0.05


# ---------------------------------------------------------------- data
def load_all():
    sys.path.insert(0, str(REPO))
    import b12_team_baselines as b12
    W, Y, vocab = b12.load_windows(REPO)
    wid = W["window_id"].to_numpy().astype(str)
    zl, zt = np.load(LFDIR / "scores.npz"), np.load(TDIR / "scores.npz")
    assert (zl["window_id"] == wid).all() and (zt["window_id"] == wid).all()
    LF = zl["LF1"].astype(np.float64)
    P = zt["Perch_logits"].astype(np.float64)
    sp = {s: (W.split == s).to_numpy() for s in b12.SPLITS}
    has_p = ~np.isnan(P).all(0); seen = Y[sp["train"]].sum(0) > 0
    return W, Y, vocab, LF, P, sp, has_p, seen


def profiles(vocab, has_p):
    b = pd.read_csv(BOXES)
    t = b[(b.split == "train") & b.is_species & b.freq_annotated & (b.f_high < 16000) & ~b.is_outer_bout]
    col = {int(k): j for j, k in enumerate(vocab["species_key"])}
    prof = {}
    for k, g in t.groupby("species_key"):
        j = col.get(int(k))
        if j is None or len(g) < 5 or not has_p[j]:
            continue
        lo, hi = g.f_low.quantile(0.10) - 200.0, g.f_high.quantile(0.90) + 200.0
        if hi - lo < 1000.0:
            c = 0.5 * (lo + hi); lo, hi = c - 500.0, c + 500.0
        lo, hi = max(lo, 20.0), min(hi, 15900.0)
        L = float(np.clip(g.duration_s.median(), 0.5, 3.0))
        prof[j] = (float(lo), float(hi), L)
    return prof


def species_boxes(vocab):
    b = pd.read_csv(BOXES)
    b = b[b.is_species & ~b.is_outer_bout]
    col = {int(k): j for j, k in enumerate(vocab["species_key"])}
    b = b.assign(col=[col.get(int(k), -1) if pd.notna(k) else -1 for k in b.species_key])
    return {key: g[["t0", "t1", "f_low", "f_high"]].to_numpy() for key, g in b[b.col >= 0].groupby(["recording_id", "col"])}


def percentiles(LF, ref_rows, rows, cols):
    """Per-species percentile of LF[rows] among LF[ref_rows] (same as CSR)."""
    out = np.zeros((len(rows), len(cols)))
    for k, j in enumerate(cols):
        s = np.sort(LF[ref_rows, j])
        out[:, k] = np.searchsorted(s, LF[rows, j], side="right") / len(s)
    return out


def candidates(LF, val_rows, rows, pcols):
    pc = percentiles(LF, val_rows, rows, pcols)
    o = np.argsort(-pc, axis=1, kind="stable")[:, :K]
    return pcols[o]                                            # [n, K] species columns


# ---------------------------------------------------------------- views
_SOS = {}


def _sos(lo, hi):
    key = (round(lo), round(hi))
    if key not in _SOS:
        _SOS[key] = butter(4, [lo, hi], btype="band", fs=SR, output="sos") if lo > 20.0 else \
            butter(4, hi, btype="low", fs=SR, output="sos")
    return _SOS[key]


def localise(wb, L):
    """wb: band-passed window. Returns (a0, a1) in seconds within the window."""
    hop = int(FR * SR)
    e = (wb[: len(wb) // hop * hop].reshape(-1, hop) ** 2).mean(1)
    m = max(1, int(round(L / FR)))
    sm = np.convolve(e, np.ones(m) / m, mode="same")
    c = (int(np.argmax(sm)) + 0.5) * FR
    return max(c - L / 2 - CTX, 0.0), min(c + L / 2 + CTX, WIN)


def views(w, prof_j):
    lo, hi, L = prof_j
    sos = _sos(lo, hi)
    wb = sosfiltfilt(sos, w)
    a0, a1 = localise(wb, L)
    tt = np.arange(len(w)) / SR
    v2 = np.where((tt >= a0) & (tt <= a1), w, w * ATT)
    sc = sosfiltfilt(sos, v2).astype(np.float32)
    return sc, wb.astype(np.float32), (a0, a1)


def load_window(cp, st, cache={}):
    from pam.common import load_mono_32k, cut_window
    if cache.get("cp") != cp:
        cache["cp"], cache["x"] = cp, load_mono_32k(Path(cp))[0]
    return cut_window(cache["x"], SR, st, WIN).astype(np.float64)


# ---------------------------------------------------------------- L0
def overlaps(a0, a1, bx):
    return bool(((bx[:, 0] < a1) & (bx[:, 1] > a0)).any())


def run_l0(out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab, LF, P, sp, has_p, seen = load_all()
    prof = profiles(vocab, has_p); pcols = np.array(sorted(prof))
    SB = species_boxes(vocab)
    tr = np.flatnonzero(sp["train"]); va = np.flatnonzero(sp["val"])
    C = candidates(LF, va, tr, pcols)
    inf = has_p | seen
    pairs = []
    for i, r in enumerate(tr):
        f, st = W.file.iat[r], W.start_s.iat[r]
        multi = Y[r, inf].sum() >= 2
        for j in C[i]:
            if Y[r, j] != 1:
                continue
            bx = SB.get((f, j))
            if bx is None:
                continue
            rel = bx[(bx[:, 0] < st + WIN) & (bx[:, 1] > st)] - np.array([st, st, 0, 0])
            if len(rel):
                pairs.append((r, j, multi, rel))
    rng = np.random.default_rng(SEED)
    allp = [p for p in pairs]; mp = [p for p in pairs if p[2]]
    samp_all = [allp[i] for i in rng.choice(len(allp), min(4000, len(allp)), replace=False)]
    samp_m = [mp[i] for i in rng.choice(len(mp), min(3000, len(mp)), replace=False)]
    print(f"L0 pairs: all {len(allp)} (sampled {len(samp_all)}), >=2 species {len(mp)} (sampled {len(samp_m)})", flush=True)
    tax = vocab["taxon_class"].to_numpy()

    def run(sample):
        rows = []
        for r, j, multi, rel in sorted(sample, key=lambda p: (W.cache_path.iat[p[0]], p[0])):
            w = load_window(W.cache_path.iat[r], W.start_s.iat[r])
            _, _, (a0, a1) = views(w, prof[j])
            seg = a1 - a0
            starts = rng.uniform(0, max(WIN - seg, 1e-6), 200)
            chance = np.mean([overlaps(s, s + seg, rel) for s in starts])
            rows.append(dict(row=int(r), col=int(j), taxon=tax[j], multi=bool(multi),
                             overlap_type=W.overlap_type.iat[r], hit=overlaps(a0, a1, rel), chance=float(chance),
                             a0=a0, a1=a1, seg=seg))
        return pd.DataFrame(rows)

    t0 = time.time()
    dA = run(samp_all); dM = run(samp_m)
    print(f"localised {len(dA) + len(dM)} pairs in {(time.time() - t0) / 60:.1f} min", flush=True)

    def summ(d):
        return {"n": int(len(d)), "hit": float(d.hit.mean()), "chance": float(d.chance.mean()),
                "hit_minus_chance": float(d.hit.mean() - d.chance.mean())}
    res = {"profiles": len(prof), "overall": summ(dA), "multi": summ(dM),
           "by_taxon_overall": {t: summ(g) for t, g in dA.groupby("taxon")},
           "by_taxon_multi": {t: summ(g) for t, g in dM.groupby("taxon")},
           "by_overlap_type_multi": {t: summ(g) for t, g in dM.groupby("overlap_type")}}
    ok = lambda s: s["hit"] >= 0.50 and s["hit_minus_chance"] >= 0.15
    res["PASS"] = bool(ok(res["overall"]) and ok(res["multi"]))
    (out / "l0.json").write_text(json.dumps(res, indent=2))
    dA.assign(sample="overall").to_csv(out / "l0_pairs.csv", index=False)
    dM.assign(sample="multi").to_csv(out / "l0_pairs.csv", mode="a", header=False, index=False)
    print(json.dumps({k: res[k] for k in ["profiles", "overall", "multi", "PASS"]}, indent=1))
    figure(W, vocab, prof, SB, dA, dM, out)


def figure(W, vocab, prof, SB, dA, dM, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    rng = np.random.default_rng(SEED)
    picks = []
    for t in ["Aves", "Amphibia", "Mammalia"]:
        for d, n in [(dA[~dA.multi], 7), (dM, 7)]:
            g = d[d.taxon == t]
            if len(g):
                picks.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    sel = pd.concat(picks).head(40)
    nc = 5; nr = int(np.ceil(len(sel) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4 * nc, 2.6 * nr))
    names = vocab["species_name"].to_numpy()
    for ax, p in zip(axs.ravel(), sel.itertuples()):
        w = load_window(W.cache_path.iat[p.row], W.start_s.iat[p.row])
        f, t, S = spectrogram(w, SR, nperseg=512, noverlap=384)
        ax.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="Greys", rasterized=True)
        lo, hi, _ = prof[p.col]
        ax.axhspan(lo / 1000, hi / 1000, color="#1F6C9F", alpha=0.10)
        ax.axvspan(p.a0, p.a1, color="#B5651D", alpha=0.25)
        st = W.start_s.iat[p.row]
        for b in SB[(W.file.iat[p.row], p.col)]:
            if b[0] < st + WIN and b[1] > st:
                ax.add_patch(plt.Rectangle((b[0] - st, b[2] / 1000), b[1] - b[0], (b[3] - b[2]) / 1000,
                                           fill=False, ec="#1F6C9F", lw=1.2))
        nm = " ".join(str(names[p.col]).split()[:2])
        ax.set_title(f"{nm} | {'2+ spp' if p.multi else '1 sp'} | {'HIT' if p.hit else 'miss'}", fontsize=8)
        ax.set_ylim(0, 16); ax.set_xlim(0, WIN); ax.tick_params(labelsize=6)
    for ax in axs.ravel()[len(sel):]:
        ax.axis("off")
    fig.suptitle("L0: automatic segment (orange) vs annotated boxes of the candidate species (blue outline); "
                 "species band shaded blue. Train windows.", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(out / "l0_crops.png", dpi=110); plt.close(fig)
    print("figure:", out / "l0_crops.png")


# ---------------------------------------------------------------- S0
def run_s0(out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab, LF, P, sp, has_p, seen = load_all()
    prof = profiles(vocab, has_p); pcols = np.array(sorted(prof))
    inf = has_p | seen; icol = np.flatnonzero(inf)
    va = np.flatnonzero(sp["val"])
    multi = va[Y[va][:, icol].sum(1) >= 2]
    pct_all = percentiles(LF, va, multi, icol)
    C = candidates(LF, va, multi, pcols)
    tax = vocab["taxon_class"].to_numpy(); rows = []
    for i, r in enumerate(multi):
        lab = np.flatnonzero(Y[r, icol]); top = np.argsort(-pct_all[i], kind="stable")[:len(lab)]
        for k in lab:
            j = icol[k]
            if k in top:
                continue
            rows.append(dict(row=int(r), col=int(j), taxon=tax[j], overlap_type=W.overlap_type.iat[r],
                             profiled=j in prof, reach=bool(j in set(C[i]))))
    d = pd.DataFrame(rows)

    def summ(g):
        return {"missed": int(len(g)), "profiled": float(g.profiled.mean()), "reach_top5": float(g.reach.mean())}
    res = {"val_multi_windows": int(len(multi)), "overall": summ(d),
           "by_taxon": {t: summ(g) for t, g in d.groupby("taxon")},
           "by_overlap_type": {t: summ(g) for t, g in d.groupby("overlap_type")}}
    res["PASS"] = bool(res["overall"]["reach_top5"] >= 0.40)
    (out / "s0.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- score
def run_score(out, splits, shard, threads, limit):
    out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    from pam.common import load_config, perch_normalize
    W, Y, vocab, LF, P, sp, has_p, seen = load_all()
    prof = profiles(vocab, has_p); pcols = np.array(sorted(prof))
    cfg = load_config(str(REPO / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(REPO / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])
    nm = pd.read_csv(NAME_MAP, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    groups = [[int(i) for i in pidx.get(k, "").split("|") if i] for k in vocab["species_key"]]
    rows = np.flatnonzero(np.isin(W.split.to_numpy(), splits))
    C = candidates(LF, np.flatnonzero(sp["val"]), rows, pcols)
    k, n = map(int, shard.split("/"))
    files = sorted(W.cache_path.iloc[rows].unique())[k::n]
    m = np.isin(W.cache_path.iloc[rows].to_numpy(), files)
    rows, C = rows[m], C[m]
    if limit:
        rows, C = rows[:limit], C[:limit]
    tag = "_".join(splits)
    done = set()
    for f in out.glob(f"{tag}_shard{k}_part*.npz"):
        done.update(np.load(f)["ids"].tolist())
    part = len(list(out.glob(f"{tag}_shard{k}_part*.npz")))
    buf = {"ids": [], "cand": [], "SC": [], "SB": [], "seg": []}

    def flush():
        nonlocal part
        if buf["ids"]:
            np.savez(out / f"{tag}_shard{k}_part{part:04d}.npz", ids=np.array(buf["ids"]), cand=np.array(buf["cand"]),
                     SC=np.array(buf["SC"], np.float32), SB=np.array(buf["SB"], np.float32),
                     seg=np.array(buf["seg"], np.float32))
            part += 1
            for v in buf.values():
                v.clear()
    wid = W.window_id.to_numpy().astype(str)
    order = np.argsort(W.cache_path.iloc[rows].to_numpy(), kind="stable")
    t0, cnt = time.time(), 0
    todo = sum(wid[r] not in done for r in rows)
    for i in order:
        r = rows[i]
        if wid[r] in done:
            continue
        w = load_window(W.cache_path.iat[r], W.start_s.iat[r])
        X, segs = [], []
        for j in C[i]:
            sc, sb, sg = views(w, prof[j])
            X += [perch_normalize(sc), perch_normalize(sb)]; segs.append(sg)
        L = sess.run(["label"], {"inputs": np.stack(X).astype(np.float32)})[0]
        buf["ids"].append(wid[r]); buf["cand"].append(C[i])
        buf["SC"].append([L[2 * q, groups[j]].max() for q, j in enumerate(C[i])])
        buf["SB"].append([L[2 * q + 1, groups[j]].max() for q, j in enumerate(C[i])])
        buf["seg"].append(segs)
        cnt += 1
        if len(buf["ids"]) >= 250:
            flush()
            el = time.time() - t0
            print(f"[{tag} {k}/{n}] {cnt}/{todo} windows, {el / 60:.1f} min, eta {el / cnt * (todo - cnt) / 60:.0f} min",
                  flush=True)
    flush()
    el = time.time() - t0
    print(f"[{tag} {k}/{n}] DONE {cnt} windows in {el:.1f}s ({el / max(cnt, 1):.2f} s/window)", flush=True)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("out")
    ap.add_argument("--splits", default="val"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=2); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    o = Path(a.out)
    if a.cmd == "l0":
        run_l0(o)
    elif a.cmd == "fig":
        W, Y, vocab, LF, P, sp, has_p, seen = load_all()
        d = pd.read_csv(o / "l0_pairs.csv")
        figure(W, vocab, profiles(vocab, has_p), species_boxes(vocab), d[d["sample"] == "overall"], d[d["sample"] == "multi"], o)
    elif a.cmd == "s0":
        run_s0(o)
    elif a.cmd == "score":
        run_score(o, a.splits.split(","), a.shard, a.threads, a.limit)
