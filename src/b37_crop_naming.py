"""Doc 23 (amended): oracle crop-naming pilot. Can frozen Perch + LF-1 name individual calls better than whole windows?

For each call-level box (birds = decision; mammals = reported) in test / test_region:
  W   cached LF-1 score of the 5 s grid window containing the box centre (baseline)
  V0  5 s centred on the box (inside the recording), nothing changed
  V2  PRIMARY: V0 with audio outside [t0-0.25, t1+0.25] turned down 20 dB
  V1  zero-padded crop (box +-0.25 s centred in 5 s of zeros)
  V3  crop repeated to fill 5 s
  V5  V2 band-passed to [f_low-200, f_high+200] Hz
  V6  mean of V2 and W scores (no inference)
Scores: Perch logits mapped to vocab (max over mapped classes, as the saved Perch_logits), head A on the embedding,
LF-1 weights (doc 17). Informative species only (seen in train or with a Perch class).
G1: single-species windows, boxes >= 0.5 s, top-1 over informative species, V2 - W >= -0.05, CI lo >= -0.10.
G2: windows with >= 2 labelled informative species, overlap_type == none: is the box's species the arg-max among
    the window's labelled species? V2 - W >= +0.10, CI lo > 0. Test + test_region pooled; bootstrap over recordings.

Usage: python b37_crop_naming.py <repo> <name_map.csv> <team_baselines_dir> <learned_fusion_dir> <call_level_csv> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

SR, WIN, MARGIN, ATT = 32000, 5.0, 0.25, 0.1
SEED, NB = 1404, 500
VARS = ["V0", "V2", "V1", "V3", "V5"]


def build_inputs(x, dur, b):
    c = 0.5 * (b.t0 + b.t1)
    a0, a1 = max(b.t0 - MARGIN, 0.0), min(b.t1 + MARGIN, dur)
    if a1 - a0 > WIN:                       # long boxes: central 5 s
        a0, a1 = c - WIN / 2, c + WIN / 2
    s = min(max(c - WIN / 2, 0.0), max(dur - WIN, 0.0))
    n = int(WIN * SR)
    w = x[int(round(s * SR)):int(round(s * SR)) + n]
    w = np.pad(w, (0, n - len(w)))
    tt = s + np.arange(n) / SR
    inside = (tt >= a0) & (tt <= a1)
    v2 = np.where(inside, w, w * ATT).astype(np.float32)
    seg = x[int(round(a0 * SR)):int(round(a1 * SR))]
    v1 = np.zeros(n, np.float32); st = (n - len(seg)) // 2; v1[st:st + len(seg)] = seg
    v3 = np.resize(seg, n).astype(np.float32) if len(seg) else np.zeros(n, np.float32)
    lo, hi = max(b.f_low - 200.0, 20.0), min(b.f_high + 200.0, SR / 2 - 100)
    if hi - lo > 100 and not (lo <= 20.0 and hi >= SR / 2 - 100):
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos") if lo > 20.0 else \
            butter(4, hi, btype="low", fs=SR, output="sos")
        v5 = sosfiltfilt(sos, v2).astype(np.float32)
    else:
        v5 = v2.copy()
    return {"V0": w.astype(np.float32), "V2": v2, "V1": v1, "V3": v3, "V5": v5}


def boot_diff(a, b, groups, rng):
    ug, inv = np.unique(groups, return_inverse=True)
    out = []
    for _ in range(NB):
        w = np.bincount(rng.integers(len(ug), size=len(ug)), minlength=len(ug))[inv].astype(float)
        out.append((w * (a - b)).sum() / w.sum())
    o = np.array(out)
    return [float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))], float((o > 0).mean())


def main(repo, map_csv, tdir, lfdir, calls_csv, out, splits=("test", "test_region"), primary="V2"):
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    sys.path.insert(0, str(repo))
    from pam.common import load_config, perch_normalize, load_mono_32k
    import onnxruntime as ort
    cfg = load_config(str(repo / "config.yaml"))
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(repo / cfg["paths"]["perch_onnx"]), so, providers=["CPUExecutionProvider"])

    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_of = [pidx.get(k, "") for k in vocab["species_key"]]
    hp = np.load(tdir / "heads.npz")
    prm = np.load(lfdir / "params.npz"); A1, fcols = prm["LF1"], prm["fcols"]
    zl = np.load(lfdir / "scores.npz"); LF = zl["LF1"].astype(np.float64)
    assert (zl["window_id"] == W["window_id"].to_numpy().astype(str)).all()
    zt = np.load(tdir / "scores.npz"); Pall = zt["Perch_logits"]
    tr = (W.split == "train").to_numpy()
    has_p = np.array([bool(s) for s in perch_of]); seen = Y[tr].sum(0) > 0
    inf = has_p | seen
    hocols = np.flatnonzero(~has_p & seen); pocols = np.flatnonzero(has_p & ~seen)

    def score(wav):
        e, l = sess.run(["embedding", "label"], {"inputs": perch_normalize(wav)[None]})
        e, l = e[0].astype(np.float64), l[0].astype(np.float64)
        P = np.full(len(vocab), np.nan)
        for j, s in enumerate(perch_of):
            if s:
                P[j] = max(l[int(i)] for i in s.split("|"))
        H = ((e - hp["mu"]) / hp["sd"]) @ hp["WA"] + hp["bA"]
        S = np.full(len(vocab), -1e9)
        S[fcols] = A1[0] * P[fcols] + A1[1] * H[fcols] + A1[2]
        S[pocols] = P[pocols]; S[hocols] = H[hocols]
        return S, P

    ev = W[W.split.isin(list(splits))].copy()
    ev["row"] = ev.index
    calls = pd.read_csv(calls_csv)
    calls = calls[calls.split.isin(list(splits)) & calls.taxon_class.isin(["Aves", "Mammalia"])].copy()
    k2j = {k: j for j, k in enumerate(vocab.species_key)}
    calls["j"] = calls.species_key.map(k2j)
    calls = calls[calls.j.notna()].copy(); calls["j"] = calls.j.astype(int)

    # sanity: our pipeline reproduces cached Perch logits on 3 grid windows
    from pam.common import cut_window
    for _, r in ev.sample(3, random_state=SEED).iterrows():
        x, _ = load_mono_32k(Path(r.cache_path))
        _, P = score(cut_window(x, SR, r.start_s, WIN))
        m = ~np.isnan(P)
        assert np.allclose(P[m], Pall[r.row][m], atol=0.05, rtol=0.02), "pipeline does not reproduce cached logits"
    log("sanity: cached Perch logits reproduced on 3 windows")

    rows, t0 = [], time.time()
    for f, cb in calls.groupby("recording_id"):
        wf = ev[ev.file == f]
        if wf.empty:
            continue
        x, _ = load_mono_32k(Path(wf.cache_path.iloc[0])); dur = len(x) / SR
        for b in cb.itertuples():
            c = 0.5 * (b.t0 + b.t1)
            g = wf[(wf.start_s <= c) & (wf.start_s + WIN > c)]
            if g.empty:
                continue
            wr = g.iloc[0]
            S = {"W": LF[wr.row]}
            for v, wav in build_inputs(x, dur, b).items():
                S[v] = score(wav)[0]
            S["V6"] = 0.5 * (S["V2"] + S["W"])
            lab = np.flatnonzero(Y[wr.row] & inf)
            rec = {"box_id": b.box_id, "recording": f, "split": b.split, "taxon": b.taxon_class, "j": b.j,
                   "dur": b.t1 - b.t0, "window_id": wr.window_id, "overlap_type": wr.overlap_type,
                   "n_lab_inf": len(lab), "species_inf": bool(inf[b.j])}
            ii = np.flatnonzero(inf)
            for v, s in S.items():
                rec[f"top1_{v}"] = bool(ii[np.argmax(s[ii])] == b.j)
                rec[f"disc_{v}"] = bool(lab[np.argmax(s[lab])] == b.j) if len(lab) >= 2 and b.j in lab else None
            rows.append(rec)
        if len(rows) and len(rows) % 200 < len(cb):
            log(f"{len(rows)} boxes, {(time.time() - t0) / 60:.1f} min")
    D = pd.DataFrame(rows); D.to_csv(out / "crops.csv", index=False)
    rng = np.random.default_rng(SEED)
    res = {"n_boxes": int(len(D)), "splits": list(splits), "primary": primary}

    def comp(sub, kind, a=primary, b="W"):
        if len(sub) == 0:
            return None
        A, B = sub[f"{kind}_{a}"].astype(float).to_numpy(), sub[f"{kind}_{b}"].astype(float).to_numpy()
        ci, p = boot_diff(A, B, sub.recording.to_numpy(), rng)
        return {"n": int(len(sub)), "recs": int(sub.recording.nunique()), a: float(A.mean()), b: float(B.mean()),
                "diff": float(A.mean() - B.mean()), "ci95": ci, "P>0": p}

    birds = D[(D.taxon == "Aves") & D.species_inf]
    g1 = birds[(birds.n_lab_inf == 1) & (birds.dur >= 0.5)]
    g2 = birds[(birds.n_lab_inf >= 2) & (birds.overlap_type == "none") & birds.disc_W.notna()]
    res["G1"] = comp(g1, "top1"); res["G2"] = comp(g2, "disc")
    res["G1_pass"] = bool(res["G1"]["diff"] >= -0.05 and res["G1"]["ci95"][0] >= -0.10)
    res["G2_pass"] = bool(res["G2"] and res["G2"]["diff"] >= 0.10 and res["G2"]["ci95"][0] > 0)
    res["decision"] = ("NO-GO" if not res["G1_pass"] else "GO" if res["G2_pass"] else "NARROW")
    rep = {}
    for v in [x for x in ["V0", "V1", "V2", "V3", "V5", "V6"] if x != primary]:
        rep[f"G1_{v}"] = comp(g1, "top1", v); rep[f"G2_{v}"] = comp(g2, "disc", v)
    rep["G2_V2_vs_V0"] = comp(g2, "disc", "V2", "V0")
    for ot in ["time_only", "time_freq"]:
        s2 = birds[(birds.n_lab_inf >= 2) & (birds.overlap_type == ot) & birds.disc_W.notna()]
        for v in sorted({primary, "V2", "V5", "V0"}):
            rep[f"disc_{ot}_{v}"] = comp(s2, "disc", v)
    s1 = birds[birds.n_lab_inf == 1]
    for nm_, lo, hi in [("<0.5s", 0, 0.5), ("0.5-1.5s", 0.5, 1.5), (">1.5s", 1.5, 1e9)]:
        rep[f"G1_dur{nm_}"] = comp(s1[(s1.dur >= lo) & (s1.dur < hi)], "top1")
    for sp in splits:
        rep[f"G1_{sp}"] = comp(g1[g1.split == sp], "top1"); rep[f"G2_{sp}"] = comp(g2[g2.split == sp], "disc")
    mam = D[(D.taxon == "Mammalia") & D.species_inf]
    rep["mammals_top1_all"] = comp(mam, "top1")
    res["reported"] = rep
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log(json.dumps({k: res[k] for k in ["n_boxes", "G1", "G2", "G1_pass", "G2_pass", "decision"]}, default=float))
    log("DONE")


if __name__ == "__main__":
    a = sys.argv
    main(*(Path(x) for x in a[1:7]), *( [tuple(a[7].split(","))] if len(a) > 7 else []), *([a[8]] if len(a) > 8 else []))
