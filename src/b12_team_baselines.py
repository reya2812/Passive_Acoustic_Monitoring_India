"""Baseline A vs Baseline B under the team protocol (START_HERE.md), plus Perch's own logits as a reference.

A  : linear head (one-vs-rest logistic regression) on frozen Perch 2.0 embeddings of real train windows.
B  : the same head, same hyperparameter search, same seed, trained on K = 2 fixed epochs of the train set
     with the team's mixing augmentation (IENWindows + MixConfig(p_mix=0.5)): cost option (b).
     Unmixed items are the real windows; mixed items were run through Perch in b11 (mode B).
     A is "the same 2 epochs with p_mix = 0", i.e. the real set twice; the loss is a weighted mean per
     class, so duplicating every example leaves the solution unchanged and A is fitted on one copy.
1a : Perch's own logits (max over the Perch label(s) mapped to each IEN species; 341 of 362 mappable).

Identical for A and B: features (same ONNX file, perch_normalize), standardisation (mean/sd of real
train embeddings), L2 grid and its selection rule (val cmAP), per-class thresholds (val, max F1),
evaluation windows (real only), metrics. Labels: the team's multi_hot of species boxes in the window.

Metrics per split (val / test / test_region):
  cmAP        mean over classes (with >= 1 positive in the split) of per-class average precision
  sample_mAP  label-ranking average precision over windows with >= 1 label
  AUROC       mean per-class ROC-AUC
  F1          per-class thresholds tuned on val; micro and macro
  seen/unseen cmAP: classes with / without a positive in the real train set
  per taxon, and slices by snr_bin, polyphony, overlap_type, cross_taxon: slice-AP keeps the slice's
  positives and every negative of the split; slice recall uses the val thresholds.
  Bootstrap over recordings (test, test_region): 95% CI for A, B and B - A cmAP.

Usage: python b12_team_baselines.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <out_dir>
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, label_ranking_average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from b04_baseline1 import fit_logreg, per_class_threshold  # noqa: E402


def thresholds(Sv, Yv, trained_on, fallback="zero"):
    """Per-class decision thresholds from val (max F1), with two guards (v2, 2026-11-13):
      * a class the head never saw a positive of (trained_on False) has a constant score, so it can
        never be detected: threshold = +inf (v1 tuned it on val ties and fired on every window);
      * a class with no val positive, or whose best val threshold fires on every val window,
        falls back to score 0 (probability 0.5 for the logistic heads). Perch logits are not calibrated to
        our classes, so for them (fallback='median') it is the median of the tuned thresholds, as in v1.
    """
    th = per_class_threshold(Sv, Yv)
    has_val = Yv.sum(0) > 0
    fires_all = (Sv >= th).all(0)
    ok = has_val & ~fires_all
    fb = (np.median(th[ok]) if ok.any() else 0.0) if fallback == "median" else 0.0
    th = np.where(ok, th, fb)
    return np.where(trained_on, th, np.inf)

L2_GRID = [0.1, 0.3, 1.0, 3.0]
EVAL_ONLY = False
SPLITS = ["train", "val", "test", "test_region"]
TAXA = ["Aves", "Amphibia", "Mammalia"]
N_BOOT = 500


# ------------------------------------------------------------------ data
def load_windows(repo: Path):
    sys.path.insert(0, str(repo))
    from pam.common import load_config
    from pam.augment import IENWindows, multi_hot
    cfg = load_config(str(repo / "config.yaml"))
    rows, Ys = [], []
    for split in SPLITS:
        ds = IENWindows(cfg, split, mix=None)
        W = ds.W.copy(); W["split"] = split; W["ds_idx"] = np.arange(len(W))
        Ys.append(np.stack([multi_hot(ds.boxes(w), ds.class_index, ds.n_classes) for w in W["window_id"]]).astype(np.int8))
        rows.append(W)
        vocab = pd.read_csv(repo / "data/processed/species_vocab.csv")
    W = pd.concat(rows, ignore_index=True)
    meta = pd.read_csv(repo / "data/processed/windows.csv", low_memory=False,
                       usecols=["window_id", "snr_bin", "polyphony", "overlap_type", "cross_taxon", "taxa", "min_snr_db"])
    W = W.drop(columns=[c for c in meta.columns if c != "window_id" and c in W.columns]).merge(meta, on="window_id", how="left")
    return W, np.concatenate(Ys), vocab


def load_A(feat: Path, W: pd.DataFrame, perch_cols):
    pos = pd.Series(np.arange(len(W)), index=W["window_id"])
    emb = np.full((len(W), 1536), np.nan, np.float32)
    lg = np.zeros((len(W), len(perch_cols)), np.float32)
    top = np.zeros(len(W), np.int32)
    for f in sorted(feat.glob("A_shard*_part*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        r = pos[z["ids"]].to_numpy()
        emb[r] = z["emb"]; L = z["logits"]; lg[r] = L[:, perch_cols]; top[r] = L.argmax(1)
    missing = np.isnan(emb[:, 0]).sum()
    assert missing == 0, f"{missing} windows have no mode-A features"
    return emb, lg, top


def load_B(feat: Path):
    metas, embs = [], []
    for f in sorted(feat.glob("B_shard*_part*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        metas += [json.loads(m) for m in z["meta"]]; embs.append(z["emb"])
    M = pd.DataFrame(metas); E = np.concatenate(embs).astype(np.float32)
    o = np.lexsort((M["idx"].to_numpy(), M["epoch"].to_numpy()))
    return M.iloc[o].reset_index(drop=True), E[o]


# ------------------------------------------------------------------ metrics
def _ap(y, s, w=None):
    return average_precision_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


def cmap(S, Y, cols=None, w=None):
    cols = range(Y.shape[1]) if cols is None else cols
    v = [_ap(Y[:, j], S[:, j], w) for j in cols if Y[:, j].sum() > 0]
    return float(np.nanmean(v)) if v else np.nan, len(v)


def evaluate(S, Y, th, Wm, taxon, seen):
    P = S >= th
    has = Y.sum(0) > 0
    pc = pd.DataFrame({"n_pos": Y.sum(0),
                       "ap": [_ap(Y[:, j], S[:, j]) if has[j] else np.nan for j in range(Y.shape[1])],
                       "auc": [roc_auc_score(Y[:, j], S[:, j]) if 0 < Y[:, j].sum() < len(Y) else np.nan
                               for j in range(Y.shape[1])],
                       "tp": (P & (Y == 1)).sum(0), "fp": (P & (Y == 0)).sum(0), "fn": (~P & (Y == 1)).sum(0),
                       "taxon": taxon, "seen": seen})
    pc["f1"] = np.where(pc.tp + pc.fp + pc.fn > 0, 2 * pc.tp / (2 * pc.tp + pc.fp + pc.fn).clip(lower=1), np.nan)
    tp, fp, fn = pc.tp.sum(), pc.fp.sum(), pc.fn.sum()
    lab = Y.sum(1) > 0
    r = dict(n_windows=int(len(Y)), n_classes=int(has.sum()),
             cmAP=float(pc.loc[has, "ap"].mean()), AUROC=float(pc.loc[has, "auc"].mean()),
             sample_mAP=float(label_ranking_average_precision_score(Y[lab], S[lab])) if lab.any() else np.nan,
             micro_F1=float(2 * tp / (2 * tp + fp + fn)), precision=float(tp / max(tp + fp, 1)),
             recall=float(tp / max(tp + fn, 1)), macro_F1=float(pc.loc[has, "f1"].mean()),
             cmAP_seen=float(pc.loc[has & seen, "ap"].mean()), n_seen=int((has & seen).sum()),
             cmAP_unseen=float(pc.loc[has & ~seen, "ap"].mean()) if (has & ~seen).any() else np.nan,
             n_unseen=int((has & ~seen).sum()),
             empty_windows_any_detection=float(P[~lab].any(1).mean()) if (~lab).any() else np.nan)
    for t in TAXA + ["other"]:
        m = has & ((taxon == t) if t != "other" else ~np.isin(taxon, TAXA))
        r[f"{t}_cmAP"] = float(pc.loc[m, "ap"].mean()) if m.any() else np.nan
        r[f"{t}_macroF1"] = float(pc.loc[m, "f1"].mean()) if m.any() else np.nan
        r[f"{t}_n"] = int(m.sum())
    single = Y.sum(1) == 1
    if single.any():
        tr = Y[single].argmax(1)
        rank = (S[single] > S[single, tr][:, None]).sum(1)
        r["top1_single"] = float((rank == 0).mean()); r["top5_single"] = float((rank < 5).mean())
    # slices: positives inside the slice vs all negatives of the split
    sl = {}
    poly = Wm["polyphony"].fillna(0).astype(int).clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
    for col, vals in [("snr_bin", Wm["snr_bin"]), ("polyphony", poly), ("overlap_type", Wm["overlap_type"]),
                      ("cross_taxon", Wm["cross_taxon"].astype(str))]:
        for v in sorted(vals.dropna().unique(), key=str):
            m = (vals == v).to_numpy()
            Yp = Y * m[:, None]                      # positives only inside the slice
            keep = (Y == 0) | (Yp == 1)              # drop positives outside the slice
            aps = [_ap(Yp[keep[:, j], j], S[keep[:, j], j]) for j in range(Y.shape[1]) if Yp[:, j].sum() > 0]
            npos = int(Yp.sum())
            sl[f"{col}={v}"] = dict(windows=int(m.sum()), positives=npos, classes=len(aps),
                                    cmAP=float(np.nanmean(aps)) if aps else np.nan,
                                    recall=float((P & (Yp == 1)).sum() / npos) if npos else np.nan)
    r["slices"] = sl
    return r, pc


def bootstrap(S_a, S_b, Y, files, rng):
    uf, inv = np.unique(files, return_inverse=True)
    out = []
    for _ in range(N_BOOT):
        cnt = np.bincount(rng.integers(len(uf), size=len(uf)), minlength=len(uf))
        w = cnt[inv].astype(float); m = w > 0
        cols = [j for j in range(Y.shape[1]) if (Y[m, j] * w[m]).sum() > 0]
        a, _ = cmap(S_a[m], Y[m], cols, w[m]); b, _ = cmap(S_b[m], Y[m], cols, w[m])
        out.append((a, b, b - a))
    o = np.array(out)
    q = lambda c: [float(np.nanpercentile(o[:, c], 2.5)), float(np.nanpercentile(o[:, c], 97.5))]
    return {"A_ci95": q(0), "B_ci95": q(1), "B_minus_A_ci95": q(2),
            "P(B>A)": float(np.mean(o[:, 2] > 0)), "n_boot": N_BOOT}


# ------------------------------------------------------------------ main
def tune_and_fit(name, X, Y, Xv, Yv, log):
    tune, fits, init = [], {}, None
    for l2 in sorted(L2_GRID, reverse=True):
        t0 = time.time()
        Wt, b, res = fit_logreg(X, Y, l2, init=init); init = res.x
        v, n = cmap(Xv @ Wt + b, Yv)
        tune.append(dict(l2=l2, val_cmAP=v, iters=int(res.nit), converged=bool(res.success),
                         minutes=round((time.time() - t0) / 60, 1)))
        fits[l2] = (Wt, b); log(f"{name} tune {tune[-1]}")
    best = max(tune, key=lambda t: t["val_cmAP"])["l2"]
    return fits[best], best, tune


def main(repo: Path, feat: Path, map_csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    W, Y, vocab = load_windows(repo)
    log(f"windows: {W.split.value_counts().to_dict()}")
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_of = [pidx.get(k, "") for k in vocab["species_key"]]
    perch_cols = sorted({int(i) for s in perch_of if s for i in s.split("|")})
    col_of = {c: j for j, c in enumerate(perch_cols)}
    emb, lg, top = load_A(feat, W, perch_cols)
    S1a = np.full((len(W), len(vocab)), np.nan, np.float32)
    for j, s in enumerate(perch_of):
        if s:
            S1a[:, j] = lg[:, [col_of[int(i)] for i in s.split("|")]].max(1)
    vocab_1a = np.array([bool(s) for s in perch_of])

    sp = {s: (W["split"] == s).to_numpy() for s in SPLITS}
    tr, va = sp["train"], sp["val"]
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    X = (emb - mu) / sd
    taxon = vocab["taxon_class"].to_numpy()
    seen = Y[tr].sum(0) > 0

    # ---- Baseline B training set: K epochs of IENWindows(p_mix=0.5)
    M, EB = load_B(feat)
    trW = W[tr].reset_index(drop=True)
    assert len(M) == 2 * len(trW), (len(M), len(trW))
    assert (M["window_id"].to_numpy() == trW["window_id"].to_numpy()[M["idx"].to_numpy()]).all()
    YB = np.zeros((len(M), len(vocab)), np.int8)
    for r, t in enumerate(M["target"]):
        YB[r, t] = 1
    real_rows = np.flatnonzero(tr)[M["idx"].to_numpy()]
    unm = ~M["mixed"].to_numpy()
    assert (YB[unm] == Y[real_rows[unm]]).all(), "unmixed targets must equal the real targets"
    XB = np.where(unm[:, None], X[real_rows], (EB - mu) / sd).astype(np.float32)
    mix_stats = {"items": int(len(M)), "mixed": int((~unm).sum()), "mixed_frac": float((~unm).mean()),
                 "labels_per_clip_A": float(Y[tr].sum(1).mean()), "labels_per_clip_B": float(YB.sum(1).mean()),
                 "clips_with_2plus_labels_A": float((Y[tr].sum(1) >= 2).mean()),
                 "clips_with_2plus_labels_B": float((YB.sum(1) >= 2).mean()),
                 "mixed_with_partner_call_kept": float((M.loc[~unm, "n_partner_calls_kept"] > 0).mean())}
    log(f"mixing: {mix_stats}")
    Mo = M.copy(); Mo["target"] = [";".join(vocab["species_name"].iloc[t].str.split(" \\(").str[0]) for t in M["target"]]
    Mo.to_csv(out / "B_mixture_metadata.csv", index=False)

    # ---- fit A and B with the identical procedure
    if EVAL_ONLY:
        h = np.load(out / "heads.npz"); prev = json.loads((out / "metrics.json").read_text())["protocol"]
        WA, bA, WB_, bB = h["WA"], h["bA"], h["WB"], h["bB"]
        l2A, l2B, tuneA, tuneB = float(h["l2A"]), float(h["l2B"]), prev["tune_A"], prev["tune_B"]
        assert np.allclose(h["mu"], mu) and np.allclose(h["sd"], sd)
        log("eval-only: reusing heads.npz (no refit)")
    else:
        (WA, bA), l2A, tuneA = tune_and_fit("A", X[tr], Y[tr], X[va], Y[va], log)
        (WB_, bB), l2B, tuneB = tune_and_fit("B", XB, YB, X[va], Y[va], log)
    S = {"A": X @ WA + bA, "B": X @ WB_ + bB, "Perch_logits": S1a}

    res = {"protocol": {
        "repo_commit": subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "perch_onnx_sha256": (feat / "MODEL_SHA256").read_text().strip(),
        "input_normalisation": "pam.common.perch_normalize (mean removed, peak 0.25), after mixing",
        "head": "one-vs-rest logistic regression (L-BFGS, joint), standardised embeddings, positives up-weighted per class",
        "threshold_rule": "v2: val max-F1; classes unseen in train never fire; no val positive or fires-on-all -> score 0 (heads) / median tuned threshold (Perch logits)",
        "l2_grid": L2_GRID, "l2_A": l2A, "l2_B": l2B, "tune_A": tuneA, "tune_B": tuneB,
        "B_cost_option": "(b): K=2 fixed epochs (epoch 0 and 1) of IENWindows(train, MixConfig(p_mix=0.5)), seed 1404",
        "mixing": mix_stats, "classes": int(len(vocab)), "perch_logit_classes": int(vocab_1a.sum()),
        "excluded": "113 ien_bg windows (IENWindows uses source ien_a only; their audio was not shared)",
        "code_sha256": {f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest()[:16]
                        for f in ["b11_extract_team.py", "b12_team_baselines.py", "b04_baseline1.py"]}}}

    tables = []
    rng = np.random.default_rng(1404)
    for name, Sx in S.items():
        cols = np.flatnonzero(vocab_1a) if name == "Perch_logits" else np.arange(len(vocab))
        th = (thresholds(Sx[va][:, cols], Y[va][:, cols], np.ones(len(cols), bool), fallback="median")
              if name == "Perch_logits" else thresholds(Sx[va][:, cols], Y[va][:, cols], seen[cols]))
        res[name] = {}
        for s in ["val", "test", "test_region"]:
            m = sp[s]
            r, pc = evaluate(Sx[m][:, cols], Y[m][:, cols], th, W[m].reset_index(drop=True), taxon[cols], seen[cols])
            res[name][s] = r
            pc.insert(0, "species", vocab["species_name"].iloc[cols].str.split(" \\(").str[0].values)
            pc.insert(1, "species_key", vocab["species_key"].iloc[cols].values)
            pc.insert(0, "split", s); pc.insert(0, "model", name)
            tables.append(pc)
        log(f"{name}: " + ", ".join(f"{s} cmAP {res[name][s]['cmAP']:.3f}" for s in ["val", "test", "test_region"]))
    # same-class comparison with Perch logits
    for name in ["A", "B"]:
        res[name + "_on_perch_classes"] = {s: cmap(S[name][sp[s]], Y[sp[s]], np.flatnonzero(vocab_1a))[0]
                                           for s in ["val", "test", "test_region"]}
    for s in ["test", "test_region"]:
        res[f"bootstrap_{s}"] = bootstrap(S["A"][sp[s]], S["B"][sp[s]], Y[sp[s]], W.loc[sp[s], "file"].to_numpy(), rng)
        log(f"bootstrap {s}: {res[f'bootstrap_{s}']}")

    pd.concat(tables).round(4).to_csv(out / "per_species.csv", index=False)
    np.savez_compressed(out / "scores.npz", **{k: v.astype(np.float16) for k, v in S.items()},
                        window_id=W["window_id"].to_numpy().astype(str), split=W["split"].to_numpy().astype(str))
    np.savez(out / "heads.npz", WA=WA, bA=bA, WB=WB_, bB=bB, mu=mu, sd=sd, l2A=l2A, l2B=l2B)
    W.assign(perch_top_idx=top).drop(columns=["cache_path"], errors="ignore").to_csv(out / "windows_eval.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    log("DONE")


if __name__ == "__main__":
    EVAL_ONLY = "--eval-only" in sys.argv
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
