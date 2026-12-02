"""Baseline 1: frozen Perch 2.0 on the original (non-augmented) IEN Type A data.

1a  Perch's own classifier: the score of IEN class c in a window is the max
    Perch logit over the Perch label(s) c maps to (name_map.csv).
1b  Logistic regression on the frozen 1536-d embeddings, one-vs-rest. All
    classes are fitted jointly with L-BFGS (the loss separates per class, so this
    equals independent per-class logistic regressions). Positives are up-weighted
    per class to balance them with negatives. L2 strength chosen on val macro-AP.

Evaluation (identical for both; Baseline 2 reuses evaluate()):
  * labels: window x class from window_labels.csv. 'pos' = 1, 'amb' = ignored,
    everything else = 0 (Type A labels are not exhaustive, so false positives
    are over-counted).
  * vocabulary: species-level classes. 1b needs >= MIN_TRAIN_POS positive train
    windows; 1a needs a Perch label. Results are also given on the classes
    both can score ("shared"), which is the fair 1a-vs-1b comparison.
  * threshold-free: per-class average precision (AP) and ROC-AUC, macro-averaged
    over classes with >= 1 positive in the split.
  * F1: one threshold per class, tuned on val (max F1); classes without val
    positives get the median tuned threshold. Micro-F1 over all (window, class)
    pairs, and macro-F1 over classes.
  * per taxon (Aves / Amphibia / Insecta / Mammalia), and per window subset:
    single (1 positive class), overlap (>= 2), empty (0: false-positive rate).
  * top-1 / top-5 accuracy on single-class windows, ranking within the vocabulary.
  * test and test_region (held-out state) are reported separately.

Usage: python b04_baseline1.py <windows_dir> <features_dir> <name_map.csv> <out_dir>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, roc_auc_score

MIN_TRAIN_POS = 5
L2_GRID = [1e-2, 1e-1, 0.3, 1.0, 3.0]  # earlier runs: val macro-AP 0.475 (1e-4), 0.511 (1e-3)
TAXA = ["Aves", "Amphibia", "Insecta", "Mammalia"]


# ---------------------------------------------------------------- data
def load(win_dir: Path, feat_dir: Path, name_map: pd.DataFrame):
    win = pd.read_csv(win_dir / "windows.csv")
    lab = pd.read_csv(win_dir / "window_labels.csv")
    mapped = name_map[name_map["perch_idx"].notna() & (name_map["perch_idx"].astype(str) != "")]
    perch_cols = sorted({int(i) for s in mapped["perch_idx"].astype(str) for i in s.split("|")})
    col_of = {p: j for j, p in enumerate(perch_cols)}

    emb = np.zeros((len(win), 1536), np.float32)
    lg = np.zeros((len(win), len(perch_cols)), np.float32)
    top_idx = np.zeros(len(win), np.int32); top_val = np.zeros(len(win), np.float32)
    win = win.reset_index(drop=True)
    for rid, g in win.groupby("recording_id", sort=False):
        z = np.load(feat_dir / f"{rid}.npz")
        rows = g.index.to_numpy()[np.argsort(g["win_idx"].to_numpy())]
        assert len(rows) == z["emb"].shape[0], rid
        emb[rows] = z["emb"]
        L = z["logits"]
        lg[rows] = L[:, perch_cols]
        top_idx[rows] = L.argmax(1); top_val[rows] = L.max(1)
    win["perch_top_idx"] = top_idx; win["perch_top_logit"] = top_val
    return win, lab, emb, lg, col_of


def label_matrix(win, lab, classes):
    """Y[w, c] = 1 pos, 0 neg, -1 ambiguous."""
    Y = np.zeros((len(win), len(classes)), np.int8)
    wi = pd.Series(np.arange(len(win)), index=win["window_id"])
    ci = pd.Series(np.arange(len(classes)), index=classes)
    l = lab[lab["class_key"].isin(classes)]
    Y[wi[l["window_id"]].to_numpy(), ci[l["class_key"]].to_numpy()] = np.where(l["status"] == "pos", 1, -1)
    return Y


# ---------------------------------------------------------------- 1b model
def fit_logreg(X, Y, l2, init=None, maxiter=500):
    """Joint one-vs-rest logistic regression with per-class positive weights."""
    n, d = X.shape; k = Y.shape[1]
    M = (Y >= 0).astype(np.float32)                       # ignore ambiguous
    T = (Y == 1).astype(np.float32)
    npos = (T * M).sum(0); nneg = ((1 - T) * M).sum(0)
    pw = np.where(npos > 0, nneg / np.maximum(npos, 1), 1.0).astype(np.float32)
    Wt = M * np.where(T == 1, pw, 1.0)                    # sample weights
    Wt /= Wt.sum(0, keepdims=True)

    def f(theta):
        # compute in float32 (X is float32; a float64 W would upcast X every call)
        W = theta[: d * k].reshape(d, k).astype(np.float32); b = theta[d * k:].astype(np.float32)
        Z = X @ W + b
        # weighted BCE with logits, stable
        loss = (Wt * (np.logaddexp(0, Z) - T * Z)).sum(dtype=np.float64) + 0.5 * l2 * (W.astype(np.float64) ** 2).sum()
        G = Wt * (0.5 * (1 + np.tanh(0.5 * Z)) - T)
        gW = X.T @ G + l2 * W; gb = G.sum(0)
        return float(loss), np.concatenate([gW.ravel(), gb]).astype(np.float64)

    th0 = np.zeros(d * k + k) if init is None else init
    r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x[: d * k].reshape(d, k).astype(np.float32), r.x[d * k:].astype(np.float32), r


# ---------------------------------------------------------------- metrics
def per_class_threshold(S, Y):
    th = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        m = Y[:, j] >= 0; y = Y[m, j]; s = S[m, j]
        if y.sum() == 0:
            continue
        o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
        f1 = 2 * tp / (tp + fp + ys.sum())
        b = int(np.argmax(f1)); th[j] = s[o][b]
    th[np.isnan(th)] = np.nanmedian(th) if np.isfinite(th).any() else 0.0
    return th


def evaluate(S, Y, th, classes, taxon_of, subset):
    """S, Y: [windows, classes] for one split. Returns summary + per-class table."""
    P = S >= th
    rows = []
    for j, c in enumerate(classes):
        m = Y[:, j] >= 0; y = Y[m, j]; s = S[m, j]; p = P[m, j]
        tp = int((p & (y == 1)).sum()); fp = int((p & (y == 0)).sum()); fn = int((~p & (y == 1)).sum())
        rows.append(dict(class_key=c, taxon=taxon_of.get(c, "?"), n_pos=int(y.sum()),
                         ap=average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan,
                         auc=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
                         tp=tp, fp=fp, fn=fn,
                         f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan))
    pc = pd.DataFrame(rows)
    has = pc["n_pos"] > 0

    def micro(mask_w):
        Ym = Y[mask_w]; Pm = P[mask_w]; v = Ym >= 0
        tp = (Pm & (Ym == 1) & v).sum(); fp = (Pm & (Ym == 0) & v).sum(); fn = (~Pm & (Ym == 1)).sum()
        return dict(micro_f1=float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else np.nan,
                    precision=float(tp / (tp + fp)) if tp + fp else np.nan,
                    recall=float(tp / (tp + fn)) if tp + fn else np.nan,
                    n_windows=int(mask_w.sum()))

    out = dict(n_classes_eval=int(has.sum()),
               macro_ap=float(pc.loc[has, "ap"].mean()), macro_auc=float(pc.loc[has, "auc"].mean()),
               macro_f1=float(pc.loc[has, "f1"].mean()), **micro(np.ones(len(Y), bool)))
    for t in TAXA:
        h = has & (pc["taxon"] == t)
        out[f"{t}_classes"] = int(h.sum())
        out[f"{t}_macro_ap"] = float(pc.loc[h, "ap"].mean()) if h.any() else np.nan
        out[f"{t}_macro_f1"] = float(pc.loc[h, "f1"].mean()) if h.any() else np.nan
    for sname in ["single", "overlap"]:
        out[sname] = micro(subset == sname)
    e = subset == "empty"
    out["empty_windows_with_any_detection"] = float(P[e].any(1).mean()) if e.any() else np.nan
    # top-k on single-class windows (whose class is in the vocabulary)
    single = (subset == "single") & (Y == 1).any(1)
    if single.any():
        truth = (Y[single] == 1).argmax(1)
        rank = (S[single] > S[single, truth][:, None]).sum(1)
        out["top1_single"] = float((rank == 0).mean()); out["top5_single"] = float((rank < 5).mean())
        out["n_single_scored"] = int(single.sum())
    return out, pc


def run_split_evals(name, S_all, Y_all, win, classes, taxon_of, out_dir):
    va = (win["split"] == "val").to_numpy()
    th = per_class_threshold(S_all[va], Y_all[va])
    res, tables = {}, []
    for split in ["val", "test", "test_region"]:
        m = (win["split"] == split).to_numpy()
        r, pc = evaluate(S_all[m], Y_all[m], th, classes, taxon_of, win.loc[m, "subset"].to_numpy())
        res[split] = r; pc["split"] = split; tables.append(pc)
    pd.concat(tables).to_csv(out_dir / f"{name}_per_class.csv", index=False)
    return res, th


# ---------------------------------------------------------------- main
def main(win_dir: Path, feat_dir: Path, map_csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    nm["perch_idx"] = nm["perch_idx"].fillna("")
    win, lab, emb, lg, col_of = load(win_dir, feat_dir, nm)
    taxon_of = dict(zip(nm["class_key"], nm["taxon_class"]))
    species = nm.loc[nm["how"] != "not_species_level", "class_key"].tolist()

    Y_sp = label_matrix(win, lab, species)
    tr = (win["split"] == "train").to_numpy(); va = (win["split"] == "val").to_numpy()
    train_pos = pd.Series((Y_sp[tr] == 1).sum(0), index=species)
    vocab_1b = [c for c in species if train_pos[c] >= MIN_TRAIN_POS]
    vocab_1a = nm.loc[nm["perch_idx"] != "", "class_key"].tolist()
    shared = [c for c in vocab_1b if c in set(vocab_1a)]

    # 1a scores: max logit over mapped Perch labels
    S1a = np.zeros((len(win), len(vocab_1a)), np.float32)
    pidx = dict(zip(nm["class_key"], nm["perch_idx"]))
    for j, c in enumerate(vocab_1a):
        cols = [col_of[int(i)] for i in pidx[c].split("|")]
        S1a[:, j] = lg[:, cols].max(1)

    # 1b: standardise on train, tune L2 on val macro-AP
    mu = emb[tr].mean(0); sd = emb[tr].std(0) + 1e-6
    X = (emb - mu) / sd
    Y1b = label_matrix(win, lab, vocab_1b)
    # Strongest regularisation first, each fit warm-started from the previous one.
    tune, fits, init = [], {}, None
    for l2 in sorted(L2_GRID, reverse=True):
        t0 = time.time()
        W, b, r = fit_logreg(X[tr], Y1b[tr], l2, init=init)
        init = r.x
        Sv = X[va] @ W + b
        aps = [average_precision_score(Y1b[va][Y1b[va, j] >= 0, j], Sv[Y1b[va, j] >= 0, j])
               for j in range(len(vocab_1b)) if (Y1b[va, j] == 1).any()]
        tune.append(dict(l2=l2, val_macro_ap=float(np.mean(aps)), iters=int(r.nit),
                         converged=bool(r.success), minutes=round((time.time() - t0) / 60, 1)))
        fits[l2] = (W, b)
        print("1b tune", tune[-1], flush=True)
    best = max(tune, key=lambda t: t["val_macro_ap"])["l2"]
    W, b = fits[best]
    S1b = X @ W + b

    res = {"config": dict(min_train_pos=MIN_TRAIN_POS, l2_grid=L2_GRID, l2_best=best, tune=tune,
                          n_vocab_1a=len(vocab_1a), n_vocab_1b=len(vocab_1b), n_shared=len(shared),
                          label_rule=json.loads((win_dir / "windows_summary.json").read_text())["rule"])}
    for name, S, voc in [("1a_perch_logits", S1a, vocab_1a), ("1b_logreg", S1b, vocab_1b)]:
        Y = label_matrix(win, lab, voc)
        res[name], _ = run_split_evals(name, S, Y, win, voc, taxon_of, out)
        js = [voc.index(c) for c in shared]
        res[name + "_shared"], _ = run_split_evals(name + "_shared", S[:, js], Y[:, js], win, shared, taxon_of, out)

    # Uncovered test positives: what neither 1a nor 1b can score.
    Yt = Y_sp[(win["split"] == "test").to_numpy()]
    pos_by_class = pd.Series((Yt == 1).sum(0), index=species)
    res["test_positive_windows_by_vocab"] = {
        "all_species": int(pos_by_class.sum()),
        "scorable_1a": int(pos_by_class[pos_by_class.index.isin(vocab_1a)].sum()),
        "scorable_1b": int(pos_by_class[pos_by_class.index.isin(vocab_1b)].sum()),
    }

    np.savez_compressed(out / "scores.npz", S1a=S1a.astype(np.float16), S1b=S1b.astype(np.float16),
                        vocab_1a=np.array(vocab_1a), vocab_1b=np.array(vocab_1b))
    np.savez(out / "logreg_model.npz", W=W, b=b, mu=mu, sd=sd, vocab=np.array(vocab_1b), l2=best)
    win.to_csv(out / "windows_with_perch_top.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
