"""Quick win 1: fuse Perch's own classifier with the trained linear head (late score fusion).

Why: Perch's logits beat the heads on cmAP (0.581 vs 0.387 test) and are the only model that scores the
11 test species unseen in training, while the heads win on frogs and on within-window ranking. Fusion
should keep both strengths.

Per IEN class j, with P_j = Perch logit (max over mapped Perch labels) and H_j = head logit:
  * Perch label and seen in train:   F_j = w * n(P_j) + (1 - w) * n(H_j)
  * Perch label, unseen in train:    F_j = n(P_j)        (the head is constant there)
  * no Perch label:                  F_j = n(H_j)
n() is either identity ("raw": both are logits) or a per-class z-score whose mean/sd come from the
unlabelled val windows ("z"). Both are monotone per class, so they change nothing for a single model.

Variants (all chosen on val cmAP; test and test_region are evaluated once, after selection):
  global w   in {0, 0.1, ..., 1} x {raw, z}
  per-taxon  w_t tuned separately on each taxon's val classes (Aves, Amphibia, Mammalia, other)
The heads are the saved ones from b12 (no refit); features and labels are loaded exactly as in b12.
Thresholds: b12's v2 rule applied per score source (see source_thresholds): Perch-only classes use Perch's
own thresholds, fused classes fall back to the median fused threshold, head-only classes to 0.

Usage: python b16_fusion.py <repo_preprocessing_dir> <features_dir> <name_map.csv> <team_baselines_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

W_GRID = np.round(np.linspace(0, 1, 11), 2)
TAXA4 = ["Aves", "Amphibia", "Mammalia", "other"]


def safe_cmap(S, Y, mask):
    """cmAP over the masked classes; NaN if the model cannot score any of them (Perch on unlabelled classes)."""
    cols = np.flatnonzero(mask)
    if len(cols) == 0 or np.isnan(S[:, cols]).any():
        return np.nan, int((Y[:, cols].sum(0) > 0).sum())
    return b12.cmap(S, Y, cols)


def source_thresholds(Sv, Yv, Pv, has_p, seen):
    """Thresholds by where each class's score comes from (fixes mixed-scale fallbacks):
      Perch only (Perch label, unseen in train): Perch's own rule (val max-F1, median of Perch thresholds),
          i.e. exactly the Perch_logits baseline thresholds for those classes;
      fused (both): val max-F1, fallback = median over fused classes;
      head only: val max-F1, fallback 0 (as Baseline A); neither: never fires."""
    th = np.full(Sv.shape[1], np.inf)
    pc = np.flatnonzero(has_p)
    thp = b12.thresholds(Pv[:, pc], Yv[:, pc], np.ones(len(pc), bool), fallback="median")
    po = has_p & ~seen
    th[po] = thp[np.isin(pc, np.flatnonzero(po))]
    for msk, fb in [(has_p & seen, "median"), (~has_p & seen, "zero")]:
        c = np.flatnonzero(msk)
        th[c] = b12.thresholds(Sv[:, c], Yv[:, c], np.ones(len(c), bool), fallback=fb)
    return th


def fuse(P, H, w, has_p, seen, norm, stats):
    """w: scalar or per-class array. P has NaN where there is no Perch label."""
    if norm == "z":
        (pm, ps), (hm, hs) = stats
        P = (P - pm) / ps; H = (H - hm) / hs
    w = np.broadcast_to(np.asarray(w, np.float32), (P.shape[1],))
    both = has_p & seen
    F = np.where(has_p, P, H)                               # Perch-only or head-only classes
    F[:, both] = w[both] * P[:, both] + (1 - w[both]) * H[:, both]
    return F.astype(np.float32)


def main(repo, feat, map_csv, base, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    nm = pd.read_csv(map_csv, dtype={"perch_idx": str})
    pidx = dict(zip(nm["class_key"], nm["perch_idx"].fillna("")))
    perch_of = [pidx.get(k, "") for k in vocab["species_key"]]
    perch_cols = sorted({int(i) for s in perch_of if s for i in s.split("|")})
    col_of = {c: j for j, c in enumerate(perch_cols)}
    emb, lg, _ = b12.load_A(feat, W, perch_cols)
    P = np.full((len(W), len(vocab)), np.nan, np.float32)
    for j, s in enumerate(perch_of):
        if s:
            P[:, j] = lg[:, [col_of[int(i)] for i in s.split("|")]].max(1)
    has_p = np.array([bool(s) for s in perch_of])

    sp = {s: (W["split"] == s).to_numpy() for s in b12.SPLITS}
    tr, va = sp["train"], sp["val"]
    mu, sd = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    h = np.load(base / "heads.npz")
    assert np.allclose(h["mu"], mu) and np.allclose(h["sd"], sd), "features differ from the b12 run"
    X = (emb - mu) / sd
    heads = {"A": X @ h["WA"] + h["bA"], "B": X @ h["WB"] + h["bB"]}
    taxon = vocab["taxon_class"].to_numpy()
    tax4 = np.where(np.isin(taxon, TAXA4[:3]), taxon, "other")
    seen = Y[tr].sum(0) > 0
    informative = seen | has_p
    files = W["file"].to_numpy()
    print(f"classes: {len(vocab)}, Perch label {has_p.sum()}, seen {seen.sum()}, both {(has_p & seen).sum()}, "
          f"Perch-only {(has_p & ~seen).sum()}, head-only {(~has_p & seen).sum()}, neither {(~informative).sum()}", flush=True)

    # sanity: the recomputed baseline scores match the stored ones
    st = np.load(base / "scores.npz")
    assert np.allclose(st["A"].astype(np.float32), heads["A"], atol=0.05, rtol=0.01)
    assert np.allclose(np.nan_to_num(st["Perch_logits"].astype(np.float32)), np.nan_to_num(P), atol=0.05, rtol=0.01)

    Yv = Y[va]
    res = {"setup": {"classes": int(len(vocab)), "perch_label": int(has_p.sum()), "seen": int(seen.sum()),
                     "both": int((has_p & seen).sum()), "perch_only": int((has_p & ~seen).sum()),
                     "head_only": int((~has_p & seen).sum()), "neither": int((~informative).sum()),
                     "w_grid": W_GRID.tolist(), "selection": "val cmAP over all 362 classes"},
           "val_search": {}}
    cands = {}
    for hn, H in heads.items():
        stats = ((np.nan_to_num(np.nanmean(P[va], 0)), np.nan_to_num(np.nanstd(P[va], 0)) + 1e-6), (H[va].mean(0), H[va].std(0) + 1e-6))
        for norm in ["raw", "z"]:
            grid = {}
            for w in W_GRID:
                grid[float(w)] = b12.cmap(fuse(P[va], H[va], w, has_p, seen, norm, stats), Yv)[0]
            wbest = max(grid, key=grid.get)
            cands[f"{hn}_{norm}_global"] = (np.full(len(vocab), wbest, np.float32), norm, stats, H)
            res["val_search"][f"{hn}_{norm}_global"] = {"curve": grid, "w": wbest, "val_cmAP": grid[wbest]}
            # per-taxon weights, each tuned on its own taxon's val classes
            wt, tcurve = np.zeros(len(vocab), np.float32), {}
            for t in TAXA4:
                cols = np.flatnonzero(tax4 == t)
                c = {float(w): b12.cmap(fuse(P[va], H[va], w, has_p, seen, norm, stats), Yv, cols)[0] for w in W_GRID}
                c = {k: v for k, v in c.items() if np.isfinite(v)}
                wt[cols] = max(c, key=c.get) if c else 0.5
                tcurve[t] = {"w": float(wt[cols][0]) if len(cols) else None, "curve": c}
            v = b12.cmap(fuse(P[va], H[va], wt, has_p, seen, norm, stats), Yv)[0]
            cands[f"{hn}_{norm}_taxon"] = (wt, norm, stats, H)
            res["val_search"][f"{hn}_{norm}_taxon"] = {"per_taxon": tcurve, "val_cmAP": v}
            print(f"{hn} {norm}: global w={wbest} val {grid[wbest]:.4f} | per-taxon val {v:.4f} "
                  f"{ {t: tcurve[t]['w'] for t in TAXA4} }", flush=True)

    # pick the best variant per head on val; the A-based pick is the headline
    picks = {}
    for hn in heads:
        names = [k for k in cands if k.startswith(hn + "_")]
        picks[hn] = max(names, key=lambda k: res["val_search"][k]["val_cmAP"])
    res["picked"] = picks
    print("picked on val:", picks, flush=True)

    S = {"A": heads["A"], "B": heads["B"], "Perch_logits": P}
    for hn, k in picks.items():
        w, norm, stats, H = cands[k]
        S[f"Fusion_{hn}"] = fuse(P, H, w, has_p, seen, norm, stats)
    tables = []
    for name, Sx in S.items():
        cols = np.flatnonzero(has_p) if name == "Perch_logits" else np.arange(len(vocab))
        if name == "Perch_logits":
            th = b12.thresholds(Sx[va][:, cols], Yv[:, cols], np.ones(len(cols), bool), fallback="median")
        elif name.startswith("Fusion"):
            th = source_thresholds(Sx[va], Yv, P[va], has_p, seen)
        else:
            th = b12.thresholds(Sx[va], Yv, seen)
        res[name] = {}
        for s in ["val", "test", "test_region"]:
            m = sp[s]
            r, pc = b12.evaluate(Sx[m][:, cols], Y[m][:, cols], th, W[m].reset_index(drop=True), taxon[cols], seen[cols])
            r["cmAP_on_perch_classes"] = safe_cmap(Sx[m], Y[m], has_p)[0]
            # the 11 test species unseen in training, split by whether Perch can name them
            for lab, msk in [("unseen_with_perch", ~seen & has_p), ("unseen_no_perch", ~seen & ~has_p)]:
                r[f"cmAP_{lab}"], r[f"n_{lab}"] = safe_cmap(Sx[m], Y[m], msk)
            res[name][s] = r
            pc.insert(0, "species", vocab["species_name"].iloc[cols].str.split(" \\(").str[0].values)
            pc.insert(1, "species_key", vocab["species_key"].iloc[cols].values)
            pc.insert(0, "split", s); pc.insert(0, "model", name)
            tables.append(pc)
        print(f"{name}: " + ", ".join(f"{s} {res[name][s]['cmAP']:.3f}" for s in ["val", "test", "test_region"]), flush=True)

    rng = np.random.default_rng(1404)
    allc, pc_ = np.arange(len(vocab)), np.flatnonzero(has_p)
    for s in ["test", "test_region"]:
        m = sp[s]
        res[f"bootstrap_{s}"] = {
            "Fusion_A_minus_A": b12.bootstrap(S["A"][m], S["Fusion_A"][m], Y[m], files[m], rng),
            "Fusion_A_minus_Perch_on_perch_classes": b12.bootstrap(S["Perch_logits"][m][:, pc_], S["Fusion_A"][m][:, pc_],
                                                                   Y[m][:, pc_], files[m], rng),
            "Fusion_B_minus_Fusion_A": b12.bootstrap(S["Fusion_A"][m], S["Fusion_B"][m], Y[m], files[m], rng)}
        for k, v in res[f"bootstrap_{s}"].items():
            print(f"bootstrap {s} {k}: diff CI {np.round(v['B_minus_A_ci95'], 3)}  P(>0) {v['P(B>A)']:.3f}", flush=True)

    pd.concat(tables).round(4).to_csv(out / "per_species.csv", index=False)
    np.savez_compressed(out / "scores.npz", **{k: v.astype(np.float16) for k, v in S.items() if k.startswith("Fusion")},
                        window_id=W["window_id"].to_numpy().astype(str), split=W["split"].to_numpy().astype(str))
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
