"""Stage 3-4: cache 32 kHz mono audio once, cut 5 s windows, attach boxes, and annotate each box / window
with Perch grid cells (all scales), an SNR estimate and an overlap type. Plan steps A11-A15, B6-B7, N2-N3."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

from .common import (box_to_cells, cut_window, load_mono_32k, load_table, out, p, save_table,
                     window_starts)

N_FFT, HOP = 1024, 320  # 10 ms hop, same frame rate as Perch's 500 frames / 5 s


# ---------------------------------------------------------------- cache
def _cache_one(args):
    src_path, dst, sr = args
    if Path(dst).exists():
        return dst
    x, _ = load_mono_32k(Path(src_path), sr)
    x = np.clip(x, -1.0, 1.0)  # resampling can overshoot full scale by a hair: clip, never rescale (no gain change)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, x, sr, subtype="PCM_16")
    return dst


def cache_audio(cfg, workers=4):
    files = load_table(out(cfg, "files"))
    sr = cfg["audio"]["sample_rate"]
    root = p(cfg, cfg["paths"]["cache_root"])
    files["cache_path"] = [str(root / s / (Path(f).stem + ".flac")) for s, f in zip(files["source"], files["file"])]
    jobs = list(zip(files["path"], files["cache_path"], [sr] * len(files)))
    with ProcessPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(_cache_one, jobs, chunksize=4)):
            if i % 200 == 0:
                print(f"  cached {i}/{len(jobs)}")
    save_table(files, out(cfg, "files"))
    print(f"cached {len(jobs)} files to {root}")


# ---------------------------------------------------------------- SNR
def _power_spec(x, sr):
    f, t, Z = stft(x, fs=sr, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    return f, t + N_FFT / 2 / sr, (np.abs(Z) ** 2).astype(np.float32)


def box_snrs(x, sr, fb: pd.DataFrame, ctx_s=3.0):
    """SNR (dB) of each box: in-box band power vs. the median power of the same band in nearby frames
    (+-ctx_s) not covered by any box overlapping that band. Uses the un-normalised audio."""
    f, t, P = _power_spec(x, sr)
    out_snr = np.full(len(fb), np.nan)
    for i, (t0, t1, f0, f1) in enumerate(fb[["t0", "t1", "f0", "f1"]].to_numpy()):
        fr = (f >= f0) & (f <= f1)
        if fr.sum() == 0:
            fr[np.argmin(np.abs(f - (f0 + f1) / 2))] = True
        band = P[fr].mean(axis=0)
        inbox = (t >= t0) & (t <= t1)
        if inbox.sum() == 0:
            continue
        ctx = (t >= t0 - ctx_s) & (t <= t1 + ctx_s) & ~inbox
        same_band = fb[(fb["f1"] > f0) & (fb["f0"] < f1)]
        for a, b in same_band[["t0", "t1"]].to_numpy():
            ctx &= ~((t >= a) & (t <= b))
        if ctx.sum() < 5:  # no clean context nearby: fall back to the file's quietest 20% for this band
            noise = np.percentile(band, 20)
        else:
            noise = np.median(band[ctx])
        sig = band[inbox].mean()
        out_snr[i] = 10 * np.log10(max(sig - noise, 1e-12) / max(noise, 1e-12))
    return out_snr


# ---------------------------------------------------------------- overlap
def overlap_type(wb: pd.DataFrame) -> str:
    """Most severe overlap between boxes of DIFFERENT classes in a window.
    none < time_only (same time, disjoint bands) < time_freq (same time and overlapping bands).
    Same-class overlaps (choruses) are tagged separately because they are not a separation problem."""
    if len(wb) < 2:
        return "none" if len(wb) else "empty"
    r = wb[["t0", "t1", "f0", "f1", "species_key"]].to_numpy()
    level, same = 0, False
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            to = min(r[i, 1], r[j, 1]) - max(r[i, 0], r[j, 0]) > 0.05
            fo = min(r[i, 3], r[j, 3]) - max(r[i, 2], r[j, 2]) > 0
            if not to:
                continue
            if r[i, 4] == r[j, 4]:
                same = True
                continue
            level = max(level, 2 if fo else 1)
    return ["same_class_only" if same else "none", "time_only", "time_freq"][level]


def polyphony_stats(wb: pd.DataFrame) -> dict:
    """Set-prediction targets need to know HOW MANY animals call at once and WHICH taxa.
    polyphony   = max number of distinct species calling at the same instant
    n_classes   = distinct species in the window
    taxa        = sorted taxon classes present (e.g. 'Amphibia|Aves')
    cross_taxon = two different taxon classes overlap in time (bird over frog, etc.)"""
    if not len(wb):
        return {"polyphony": 0, "n_classes": 0, "taxa": "", "cross_taxon": False}
    r = wb[["t0", "t1"]].to_numpy()
    sp = wb["species_key"].to_numpy()
    # newer pandas keeps missing values as NaN after astype(str); label them explicitly instead
    tx = (np.array([v if isinstance(v, str) else "unknown" for v in wb["taxon_class"]], dtype=object)
          if "taxon_class" in wb else np.array(["?"] * len(wb), dtype=object))
    poly = max(len({sp[j] for j in range(len(r)) if r[j, 0] <= t < r[j, 1]}) for t in r[:, 0])
    cross = any(tx[i] != tx[j] and min(r[i, 1], r[j, 1]) - max(r[i, 0], r[j, 0]) > 0.05
                for i in range(len(r)) for j in range(i + 1, len(r)))
    return {"polyphony": int(poly), "n_classes": int(len(set(sp))),
            "taxa": "|".join(sorted(set(tx))), "cross_taxon": bool(cross)}


def window_stats(wb: pd.DataFrame) -> dict:
    return {"overlap_type": overlap_type(wb) if len(wb) else "empty", **polyphony_stats(wb)}


# ---------------------------------------------------------------- windows
def _windows_for_file(args):
    frow, fboxes, acfg, gcfg, train_mode = args
    sr, win = acfg["sample_rate"], acfg["window_s"]
    x, _ = load_mono_32k(Path(frow["cache_path"]), sr)
    dur = len(x) / sr
    hop = acfg["train_hop_s"] if train_mode else acfg["eval_hop_s"]
    starts = window_starts(dur, win, hop)
    if len(fboxes):
        fboxes = fboxes.copy()
        fboxes["snr_db"] = box_snrs(x, sr, fboxes)
    wrows, brows = [], []
    for s in starts:
        wid = f"{Path(frow['file']).stem}_{s:09.3f}"
        w = cut_window(x, sr, s, win)
        rms = float(np.sqrt(np.mean(w ** 2)) + 1e-12)
        wb = fboxes[(fboxes["t1"] > s) & (fboxes["t0"] < s + win)] if len(fboxes) else fboxes
        rel = []
        for _, b in wb.iterrows():                     # A13: attach to every window it overlaps
            t0, t1 = max(b.t0 - s, 0.0), min(b.t1 - s, win)
            if t1 - t0 < 0.005:                          # a sliver of a box (a few ms) is not a call in this window
                continue
            r = {"window_id": wid, "box_id": b.box_id, "t0": round(t0, 4), "t1": round(t1, 4),
                 "f0": b.f0, "f1": b.f1, "species_key": b.species_key, "is_species": b.is_species,
                 "frac_in_window": round((t1 - t0) / (b.t1 - b.t0), 3), "snr_db": round(b.snr_db, 2),
                 # every rank, so the set-prediction head can be supervised at species/genus/family/class
                 "taxon_class": b.get("taxon_class"), "genus_key": b.get("genus_key"),
                 "family_key": b.get("family_key")}
            for name, (nt, nf) in gcfg["scales"].items():   # A15: mel-correct grid cells, every scale
                ti0, ti1, fi0, fi1 = box_to_cells(t0, t1, b.f0, b.f1, nt, nf, win, acfg["f_min"], acfg["f_max"],
                                                  gcfg["mel_formula"], gcfg["min_cell_cover"])
                r.update({f"{name}_t0": ti0, f"{name}_t1": ti1, f"{name}_f0": fi0, f"{name}_f1": fi1})
            rel.append(r)
        relb = pd.DataFrame(rel)
        wrows.append({"window_id": wid, "file": frow["file"], "source": frow["source"], "split": frow["split"],
                      "start_s": s, "n_boxes": len(relb), "rms_dbfs": round(20 * np.log10(rms), 2),
                      "padded": s + win > dur + 1e-6,
                      **window_stats(relb),
                      "min_snr_db": round(float(relb["snr_db"].min()), 2) if len(relb) else np.nan,
                      "noise_type": frow.get("noise_type", np.nan)})
        brows.extend(rel)
    return wrows, brows


def make_windows(cfg, workers=4):
    files = load_table(out(cfg, "files"))
    boxes = load_table(out(cfg, "boxes_a"))
    acfg, gcfg = cfg["audio"], cfg["perch_grid"]
    rng = np.random.default_rng(cfg["splits"]["seed"])
    jobs = []
    by_file = dict(tuple(boxes.groupby("file")))
    for _, f in files.iterrows():
        fb = by_file.get(f["file"], boxes.iloc[:0])
        train_mode = f["split"] == "train" and f["source"] == "ien_a"
        jobs.append((f.to_dict(), fb, acfg, gcfg, train_mode))
    W, B = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (w, b) in enumerate(ex.map(_windows_for_file, jobs, chunksize=2)):
            W.extend(w); B.extend(b)
            if i % 200 == 0:
                print(f"  windowed {i}/{len(jobs)} files")
    W, B = pd.DataFrame(W), pd.DataFrame(B)

    # Training: all call windows + a sample of empty ones (A12). Eval splits keep every window.
    is_tr_a = (W["split"] == "train") & (W["source"] == "ien_a")
    empty = W.index[is_tr_a & (W["n_boxes"] == 0)]
    n_keep = int(acfg["empty_window_frac"] * (is_tr_a & (W["n_boxes"] > 0)).sum())
    keep_empty = rng.choice(empty, size=min(n_keep, len(empty)), replace=False) if len(empty) else []
    W["use"] = True
    W.loc[is_tr_a & (W["n_boxes"] == 0), "use"] = False
    W.loc[keep_empty, "use"] = True
    # Caution flag: IEN Type A is not exhaustively labelled, so an "empty" window may contain unboxed calls.
    W["label_completeness"] = np.where(W["source"] == "ien_a", "target_species_only",
                                       np.where(W["source"] == "ien_b", "file_level_bag", "noise_only"))
    W["snr_bin"] = pd.cut(W["min_snr_db"], [-np.inf, 0, 6, 12, np.inf], labels=["<0", "0-6", "6-12", ">12"])

    save_table(W, out(cfg, "windows"))
    save_table(B, out(cfg, "window_boxes"))
    print(f"\nwindows: {len(W):,} ({W['use'].sum():,} in use)")
    print(W[W["use"]].pivot_table(index="split", columns="source", values="window_id", aggfunc="count",
                                  fill_value=0).to_string())
    print("\noverlap type (A windows):\n", W[W.source == "ien_a"]["overlap_type"].value_counts().to_string())
    wa = W[(W.source == "ien_a") & (W.n_boxes > 0)]
    print("\npolyphony (A windows with calls) -> sets the decoder's query count; real values are a LOWER bound "
          "because Type A labels only target species:\n", wa["polyphony"].value_counts().sort_index().to_string())
    print(f"cross-taxon overlap in {wa['cross_taxon'].mean():.1%} of call windows; taxon mixes:\n",
          wa.loc[wa.cross_taxon, "taxa"].value_counts().head(10).to_string())
    print("\nbox SNR (dB) quantiles -> set synthetic.snr_db from these:\n",
          B.drop_duplicates("box_id")["snr_db"].describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_string())
