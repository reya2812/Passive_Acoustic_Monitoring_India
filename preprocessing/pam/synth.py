"""Stage 6: noise bank (plan N3-N6) and synthetic Indian soundscapes with exact boxes (plan S1-S7).
Training-split material only, so no test call or test background can reach a mixture."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .common import box_to_cells, cut_window, load_mono_32k, load_table, out, p, save_table
from .windows import window_stats


def _subtract(spans, cuts):
    """Remove the intervals in `cuts` from the intervals in `spans`."""
    for c0, c1 in cuts:
        nxt = []
        for a, b in spans:
            if c1 <= a or c0 >= b:
                nxt.append((a, b)); continue
            if c0 > a:
                nxt.append((a, c0))
            if c1 < b:
                nxt.append((c1, b))
        spans = nxt
    return spans


def noise_bank(cfg, win=5.0):
    """Noise windows = (1) stretches the IEN contributors labelled as background/wind/rain/vehicle/human in the background
    annotations (335 of 342 'background' recordings are Type A recordings: they keep their Type A split and any stretch
    that overlaps a Type A box is removed), plus (2) the few background-only recordings. 5 s windows, no padding."""
    from .common import norm_name
    from .index import _noise_kind
    files = load_table(out(cfg, "files"))
    boxes = load_table(out(cfg, "boxes_a"))
    fa = files[files["source"] == "ien_a"].copy()
    fa["key"] = fa["file"].map(norm_name)
    fa = fa.set_index("key")
    s = cfg["sources"]["ien_bg"]; c = s["cols"]
    ann = pd.read_csv(p(cfg, s["annotations_csv"]), usecols=[c["file"], "begin_time", "end_time", c["noise_type"]])
    ann["key"] = ann[c["file"]].map(norm_name)
    ann["kind"] = ann[c["noise_type"]].map(_noise_kind)
    ann = ann[(ann["kind"] != "unknown") & ann["key"].isin(fa.index)]
    bx = {f: list(zip(g["t0"], g["t1"])) for f, g in boxes.groupby("file")}
    rows = []
    for key, g in ann.groupby("key"):
        fr = fa.loc[key]
        dur = float(fr["duration_s"])
        order = ["rain", "wind", "vehicle", "human", "background"]
        g = g.sort_values("begin_time")
        spans, kinds = [], []
        for b0, b1, k in zip(g["begin_time"], g["end_time"], g["kind"]):      # merge touching labels
            b0, b1 = max(float(b0), 0.0), min(float(b1), dur)
            if b1 <= b0:
                continue
            if spans and b0 <= spans[-1][1] + 0.5:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b1)); kinds[-1].add(k)
            else:
                spans.append((b0, b1)); kinds.append({k})
        for (a0, a1), ks in zip(spans, kinds):
            kind = sorted(ks, key=order.index)[0]
            for u0, u1 in _subtract([(a0, a1)], bx.get(fr["file"], [])):
                t = u0
                while t + win <= u1 + 1e-6:
                    rows.append({"window_id": f"{fr['file']}_{t:09.3f}", "file": fr["file"], "source": "ien_a",
                                 "split": fr["split"], "start_s": round(t, 3), "noise_type": kind,
                                 "cache_path": fr["cache_path"]})
                    t += win
    nb = pd.DataFrame(rows)
    # background-only recordings: take their ordinary windows
    W = load_table(out(cfg, "windows"))
    extra = W[(W["source"] == "ien_bg") & ~W["padded"]][["window_id", "file", "source", "split", "start_s", "noise_type"]].copy()
    extra = extra.iloc[0:0]   # package is Type A audio only: skip the 7 background-only recordings
    if len(extra):
        cp = files.set_index("file")["cache_path"]
        extra["cache_path"] = extra["file"].map(cp)
        nb = pd.concat([nb, extra], ignore_index=True)
    # level of each window, from the cached 32 kHz audio
    sr = cfg["audio"]["sample_rate"]
    rms = []
    for cp, st in zip(nb["cache_path"], nb["start_s"]):
        x, _ = sf.read(cp, start=int(st * sr), frames=int(win * sr), dtype="float32")
        rms.append(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))
    nb["rms_dbfs"] = np.round(rms, 1)
    nb["checked_by_ear"] = False   # N4: listen to a sample; drop rows with audible calls
    save_table(nb[["window_id", "file", "source", "split", "start_s", "rms_dbfs", "noise_type", "checked_by_ear"]],
               out(cfg, "noise_bank"))
    print(f"noise bank: {len(nb)} windows ({len(nb) * win / 60:.1f} min)")
    print(nb.pivot_table(index="noise_type", columns="split", values="window_id", aggfunc="count", fill_value=0).to_string())
    print("\nlevel (dBFS) quantiles:\n", nb["rms_dbfs"].describe().round(1).to_string())
    missing = {"rain", "insect_chorus"} - set(nb["noise_type"].unique())
    if missing:
        print(f"\n!! no {sorted(missing)} in the IEN background labels. Mine candidates with "
              f"`run.py mine-noise` (Perch logits on unboxed IEN windows), or record rain on campus.")


def mine_noise(cfg, labels_csv, patterns=("rain", "insect", "cricket", "cicada"), top=300):
    """List candidate rain / insect windows from IEN audio, for listening (plan C3-C5, but in-domain:
    uses IEN windows instead of BirdCLEF). Candidates have no boxes and high Perch scores for the pattern."""
    import h5py
    labels = pd.read_csv(labels_csv)
    name_col = labels.columns[-1]
    W = load_table(out(cfg, "windows")).set_index("window_id")
    rows = []
    with h5py.File(out(cfg, "perch_features.h5"), "r") as h5:
        ids = h5["window_id"].asstr()[:]
        logits = h5["logits"]
        for pat in patterns:
            cls = labels.index[labels[name_col].astype(str).str.lower().str.contains(pat)].to_numpy()
            if not len(cls):
                print(f"no Perch class matches '{pat}'"); continue
            score = np.concatenate([logits[i:i + 4096][:, cls].astype(np.float32).max(axis=1)
                                    for i in range(0, len(ids), 4096)])
            cand = pd.DataFrame({"window_id": ids, "score": score, "pattern": pat})
            cand = cand[cand["window_id"].map(W["n_boxes"]).fillna(1).eq(0)]
            rows.append(cand.nlargest(top, "score"))
    c = pd.concat(rows).merge(W[["file", "split", "start_s"]], left_on="window_id", right_index=True)
    save_table(c, out(cfg, "noise_candidates"))
    print(f"{len(c)} candidates -> noise_candidates.csv. Listen, keep true noise, add to noise_bank with split kept.")


def _band_power(x, sr, f0, f1):
    X = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    m = (f >= f0) & (f <= f1)
    return X[m].mean() if m.any() else X.mean()


def _fade(x, sr, ms):
    n = min(int(sr * ms / 1000), len(x) // 2)
    if n > 0:
        r = np.hanning(2 * n)
        x[:n] *= r[:n]; x[-n:] *= r[n:]
    return x


def synthesize(cfg, n=None):
    sc, a = cfg["synthetic"], cfg["audio"]
    sr, win = a["sample_rate"], a["window_s"]
    rng = np.random.default_rng(cfg["splits"]["seed"])
    files = load_table(out(cfg, "files")).set_index("file")
    boxes = load_table(out(cfg, "boxes_a")).merge(files[["split"]], left_on="file", right_index=True)
    snr = load_table(out(cfg, "window_boxes")).drop_duplicates("box_id").set_index("box_id")["snr_db"]
    boxes["snr_db"] = boxes["box_id"].map(snr)
    crops = boxes[(boxes["split"] == "train") & boxes["is_species"] & (boxes["snr_db"] >= sc["min_crop_snr_db"])
                  & ((boxes["t1"] - boxes["t0"]).between(0.05, 4.0))].reset_index(drop=True)   # S1
    nb = load_table(out(cfg, "noise_bank"))
    nb = nb[nb["split"] == "train"].reset_index(drop=True)                                        # S2
    if not len(crops) or not len(nb):
        raise SystemExit(f"need train crops ({len(crops)}) and train noise windows ({len(nb)})")
    print(f"{len(crops):,} clean training crops of {crops['species_key'].nunique()} species; {len(nb):,} backgrounds")
    n = n or sc["n_mixtures"]
    odir = p(cfg, cfg["paths"]["out_root"]) / "synthetic"
    odir.mkdir(parents=True, exist_ok=True)
    cache = {}

    def audio(fname):
        if fname not in cache:
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
            cache[fname] = load_mono_32k(Path(files.loc[fname, "cache_path"]), sr)[0]
        return cache[fname]

    W, B = [], []
    ot_names, ot_p = zip(*sc["overlap_probs"].items())
    for m in range(n):
        bg_row = nb.iloc[rng.integers(len(nb))]
        mix = cut_window(audio(bg_row["file"]), sr, bg_row["start_s"], win).astype(np.float64)
        bg = mix.copy()
        k = int(rng.integers(sc["calls_per_mix"][0], sc["calls_per_mix"][1] + 1))
        otype = rng.choice(ot_names, p=ot_p) if k > 1 else "none"
        force_cross = k > 1 and rng.random() < sc.get("cross_taxon_prob", 0.0)
        placed = []
        for c in range(k):
            for _try in range(30):
                cr = crops.iloc[rng.integers(len(crops))]
                d = cr.t1 - cr.t0
                if placed and force_cross and cr.taxon_class in {q["taxon_class"] for q in placed}:
                    continue  # bird over frog over insect: each new call from a taxon not yet in the mix
                if placed and cr.species_key in {q["species_key"] for q in placed}:
                    continue  # distinct species per mixture, so polyphony = number of calls
                if placed and otype == "time_only" and any(min(cr.f1, q["f1"]) > max(cr.f0, q["f0"]) for q in placed):
                    continue  # need a disjoint band
                if placed and otype == "time_freq" and not any(min(cr.f1, q["f1"]) > max(cr.f0, q["f0"]) for q in placed):
                    continue  # need a shared band
                if placed and otype in ("time_only", "time_freq"):
                    ref = placed[0]
                    s = float(np.clip(rng.uniform(ref["t0"] - d * 0.5, ref["t1"] - d * 0.5), 0, win - d))
                elif placed and otype == "none":
                    s = float(rng.uniform(0, win - d))
                    if any(min(s + d, q["t1"]) > max(s, q["t0"]) for q in placed):
                        continue
                else:
                    s = float(rng.uniform(0, win - d))
                break
            else:
                continue
            x = audio(cr.file)
            seg = x[int(cr.t0 * sr):int(cr.t1 * sr)].astype(np.float64)
            lo, hi = max(cr.f0 * 0.9, 50), min(cr.f1 * 1.1, sr / 2 - 100)
            if hi > lo * 1.05:   # band-limit the crop: drops the crop's own out-of-band background
                seg = sosfiltfilt(butter(6, [lo, hi], "bandpass", fs=sr, output="sos"), seg)
            far = rng.random() < sc.get("distance_prob", 0.0)
            if far:  # a distant caller loses high frequencies first: low-pass between 3 and 10 kHz
                cut = float(rng.uniform(3000, 10000))
                if cut < cr.f1:
                    seg = sosfiltfilt(butter(4, cut, "lowpass", fs=sr, output="sos"), seg)
            seg = _fade(seg, sr, sc["fade_ms"])                                                     # S5
            target = float(rng.uniform(*sc["snr_db"]))                                              # S3-S4
            g = np.sqrt(_band_power(bg, sr, cr.f0, cr.f1) * 10 ** (target / 10) / max(_band_power(seg, sr, cr.f0, cr.f1), 1e-20))
            a0 = int(s * sr)
            seg = seg[:len(mix) - a0]
            mix[a0:a0 + len(seg)] += g * seg
            q = {"t0": s, "t1": s + len(seg) / sr, "f0": cr.f0, "f1": cr.f1, "species_key": cr.species_key,
                 "src_box_id": cr.box_id, "snr_db": round(target, 2), "is_species": True,
                 "taxon_class": cr.taxon_class, "genus_key": cr.genus_key, "family_key": cr.family_key,
                 "distant": bool(far)}
            placed.append(q)
        if not placed:
            continue
        peak = np.abs(mix).max()
        if peak > 1:
            mix /= peak
        wid = f"syn_{m:06d}"
        sf.write(odir / f"{wid}.flac", mix.astype(np.float32), sr, subtype="PCM_24")
        pb = pd.DataFrame(placed).assign(window_id=wid)
        g = cfg["perch_grid"]
        for name, (nt, nf) in g["scales"].items():
            cells = [box_to_cells(r.t0, r.t1, r.f0, r.f1, nt, nf, win, a["f_min"], a["f_max"],
                                  g["mel_formula"], g["min_cell_cover"]) for r in pb.itertuples()]
            pb[[f"{name}_t0", f"{name}_t1", f"{name}_f0", f"{name}_f1"]] = cells
        B.append(pb)                                                                               # S6
        W.append({"window_id": wid, "source": "synthetic", "split": "train", "path": str(odir / f"{wid}.flac"),
                  "n_boxes": len(pb), "noise_type": bg_row["noise_type"], "bg_window": bg_row["window_id"],
                  **window_stats(pb), "min_snr_db": pb["snr_db"].min(),
                  "label_completeness": "exact"})                                                   # S7
        if m % 2000 == 0:
            print(f"  {m}/{n}")
    W, B = pd.DataFrame(W), pd.concat(B, ignore_index=True)
    save_table(W, out(cfg, "synthetic_windows"))
    save_table(B, out(cfg, "synthetic_boxes"))
    print(f"{len(W):,} mixtures; overlap types:\n{W['overlap_type'].value_counts().to_string()}")
    print(f"polyphony:\n{W['polyphony'].value_counts().sort_index().to_string()}")
    print(f"cross-taxon mixtures: {W['cross_taxon'].mean():.1%}")


def sum_pairs(cfg, n=None):
    """Real-audio overlaps: add two real training windows from DIFFERENT contributors (the MixIT
    'mixture of mixtures' trick). Acoustics, reverberation and noise are all real; the label is the
    union of both windows' boxes. Still incomplete (each half is target-species only), so it is
    flagged and trained with the PU loss, never evaluated on."""
    sc, a = cfg["synthetic"], cfg["audio"]
    sr, win = a["sample_rate"], a["window_s"]
    rng = np.random.default_rng(cfg["splits"]["seed"] + 1)
    files = load_table(out(cfg, "files")).set_index("file")
    W = load_table(out(cfg, "windows"))
    W = W[(W.source == "ien_a") & (W.split == "train") & (W.n_boxes > 0) & ~W.padded].reset_index(drop=True)
    W["contributor"] = W["file"].map(files["contributor"])
    B = load_table(out(cfg, "window_boxes"))
    byw = dict(tuple(B.groupby("window_id")))
    n = n or sc.get("n_pairs", 5000)
    odir = p(cfg, cfg["paths"]["out_root"]) / "pairs"
    odir.mkdir(parents=True, exist_ok=True)
    rows, boxes = [], []
    for m in range(n):
        i, j = rng.integers(len(W), size=2)
        if W.contributor[i] == W.contributor[j]:
            continue
        wi, wj = W.iloc[i], W.iloc[j]
        xi = cut_window(load_mono_32k(Path(files.loc[wi.file, "cache_path"]), sr)[0], sr, wi.start_s, win)
        xj = cut_window(load_mono_32k(Path(files.loc[wj.file, "cache_path"]), sr)[0], sr, wj.start_s, win)
        gain_db = float(rng.uniform(-6, 6))            # relative level of the second window
        rj = np.sqrt(np.mean(xi ** 2) / max(np.mean(xj ** 2), 1e-20)) * 10 ** (gain_db / 20)
        mix = xi + rj * xj
        mix /= max(np.abs(mix).max(), 1.0)
        wid = f"pair_{m:06d}"
        sf.write(odir / f"{wid}.flac", mix.astype(np.float32), sr, subtype="PCM_24")
        pb = pd.concat([byw[wi.window_id], byw[wj.window_id]], ignore_index=True).assign(window_id=wid)
        boxes.append(pb)
        rows.append({"window_id": wid, "source": "pair", "split": "train", "path": str(odir / f"{wid}.flac"),
                     "parent_a": wi.window_id, "parent_b": wj.window_id, "gain_db": round(gain_db, 2),
                     "n_boxes": len(pb), **window_stats(pb), "label_completeness": "union_target_species_only"})
    R, Bx = pd.DataFrame(rows), pd.concat(boxes, ignore_index=True)
    save_table(R, out(cfg, "pair_windows"))
    save_table(Bx, out(cfg, "pair_boxes"))
    print(f"{len(R):,} real-audio pair mixtures; polyphony:\n{R['polyphony'].value_counts().sort_index().to_string()}")
    print(f"cross-taxon: {R['cross_taxon'].mean():.1%}")


def rank_for_annotation(cfg, labels_csv=None, splits=("test", "test_region"), thresh=0.0, top=720):
    """Pick the windows most worth annotating exhaustively for the overlap test set: held-out windows
    where Perch scores many species at once (likely polyphonic), plus windows whose few boxes leave
    many high-scoring species unexplained (likely missing labels). 720 windows = 1 hour."""
    import h5py
    W = load_table(out(cfg, "windows")).set_index("window_id")
    B = load_table(out(cfg, "window_boxes"))
    boxed = B.groupby("window_id")["species_key"].nunique()
    with h5py.File(out(cfg, "perch_features.h5"), "r") as h5:
        ids = h5["window_id"].asstr()[:]
        keep = np.isin(ids, W.index[W.split.isin(splits) & (W.source == "ien_a")])
        idx = np.where(keep)[0]
        lg = np.concatenate([h5["logits"][k:k + 4096].astype(np.float32)[keep[k:k + 4096]]
                             for k in range(0, len(ids), 4096)]) if len(idx) else np.zeros((0, 1))
    if not len(idx):
        raise SystemExit("no held-out windows with features; run extract first")
    sp_mask = slice(None)
    if labels_csv:   # count only species classes, not Perch's sound-type classes (rain, engine ...)
        lab = pd.read_csv(labels_csv)
        name = lab.iloc[:, -1].astype(str)
        sp_mask = name.str.match(r"^[A-Z][a-z]+ [a-z]+").to_numpy()
    n_hi = (lg[:, sp_mask] > thresh).sum(axis=1)
    R = pd.DataFrame({"window_id": ids[idx], "perch_species_above_thresh": n_hi})
    R["n_boxed_species"] = R["window_id"].map(boxed).fillna(0).astype(int)
    R["unexplained"] = (R.perch_species_above_thresh - R.n_boxed_species).clip(lower=0)
    R = R.join(W[["file", "split", "start_s", "polyphony"]], on="window_id")
    # half the budget: most polyphonic; half: most unexplained; one window per file-minute to spread sites
    R["minute"] = R["file"] + "_" + (R["start_s"] // 60).astype(int).astype(str)
    a = R.sort_values("perch_species_above_thresh", ascending=False).drop_duplicates("minute").head(top // 2)
    b = R[~R.window_id.isin(a.window_id)].sort_values("unexplained", ascending=False) \
        .drop_duplicates("minute").head(top - len(a))
    C = pd.concat([a.assign(reason="polyphonic"), b.assign(reason="unexplained")])
    save_table(C, out(cfg, "annotation_candidates"))
    print(f"{len(C)} windows (~{len(C) * cfg['audio']['window_s'] / 3600:.1f} h) -> annotation_candidates.csv; "
          f"annotate EVERY call in them (Raven / Audacity), store as source=own")
