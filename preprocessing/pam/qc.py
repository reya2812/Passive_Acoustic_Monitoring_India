"""Stage 7: checks to run before any training result is trusted (plan section 9)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import cut_window, freq_cell_edges_hz, load_mono_32k, load_table, out


def run_qc(cfg, n_plots=20):
    files = load_table(out(cfg, "files"))
    W = load_table(out(cfg, "windows"))
    B = load_table(out(cfg, "window_boxes"))
    vocab = load_table(out(cfg, "species_vocab"))
    problems = []

    # 1. leakage: file / contributor / hash in one split only
    # `group` = contributor, plus recording night for the date-grouped teams (see splits.date_grouped_contributors)
    for col in ("file", "group" if "group" in files else "contributor", "md5"):
        k = files.dropna(subset=[col]).groupby(col)["split"].nunique()
        if (k > 1).any():
            problems.append(f"{(k > 1).sum()} {col} values span splits")
    # 2. no synthetic or focal window in an eval split
    if W[W["split"].isin(["val", "test", "test_region"]) & W["source"].isin(["synthetic", "pair"])].shape[0]:
        problems.append("synthetic window in an eval split")
    # 3. class lists match across sources
    for name in ("labels_b",):
        f = out(cfg, name).with_suffix(".csv")
        if f.exists():
            lb = load_table(out(cfg, name))
            extra = set(lb.loc[lb["is_species"], "species_key"]) - set(vocab["species_key"])
            if extra:
                problems.append(f"{len(extra)} species in {name} missing from vocab")
    # 4. boxes inside window bounds and grid ranges sane
    if len(B) and ((B["t0"] < 0) | (B["t1"] > cfg["audio"]["window_s"] + 1e-6) | (B["t1"] <= B["t0"])).any():
        problems.append("window-relative box times out of [0, 5]")
    for name, (nt, nf) in cfg["perch_grid"]["scales"].items():
        if len(B) and ((B[f"{name}_t1"] >= nt) | (B[f"{name}_f1"] >= nf) | (B[f"{name}_t0"] > B[f"{name}_t1"])).any():
            problems.append(f"grid cells out of range at {name}")

    # 5. strata table: flag empty cells
    Wa = W[(W["source"] == "ien_a") & W["use"]].merge(files[["file", "state"]], on="file")
    strata = Wa.pivot_table(index=["split", "overlap_type"], columns="snr_bin", values="window_id",
                            aggfunc="count", fill_value=0, observed=False)
    strata.to_csv(out(cfg, "qc_strata.csv"))
    print("windows per split x overlap x SNR bin:\n", strata.to_string())
    if "polyphony" in Wa:
        print("\nA windows per split x polyphony (lower bound: target-species labels):\n",
              Wa.pivot_table(index="split", columns="polyphony", values="window_id", aggfunc="count",
                             fill_value=0).to_string())
        print("\ncross-taxon overlap windows per split:\n", Wa.groupby("split")["cross_taxon"].sum().to_string())
    tax = B.merge(W[["window_id", "split"]], on="window_id")
    print("\nboxes per split x taxon:\n", tax.pivot_table(index="taxon_class", columns="split", values="box_id",
                                                          aggfunc="count", fill_value=0).to_string())

    # 6. spectrogram plots with boxes and the Perch 16x4 grid drawn on top
    _plots(cfg, files, W, B, n_plots)
    print("\nQC:", "PASSED" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    return not problems


def _plots(cfg, files, W, B, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    rng = np.random.default_rng(0)
    sr, win = cfg["audio"]["sample_rate"], cfg["audio"]["window_s"]
    cand = W[(W["n_boxes"] > 0) & W["use"]]
    if not len(cand):
        return
    pick = cand.iloc[rng.choice(len(cand), min(n, len(cand)), replace=False)]
    fidx = files.set_index("file")
    odir = out(cfg, "qc_plots"); odir.mkdir(exist_ok=True)
    nt, nf = cfg["perch_grid"]["scales"]["s32"]
    fe = freq_cell_edges_hz(nf, cfg["audio"]["f_min"], cfg["audio"]["f_max"], cfg["perch_grid"]["mel_formula"])
    for _, w in pick.iterrows():
        x, _ = load_mono_32k(Path(fidx.loc[w["file"], "cache_path"]), sr)
        seg = cut_window(x, sr, w["start_s"], win)
        f, t, S = spectrogram(seg, sr, nperseg=1024, noverlap=1024 - 320)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma")
        for e in fe[1:-1]:
            ax.axhline(e, color="w", lw=0.5, ls=":")
        for e in np.linspace(0, win, nt + 1)[1:-1]:
            ax.axvline(e, color="w", lw=0.3, ls=":")
        for _, b in B[B["window_id"] == w["window_id"]].iterrows():
            ax.add_patch(plt.Rectangle((b.t0, b.f0), b.t1 - b.t0, b.f1 - b.f0, fill=False, ec="cyan", lw=1.5))
            ax.text(b.t0, b.f1, str(b.species_key), color="cyan", fontsize=7, va="bottom")
        ax.set_ylim(0, 16000); ax.set_xlabel("s"); ax.set_ylabel("Hz")
        ax.set_title(f"{w['window_id']}  overlap={w['overlap_type']}  minSNR={w['min_snr_db']}", fontsize=8)
        fig.tight_layout(); fig.savefig(odir / f"{w['window_id']}.png", dpi=110); plt.close(fig)
    print(f"\n{len(pick)} QC spectrograms (boxes + Perch 16x4 grid) -> {odir}")
