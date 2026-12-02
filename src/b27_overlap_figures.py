"""Spectrogram figures: annotated call boxes versus what the final system predicts, for overlap examples.

Example windows are picked deterministically from b26's pairs.csv (no hand-picking):
  - same-species overlap (time + frequency), system hit  and system miss, test and test_region
  - same-species overlap where the frequency band is unknown (frogs)
  - a cross-species time-only overlap window (team overlap_type) with the lowest system recall
Each panel: 5 s spectrogram (dB), boxes coloured by species, and a side list of the labelled species with their
calibrated probability (hit = above the global threshold) and the system's top 3 other species.

Usage: python b27_overlap_figures.py <repo_preprocessing_dir> <audio_dir> <cal_dir> <overlap_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import b12_team_baselines as b12  # noqa: E402

SR, WIN = 32000, 5.0


def pick(P, W):
    ex = []
    so = P[P.group.str.startswith("same_time")].sort_values(["n_simul", "window_id"], ascending=[False, True])
    for s in ["test", "test_region"]:
        for hit in [True, False]:
            d = so[(so.split == s) & (so.group == "same_time_freq") & (so.hit == hit)]
            if len(d):
                ex.append((d.window_id.iat[0], f"{s}: same species overlapping (time+freq), {'HIT' if hit else 'MISS'}"))
    d = so[so.group == "same_time_fq?"]
    if len(d):
        ex.append((d.window_id.iat[0], f"{d.split.iat[0]}: same species overlapping, freq band unknown"))
    c = P[(P.split == "test") & (P.window_overlap_type == "time_only")]
    c = c.groupby("window_id").hit.mean().sort_values(kind="stable")
    if len(c):
        ex.append((c.index[0], "test: different species overlapping in time (team 'time_only')"))
    return ex


def main(repo, audio, cdir, odir, out):
    out.mkdir(parents=True, exist_ok=True)
    W, Y, vocab = b12.load_windows(repo)
    wid = W["window_id"].to_numpy().astype(str)
    Z = np.load(cdir / "scores.npz")["Fusion_A_cal"].astype(np.float32)
    pg = json.loads((cdir / "metrics.json").read_text())["Fusion_A_global_p"]
    P = pd.read_csv(odir / "pairs.csv")
    wb = pd.read_csv(repo / "data/processed/window_boxes.csv", usecols=["window_id", "t0", "t1", "f0", "f1", "species_key"])
    wmeta = pd.read_csv(repo / "data/processed/windows.csv", usecols=["window_id", "start_s"]).set_index("window_id")
    cidx = {int(k): i for i, k in enumerate(vocab["species_key"])}
    short = [n.split(" (")[0] for n in vocab["species_name"]]
    ex = pick(P, W)
    fig, axes = plt.subplots(len(ex), 1, figsize=(13, 3.3 * len(ex)), squeeze=False)
    cmap = plt.get_cmap("tab10")
    listing = []
    for ax, (w, title) in zip(axes[:, 0], ex):
        i = int(np.flatnonzero(wid == w)[0])
        f, st = W["file"].iat[i], float(wmeta.loc[w, "start_s"])
        x, sr = sf.read(audio / f"{f}.flac", start=int(st * SR), stop=int((st + WIN) * SR), dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        fr, t, S = spectrogram(x, sr, nperseg=1024, noverlap=768)
        ax.pcolormesh(t, fr / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma")
        b = wb[wb.window_id == w]
        labs = sorted({cidx[int(k)] for k in b.species_key if pd.notna(k) and int(k) in cidx})
        col = {j: cmap(n % 10) for n, j in enumerate(labs)}
        for _, r in b.iterrows():
            j = cidx.get(int(r.species_key), None) if pd.notna(r.species_key) else None
            ax.add_patch(Rectangle((r.t0, r.f0 / 1000), r.t1 - r.t0, (r.f1 - r.f0) / 1000, fill=False, lw=1.6,
                                   ec=col.get(j, "white")))
        p = 1 / (1 + np.exp(-Z[i]))
        txt = [f"labelled (p >= {pg} = detected):"]
        txt += [f"  {'✓' if p[j] >= pg else '✗'} {short[j]}  p={p[j]:.2f}  ({int((b.species_key == vocab['species_key'][j]).sum())} boxes)"
                for j in labs]
        others = [j for j in np.argsort(-p) if j not in labs][:3]
        txt += ["top other predictions:"] + [f"    {short[j]}  p={p[j]:.2f}" for j in others]
        for j in labs:
            ax.plot([], [], color=col[j], lw=2, label=short[j])
        ax.legend(loc="upper left", fontsize=7, framealpha=0.7)
        ax.text(1.01, 1.0, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=8, family="monospace")
        ax.set_title(f"{title}\n{w}", fontsize=9, loc="left")
        ax.set_ylabel("kHz"); ax.set_ylim(0, 16)
        listing.append({"window_id": w, "title": title, "labelled": {short[j]: round(float(p[j]), 3) for j in labs},
                        "top_other": {short[j]: round(float(p[j]), 3) for j in others}})
    axes[-1, 0].set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(out / "overlap_examples.png", dpi=110, bbox_inches="tight")
    (out / "overlap_examples.json").write_text(json.dumps(listing, indent=2, ensure_ascii=False))
    print(json.dumps(listing, indent=1, ensure_ascii=False))
    print("DONE")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:6]))
