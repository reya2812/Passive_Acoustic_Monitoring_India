"""Doc 22, pilot P0: is bat energy visible in the 32 kHz copies? Also holds shared helpers for P1/P2.

Band energy 11-16 kHz (dB per STFT frame, n_fft 1024, hop 512 at 32 kHz) inside the labelled bat boxes vs outside them,
per labelled ultrasonic recording. Pass: inside - outside >= 3 dB in >= 6 of 8 recordings (fixed in doc 22).

Usage: python b33_bat_p0_band_energy.py <export_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

SR, NFFT, HOP = 32000, 1024, 512
BAND = (11000.0, 16000.0)


def tables(export):
    t = export / "tables"
    r = pd.read_csv(t / "recordings.csv"); b = pd.read_csv(t / "boxes.csv")
    bats = b[b["order"] == "Chiroptera"].copy()
    return r, b, bats


def band_db(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    assert sr == SR, (path, sr)
    if x.ndim > 1:
        x = x.mean(1)
    f, t, Z = stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    m = (f >= BAND[0]) & (f <= BAND[1])
    return t, 10 * np.log10(P[m].sum(0) + 1e-12), (f, P), len(x) / SR


def in_boxes(t, boxes):
    m = np.zeros(len(t), bool)
    for t0, t1 in boxes[["t0", "t1"]].to_numpy():
        m |= (t >= t0) & (t <= t1)
    return m


def main(export, out):
    out.mkdir(parents=True, exist_ok=True); (out / "figs").mkdir(exist_ok=True)
    r, _, bats = tables(export)
    recs = sorted(set(bats.recording_id) & set(r[r.ultrasonic == True].recording_id))
    res = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(recs), 1, figsize=(12, 2.2 * len(recs)))
    for ax, rid in zip(axes, recs):
        row = r[r.recording_id == rid].iloc[0]
        t, e, (f, P), dur = band_db(export / row.audio_path)
        bx = bats[bats.recording_id == rid]
        m = in_boxes(t, bx)
        d = float(np.median(e[m]) - np.median(e[~m])) if m.any() and (~m).any() else float("nan")
        res[rid] = {"species": sorted(bx.canonical_name.unique()), "n_boxes": int(len(bx)), "frames_in": int(m.sum()),
                    "frames_out": int((~m).sum()), "median_in_db": float(np.median(e[m])),
                    "median_out_db": float(np.median(e[~m])), "diff_db": d}
        ax.pcolormesh(t, f / 1000, 10 * np.log10(P + 1e-12), shading="auto", cmap="magma",
                      vmin=np.percentile(10 * np.log10(P + 1e-12), 5), vmax=np.percentile(10 * np.log10(P + 1e-12), 99.5))
        for t0, t1, fl, fh in bx[["t0", "t1", "f_low", "f_high"]].to_numpy():
            ax.add_patch(plt.Rectangle((t0, fl / 1000), t1 - t0, (fh - fl) / 1000, fill=False, ec="cyan", lw=1))
        ax.axhline(BAND[0] / 1000, color="w", ls=":", lw=0.6)
        ax.set_ylabel("kHz"); ax.set_title(f"{rid}  {', '.join(res[rid]['species'])}  in-out {d:+.1f} dB", fontsize=8)
    axes[-1].set_xlabel("s"); fig.tight_layout(); fig.savefig(out / "figs" / "p0_bat_spectrograms.png", dpi=110)
    n_pass = sum(v["diff_db"] >= 3.0 for v in res.values())
    summary = {"band_hz": BAND, "per_recording": res, "n_recordings": len(res), "n_diff_ge_3db": int(n_pass),
               "pass_rule": ">= 3 dB in >= 6 of 8", "PASS": bool(n_pass >= 6 and len(res) == 8)}
    (out / "p0.json").write_text(json.dumps(summary, indent=2))
    for k, v in res.items():
        print(f"{k}: {v['species']} boxes {v['n_boxes']} in {v['median_in_db']:.1f} out {v['median_out_db']:.1f} diff {v['diff_db']:+.1f} dB")
    print(f"P0: {n_pass}/{len(res)} recordings >= 3 dB -> {'PASS' if summary['PASS'] else 'FAIL'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
