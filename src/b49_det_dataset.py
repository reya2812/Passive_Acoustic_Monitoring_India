"""Doc 33: spectrogram images + YOLO labels for a class-agnostic bird call detector.

Images: every 5 s grid window of val / test / test_region and the detector half of train (train recordings NOT in
b41.window_subset). Linear STFT (n_fft 1024, hop 256), log power clipped per image to [p1, p99.5], uint8,
low frequency at the bottom, resized to 640 x 320 (time x freq).
Labels (YOLO txt, class 0): call-level bird boxes (window_boxes.csv ∩ boxes_call_level.csv), clipped to the window.
Training labels drop boxes < 0.02 s or with < 30% inside the window; eval keeps all (boxes_eval.csv).
Train/val image folders hold only windows with >= 1 bird box; test/test_region/val_all/train_fit hold all windows
(for step 3 and false-box rates).

Usage: python b49_det_dataset.py <repo> <call_level.csv> <out_dir> [--workers 32]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
SR, NFFT, HOP, IW, IH, FMAX = 32000, 1024, 256, 640, 320, 16000.0


def spec_img(w, cfg=None):
    """cfg: dict(nfft, hop, iw, ih, denoise). Default = v1 (1024, 256, 640, 320, False)."""
    from scipy.signal import stft
    from PIL import Image
    c = {"nfft": NFFT, "hop": HOP, "iw": IW, "ih": IH, "denoise": False, **(cfg or {})}
    _, _, Z = stft(w, fs=SR, window="hann", nperseg=c["nfft"], noverlap=c["nfft"] - c["hop"], boundary=None, padded=False)
    P = 10 * np.log10(np.abs(Z) ** 2 + 1e-12)
    if c["denoise"]:                       # v2: remove each frequency row's median (steady noise), keep the excess
        P = np.clip(P - np.median(P, axis=1, keepdims=True), 0, None)
        lo, hi = 0.0, np.percentile(P, 99.5)
    else:
        lo, hi = np.percentile(P, 1), np.percentile(P, 99.5)
    U = (np.clip((P - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)[::-1]   # low freq at bottom
    return Image.fromarray(U).resize((c["iw"], c["ih"]), Image.BILINEAR)


def yolo_lines(bb):
    out = []
    for b in bb.itertuples():
        t0, t1 = max(b.t0, 0.0), min(b.t1, 5.0)
        f0, f1 = max(b.f0, 0.0), min(b.f1, FMAX)
        if t1 - t0 < 0.02 or b.frac_in_window < 0.3 or f1 <= f0:
            continue
        xc, w = (t0 + t1) / 10.0, (t1 - t0) / 5.0
        yc, h = 1 - (f0 + f1) / (2 * FMAX), (f1 - f0) / FMAX
        out.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return out


def job(args):
    repo, cp, rows, out, cfg = args
    sys.path.insert(0, str(repo))
    from pam.common import load_mono_32k, cut_window
    x, _ = load_mono_32k(Path(cp))
    for wid, st, folder, lab in rows:
        img = Path(out) / folder / "images" / f"{wid}.png"
        if not img.exists():
            spec_img(cut_window(x, SR, st, 5.0).astype(np.float32), cfg).save(img)
        (Path(out) / folder / "labels" / f"{wid}.txt").write_text("\n".join(lab) + ("\n" if lab else ""))
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"); ap.add_argument("calls"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--nfft", type=int, default=NFFT); ap.add_argument("--hop", type=int, default=HOP)
    ap.add_argument("--iw", type=int, default=IW); ap.add_argument("--ih", type=int, default=IH)
    ap.add_argument("--denoise", action="store_true")
    a = ap.parse_args()
    cfg = {"nfft": a.nfft, "hop": a.hop, "iw": a.iw, "ih": a.ih, "denoise": a.denoise}
    repo = Path(a.repo).resolve(); sys.path.insert(0, str(repo))
    import b12_team_baselines as b12
    from b41_split_scores import window_subset
    W, _, _ = b12.load_windows(repo)
    fit_files = set(window_subset(W).query("split == 'train'").file)
    B = pd.read_csv(repo / "data/processed/window_boxes.csv")
    C = pd.read_csv(a.calls, usecols=["box_id", "freq_annotated"])
    B = B.merge(C, on="box_id")
    B = B[B.taxon_class.isin(["Aves", "Mammalia"])]
    out = Path(a.out)
    bird = B[B.taxon_class == "Aves"]
    bb = {w: g for w, g in bird.groupby("window_id")}
    W = W.assign(fit=W.file.isin(fit_files))
    sel = []
    for r in W.itertuples():
        has = r.window_id in bb
        if r.split == "train":
            folder = ("det_train" if has else None) if not r.fit else "train_fit"
        elif r.split == "val":
            folder = "val_all"
        else:
            folder = r.split
        if folder:
            sel.append((r.window_id, r.start_s, folder, r.cache_path, has))
    S = pd.DataFrame(sel, columns=["window_id", "start_s", "folder", "cache_path", "has"])
    for f in S.folder.unique().tolist() + ["det_val"]:
        (out / f / "images").mkdir(parents=True, exist_ok=True); (out / f / "labels").mkdir(parents=True, exist_ok=True)
    B.merge(W[["window_id", "split", "file", "fit"]], on="window_id").to_csv(out / "boxes_eval.csv", index=False)
    S.to_csv(out / "windows.csv", index=False)
    tasks = []
    for cp, g in S.groupby("cache_path"):
        rows = [(w, st, f, yolo_lines(bb[w]) if w in bb else []) for w, st, f in zip(g.window_id, g.start_s, g.folder)]
        tasks.append((str(repo), cp, rows, str(out), cfg))
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k in ex.map(job, tasks, chunksize=2):
            n += k
    # det_val = val windows with >= 1 bird box (symlinks into val_all)
    for w in S[(S.folder == "val_all") & S.has].window_id:
        for sub, ext in (("images", ".png"), ("labels", ".txt")):
            d = out / "det_val" / sub / f"{w}{ext}"
            if not d.exists():
                d.symlink_to((out / "val_all" / sub / f"{w}{ext}").resolve())
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: det_train/images\nval: det_val/images\nnames:\n  0: call\n")
    # all-train variant: det_train + the train_fit windows that have a bird box
    fit_list = out / "train_fit_with_birds.txt"
    fit_list.write_text("\n".join(str((out / "train_fit" / "images" / f"{w}.png").resolve())
                                  for w in S[(S.folder == "train_fit") & S.has].window_id) + "\n")
    (out / "data_full.yaml").write_text(f"path: {out.resolve()}\ntrain: [det_train/images, {fit_list.name}]\n"
                                        f"val: det_val/images\nnames:\n  0: call\n")
    (out / "meta.json").write_text(__import__("json").dumps(cfg))
    print(S.groupby("folder").agg(n=("window_id", "size"), with_bird=("has", "sum")).to_string())
    print(f"DONE {n} windows")


if __name__ == "__main__":
    main()
