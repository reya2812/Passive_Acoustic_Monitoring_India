"""Stage 5: one frozen Perch 2.0 pass over every in-use window (plan F1-F6), plus a tone test that
confirms how boxes map onto the spatial grid (plan F3 / A15) instead of trusting either document."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .common import cut_window, hz_to_mel, load_mono_32k, load_table, out, p, perch_normalize


class Perch:
    """ONNX Perch 2.0 (justinchuby/Perch-onnx). Outputs: embedding (B,1536), spatial_embedding (B,16,4,1536),
    spectrogram (B,500,128), label (B,14795)."""

    def __init__(self, onnx_path, threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = [x for x in ("CUDAExecutionProvider", "CPUExecutionProvider") if x in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=prov)
        self.inp = self.sess.get_inputs()[0].name
        self.names = [o.name for o in self.sess.get_outputs()]

    def __call__(self, batch: np.ndarray) -> dict:
        res = self.sess.run(None, {self.inp: batch.astype(np.float32)})
        return dict(zip(self.names, res))


class MockPerch:
    """Shape-correct random stand-in, for testing the pipeline without the 400 MB model."""
    names = ["embedding", "spatial_embedding", "spectrogram", "label"]

    def __call__(self, batch):
        b = len(batch)
        r = np.random.default_rng(0)
        return {"embedding": r.standard_normal((b, 1536), np.float32),
                "spatial_embedding": r.standard_normal((b, 16, 4, 1536), np.float32),
                "spectrogram": r.standard_normal((b, 500, 128), np.float32),
                "label": r.standard_normal((b, 14795), np.float32)}


def extract(cfg, batch_size=32, store_spatial="boxed", mock=False, sources=None):
    """store_spatial: 'all' (~197 KB/window), 'boxed' (only windows with boxes + empty training windows),
    or 'none'. Pooled embedding and logits are always stored."""
    W = load_table(out(cfg, "windows"))
    W = W[W["use"]]
    if sources:
        W = W[W["source"].isin(sources)]
    files = load_table(out(cfg, "files")).set_index("file")
    model = MockPerch() if mock else Perch(p(cfg, cfg["paths"]["perch_onnx"]))
    sr, win = cfg["audio"]["sample_rate"], cfg["audio"]["window_s"]
    est = len(W) * (1536 * 2 + 14795 * 2 + (64 * 1536 * 2 if store_spatial != "none" else 0)) / 1e9
    print(f"{len(W):,} windows; storage upper bound ~{est:.1f} GB")

    h5path = out(cfg, "perch_features.h5")
    with h5py.File(h5path, "a") as h5:
        done = set(h5["window_id"].asstr()[:]) if "window_id" in h5 else set()
        W = W[~W["window_id"].isin(done)]
        n = len(W) + len(done)

        def ds(name, shape, dtype):
            if name not in h5:
                h5.create_dataset(name, (0, *shape), maxshape=(None, *shape), dtype=dtype,
                                  chunks=(64, *shape) if len(shape) < 3 else (1, *shape), compression="lzf")
            return h5[name]
        d_id = h5["window_id"] if "window_id" in h5 else h5.create_dataset(
            "window_id", (0,), maxshape=(None,), dtype=h5py.string_dtype())
        d_emb, d_log = ds("embedding", (1536,), "f2"), ds("logits", (14795,), "f2")
        d_sp = ds("spatial", (16, 4, 1536), "f2") if store_spatial != "none" else None
        d_sp_idx = ds("spatial_row", (), "i4")  # row in `spatial`, -1 if not stored

        cur_file, x = None, None
        buf_id, buf_w, buf_sp = [], [], []

        def flush():
            o = model(np.stack(buf_w))
            k = d_id.shape[0]
            for d, v in ((d_id, np.array(buf_id, dtype=object)), (d_emb, o["embedding"].astype("f2")),
                         (d_log, o["label"].astype("f2"))):
                d.resize(k + len(v), axis=0); d[k:] = v
            rows = np.full(len(buf_id), -1, "i4")
            if d_sp is not None and any(buf_sp):
                sel = np.where(buf_sp)[0]
                j = d_sp.shape[0]
                d_sp.resize(j + len(sel), axis=0)
                d_sp[j:] = o["spatial_embedding"][sel].astype("f2")
                rows[sel] = np.arange(j, j + len(sel))
            d_sp_idx.resize(k + len(rows), axis=0); d_sp_idx[k:] = rows
            buf_id.clear(); buf_w.clear(); buf_sp.clear()

        for i, r in enumerate(W.sort_values(["file", "start_s"]).itertuples()):
            if r.file != cur_file:
                x, _ = load_mono_32k(Path(files.loc[r.file, "cache_path"]), sr)
                cur_file = r.file
            buf_id.append(r.window_id)
            buf_w.append(perch_normalize(cut_window(x, sr, r.start_s, win)))
            buf_sp.append(store_spatial == "all" or (store_spatial == "boxed" and (r.n_boxes > 0 or r.split == "train")))
            if len(buf_w) == batch_size:
                flush()
            if i % 2000 == 0:
                print(f"  {i + len(done):,}/{n:,}")
        if buf_w:
            flush()
    print(f"features -> {h5path}")


def verify_grid(cfg):
    """Feed pure tones / clicks through Perch and read its own spectrogram output to confirm
    (a) frame hop and (b) which mel formula maps Hz -> mel bin. Fixes plan step A15 empirically."""
    model = Perch(p(cfg, cfg["paths"]["perch_onnx"]))
    a = cfg["audio"]; sr, n = a["sample_rate"], int(a["sample_rate"] * a["window_s"])
    t = np.arange(n) / sr
    freqs = np.geomspace(150, 14000, 16)
    batch = np.stack([perch_normalize(np.sin(2 * np.pi * f * t)) for f in freqs])
    spec = model(batch)["spectrogram"]
    print("spectrogram shape:", spec.shape, " spatial:", model(batch[:1])["spatial_embedding"].shape)
    obs = spec.mean(axis=1).argmax(axis=1)
    for formula in ("htk", "slaney"):
        lo, hi = hz_to_mel(a["f_min"], formula), hz_to_mel(a["f_max"], formula)
        pred = np.round((hz_to_mel(freqs, formula) - lo) / (hi - lo) * (a["n_mels"] + 1) - 1).clip(0, a["n_mels"] - 1)
        print(f"{formula:7s} mean |bin error| = {np.abs(pred - obs).mean():.2f}")
    print(pd.DataFrame({"hz": freqs.round(0), "observed_bin": obs}).to_string(index=False))
    click = np.zeros((1, n), np.float32); click[0, n // 2] = 1.0
    sp = model(click)["spectrogram"][0]
    print(f"click at 2.5 s peaks at frame {sp.sum(axis=1).argmax()} of {sp.shape[0]} "
          f"(hop ~ {2.5 / max(sp.sum(axis=1).argmax(), 1) * 1000:.1f} ms)")
    print("-> set perch_grid.mel_formula to the lower-error formula.")
