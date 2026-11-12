"""On-the-fly mixing augmentation with label union ("label pooling").

What it does, for each training example, every time it is loaded:
  1. load clip A (5 s) and its labels
  2. with probability p_mix: pick a partner clip B from a different recording
  3. cut a random segment from B (1-5 s), centred around one of B's labelled calls
  4. paste it at a random time in A, at a random relative level (-6..+6 dB), with short fades
  5. new label = union of A's species and the species whose calls are mostly inside B's segment
     (boxes are shifted to their new times)

Nothing is written to disk. Every example has its own random generator seeded from
(seed, epoch, index), so a run is exactly reproducible and Baseline A vs B differ only in p_mix.

The core is plain numpy (`mix_pair`) so it can be read and tested on its own; `IENWindows` wraps
it as a PyTorch Dataset. Audio is returned raw (no normalisation): each model wrapper applies its
own input normalisation and resampling (Perch: mean-remove + peak 0.25 at 32 kHz).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from .common import load_table, out


# ------------------------------------------------------------------ settings
@dataclass
class MixConfig:
    p_mix: float = 0.5               # chance that an example is mixed (0 = Baseline A)
    seg_len_s: tuple = (1.0, 5.0)    # length of the segment cut from B
    rel_db: tuple = (-6.0, 6.0)      # level of B's segment relative to A (RMS)
    fade_ms: float = 20.0            # fade at segment edges, avoids clicks the model could exploit
    min_frac_inside: float = 0.5     # a B call counts if >= 50% of it is inside the segment...
    min_s_inside: float = 0.3        # ...or at least 0.3 s of it is
    partner_needs_call: bool = True  # choose B among windows that have at least one labelled call
    different_contributor: bool = True


# ------------------------------------------------------------------ core (numpy only)
def _fade(x, sr, ms):
    n = min(int(sr * ms / 1000), len(x) // 2)
    if n > 0:
        r = np.hanning(2 * n).astype(x.dtype)
        x = x.copy()
        x[:n] *= r[:n]
        x[-n:] *= r[n:]
    return x


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def mix_pair(a, boxes_a, b, boxes_b, rng, sr=32000, win_s=5.0, mc: MixConfig = MixConfig()):
    """Paste a random segment of clip b into clip a.

    a, b       : float32 arrays of win_s * sr samples
    boxes_a/_b : DataFrames with t0, t1 (s, relative to the clip), f0, f1, species_key (+ any extra cols)
    returns    : mixed audio, pooled boxes (A's + B's that fall in the segment, shifted), info dict
    """
    L = float(rng.uniform(*mc.seg_len_s))
    L = min(L, win_s)
    # segment start in B: centre it on a random labelled call of B, if B has one
    if len(boxes_b):
        bb = boxes_b.iloc[int(rng.integers(len(boxes_b)))]
        centre = (bb.t0 + bb.t1) / 2
        s_b = float(np.clip(centre - rng.uniform(0, L), 0, win_s - L))
    else:
        s_b = float(rng.uniform(0, win_s - L))
    t_a = float(rng.uniform(0, win_s - L))      # where it lands in A
    rel = float(rng.uniform(*mc.rel_db))

    seg = b[int(round(s_b * sr)):int(round(s_b * sr)) + int(round(L * sr))]
    seg = _fade(seg, sr, mc.fade_ms)
    gain = (_rms(a) / _rms(seg)) * 10 ** (rel / 20)
    mixed = a.copy()
    i0 = int(round(t_a * sr))
    seg = seg[:len(mixed) - i0]
    mixed[i0:i0 + len(seg)] += gain * seg
    peak = np.abs(mixed).max()
    if peak > 1.0:                               # avoid clipping; a pure gain, labels unaffected
        mixed /= peak

    # label pooling: which of B's calls survive the cut, and where they land in A
    kept = []
    for r in boxes_b.itertuples(index=False):
        o0, o1 = max(r.t0, s_b), min(r.t1, s_b + L)
        inside = o1 - o0
        if inside <= 0:
            continue
        if inside / max(r.t1 - r.t0, 1e-6) >= mc.min_frac_inside or inside >= mc.min_s_inside:
            d = r._asdict()
            d["t0"], d["t1"] = o0 - s_b + t_a, o1 - s_b + t_a
            d["from_partner"] = True
            kept.append(d)
    pa = boxes_a.assign(from_partner=False)
    pooled = pd.concat([pa, pd.DataFrame(kept)], ignore_index=True) if kept else pa
    info = {"seg_len_s": round(L, 3), "seg_start_b": round(s_b, 3), "paste_at_a": round(t_a, 3),
            "rel_db": round(rel, 2), "n_partner_calls_kept": len(kept)}
    return mixed.astype(np.float32), pooled, info


def multi_hot(boxes, class_index: dict, n_classes: int):
    """Window-level target: 1 for every species with a box in the clip (the union)."""
    y = np.zeros(n_classes, np.float32)
    for k in boxes["species_key"]:
        j = class_index.get(int(k)) if pd.notna(k) else None
        if j is not None:
            y[j] = 1.0
    return y


# ------------------------------------------------------------------ dataset
def _rng(seed, epoch, idx):
    """One generator per (seed, epoch, example): same mixtures every run, whatever the worker order."""
    return np.random.default_rng([int(seed), int(epoch), int(idx)])


class IENWindows:
    """PyTorch-style Dataset over the pipeline's windows. Works without torch too (plain indexing).

    split   : 'train' / 'val' / 'test' / 'test_region'
    mix     : MixConfig, or None for no mixing. Mixing is only allowed on 'train'.
    """

    def __init__(self, cfg, split="train", mix: MixConfig | None = None, seed=None, include_empty=True):
        if mix is not None and mix.p_mix > 0 and split != "train":
            raise ValueError("never augment val/test: evaluation must be on real, unmixed clips")
        self.cfg, self.split, self.mix = cfg, split, mix
        self.sr, self.win = cfg["audio"]["sample_rate"], cfg["audio"]["window_s"]
        self.seed = cfg["splits"]["seed"] if seed is None else seed
        self.epoch = 0
        W = load_table(out(cfg, "windows"))
        W = W[(W["source"] == "ien_a") & (W["split"] == split) & W["use"]]
        if not include_empty:
            W = W[W["n_boxes"] > 0]
        files = load_table(out(cfg, "files")).set_index("file")
        # rebuild audio paths from this machine's config (files.csv stores the paths of the machine that made it)
        from .common import p as _p
        root = _p(cfg, cfg["paths"]["cache_root"])
        files["cache_path"] = [str(root / sc / (Path(f).stem + ".flac")) for f, sc in zip(files.index, files["source"])]
        W = W.assign(cache_path=W["file"].map(files["cache_path"]),
                     contributor=W["file"].map(files["contributor"])).reset_index(drop=True)
        self.W = W
        B = load_table(out(cfg, "window_boxes"))
        B = B[B["window_id"].isin(W["window_id"])]
        self._boxes = {k: g.reset_index(drop=True) for k, g in B.groupby("window_id")}
        self._empty = B.iloc[:0]
        vocab = load_table(out(cfg, "species_vocab"))
        self.class_index = {int(k): int(i) for k, i in zip(vocab["species_key"], vocab["class_idx"])}
        self.n_classes = len(vocab)
        self.class_names = vocab["species_name"].tolist()
        # partner pool: training windows with a call, so pooling actually adds a label
        pool = W[W["n_boxes"] > 0] if (mix and mix.partner_needs_call) else W
        self._pool = pool.index.to_numpy()

    def set_epoch(self, epoch: int):
        """Call at the start of every epoch so each epoch gets new (but reproducible) mixtures."""
        self.epoch = epoch

    def __len__(self):
        return len(self.W)

    def _load(self, row):
        a0 = int(round(row.start_s * self.sr))
        n = int(round(self.win * self.sr))
        x, _ = sf.read(row.cache_path, start=a0, stop=a0 + n, dtype="float32", always_2d=False)
        if len(x) < n:
            x = np.pad(x, (0, n - len(x)))
        return x

    def boxes(self, window_id):
        return self._boxes.get(window_id, self._empty)

    def _partner(self, i, rng):
        row = self.W.iloc[i]
        for _ in range(20):
            j = int(self._pool[rng.integers(len(self._pool))])
            r = self.W.iloc[j]
            if r.file == row.file:
                continue
            if self.mix.different_contributor and r.contributor == row.contributor and _ < 15:
                continue
            return j
        return None

    def __getitem__(self, i):
        row = self.W.iloc[i]
        a = self._load(row)
        bx = self.boxes(row.window_id)
        info = {"mixed": False, "partner": None}
        if self.mix is not None and self.mix.p_mix > 0:
            rng = _rng(self.seed, self.epoch, i)
            if rng.random() < self.mix.p_mix:
                j = self._partner(i, rng)
                if j is not None:
                    prow = self.W.iloc[j]
                    a, bx, mi = mix_pair(a, bx, self._load(prow), self.boxes(prow.window_id), rng,
                                         self.sr, self.win, self.mix)
                    info = {"mixed": True, "partner": prow.window_id, **mi}
        y = multi_hot(bx, self.class_index, self.n_classes)
        return {"audio": a, "target": y, "boxes": bx, "window_id": row.window_id, **info}


def collate(batch):
    """For torch DataLoader: stack audio and targets; keep boxes and info as lists."""
    import torch
    return {"audio": torch.from_numpy(np.stack([b["audio"] for b in batch])),
            "target": torch.from_numpy(np.stack([b["target"] for b in batch])),
            "boxes": [b["boxes"] for b in batch],
            "window_id": [b["window_id"] for b in batch],
            "mixed": torch.tensor([b["mixed"] for b in batch])}


def make_loader(ds, batch_size=64, workers=4, shuffle=True):
    """DataLoader with a seeded shuffle, so the order of examples is reproducible too."""
    import torch
    g = torch.Generator()
    g.manual_seed(ds.seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                                       collate_fn=collate, generator=g, persistent_workers=False)


# ------------------------------------------------------------------ checks for step 1b
def preview(cfg, n=20, p_mix=1.0):
    """Write n mixed clips (wav) + spectrograms with pooled boxes and labels, for listening checks.
    Also asserts that the same seed reproduces identical audio."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    ds = IENWindows(cfg, "train", MixConfig(p_mix=p_mix), include_empty=False)
    odir = out(cfg, "aug_preview")
    odir.mkdir(exist_ok=True)
    rows = []
    idx = np.random.default_rng(0).choice(len(ds), size=min(n, len(ds)), replace=False)
    for i in idx:
        s = ds[int(i)]
        again = ds[int(i)]
        assert np.array_equal(s["audio"], again["audio"]), "same seed must give identical audio"
        names = [ds.class_names[j] for j in np.where(s["target"])[0]]
        sf.write(odir / f"{s['window_id']}_mix.wav", s["audio"], ds.sr)
        f, t, S = spectrogram(s["audio"], ds.sr, nperseg=1024, noverlap=704)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma")
        for b in s["boxes"].itertuples():
            c = "lime" if b.from_partner else "cyan"
            ax.add_patch(plt.Rectangle((b.t0, b.f0), b.t1 - b.t0, b.f1 - b.f0, fill=False, ec=c, lw=1.5))
        if s["mixed"]:
            ax.axvspan(s["paste_at_a"], s["paste_at_a"] + s["seg_len_s"], color="lime", alpha=0.08)
        ax.set_ylim(0, 16000)
        ax.set_title(f"{s['window_id']} | labels: {', '.join(names)} | rel {s.get('rel_db')} dB\n"
                     "cyan = clip A's calls, green = pasted from partner, shaded = pasted segment", fontsize=8)
        fig.tight_layout(); fig.savefig(odir / f"{s['window_id']}_mix.png", dpi=100); plt.close(fig)
        rows.append({"window_id": s["window_id"], "partner": s["partner"], "labels": "; ".join(names),
                     **{k: s.get(k) for k in ("seg_len_s", "seg_start_b", "paste_at_a", "rel_db",
                                              "n_partner_calls_kept")}})
    pd.DataFrame(rows).to_csv(odir / "preview.csv", index=False)
    ds.set_epoch(1)
    changed = sum(not np.array_equal(ds[int(i)]["audio"], IENWindows(cfg, "train", MixConfig(p_mix=p_mix),
                                                                      include_empty=False)[int(i)]["audio"])
                  for i in idx[:5])
    print(f"{len(rows)} mixed clips + spectrograms -> {odir}")
    print("reproducible with the same seed: yes;  new mixtures at epoch 1:", f"{changed}/5 clips changed")
    lab = pd.DataFrame(rows)
    print(f"mean species per mixed clip: {lab['labels'].str.count(';').add(1).mean():.2f}; "
          f"partner calls kept per mix: {lab['n_partner_calls_kept'].mean():.2f}")


def label_stats(cfg, n=500, p_mix=0.5):
    """How much does mixing change what the model sees? Species per clip, plain vs mixed, one epoch."""
    res = {}
    for name, mc in (("plain (Baseline A)", None), (f"mixed p={p_mix} (Baseline B)", MixConfig(p_mix=p_mix))):
        ds = IENWindows(cfg, "train", mc)
        idx = np.random.default_rng(0).choice(len(ds), size=min(n, len(ds)), replace=False)
        k = np.array([ds[int(i)]["target"].sum() for i in idx])
        res[name] = {"mean species/clip": round(k.mean(), 2), "0": int((k == 0).sum()), "1": int((k == 1).sum()),
                     "2": int((k == 2).sum()), "3+": int((k >= 3).sum())}
    print(pd.DataFrame(res).T.to_string())
