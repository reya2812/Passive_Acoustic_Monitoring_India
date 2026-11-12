"""Shared helpers: config, audio I/O, Perch input normalisation, Perch grid mapping."""
from __future__ import annotations

import hashlib
import json
import re
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from scipy.signal import resample_poly

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".WAV", ".FLAC", ".MP3"}


# ---------------------------------------------------------------- config
def load_config(path="config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(Path(path).resolve().parent)
    return cfg


def p(cfg, rel) -> Path:
    """Resolve a path from the config relative to the config file."""
    rel = Path(rel)
    return rel if rel.is_absolute() else Path(cfg["_root"]) / rel


def out(cfg, name) -> Path:
    d = p(cfg, cfg["paths"]["out_root"])
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def save_table(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False)


def load_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path.with_suffix(".csv"), low_memory=False)


# ---------------------------------------------------------------- filenames
def parse_filename(name: str, regex: str) -> dict:
    m = re.match(regex, Path(name).name)
    return m.groupdict() if m else {}


def norm_name(name: str) -> str:
    """Join key for audio files: the name without its leading sequence number.

    IEN Type A metadata/annotations use sequence numbers (00001_...) that differ from the ones on the
    unzipped files (00011_...), but the state, date and hash part is identical, so we join on that.
    """
    return re.sub(r"^\d+_", "", Path(name).name)


def find_audio(audio_dir: Path) -> dict[str, Path]:
    """Map norm_name(file) -> path, searching recursively. Files have no extension in IEN Type A."""
    found = {}
    for f in sorted(audio_dir.rglob("*")):
        # IEN Type A files have no extension (they are WAV); skip hidden files and the CSVs
        if f.is_file() and not f.name.startswith(".") and (f.suffix in AUDIO_EXT or f.suffix == ""):
            k = norm_name(f.name)
            if k in found:
                if found[k].stat().st_size != f.stat().st_size:
                    raise ValueError(f"Two different files share the key {k}: {found[k].name}, {f.name}")
                print(f"note: {f.name} has the same name key and size as {found[k].name}; treating as the same recording")
                continue
            found[k] = f
    return found


def file_md5(path: Path, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- audio
def load_mono_32k(path: Path, sr_out=32000) -> tuple[np.ndarray, int]:
    """Read any file, average channels, polyphase-resample to sr_out. Returns (float32 audio, original sr).
    No loudness normalisation: the stored audio keeps its true level."""
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        import librosa  # mp3 / m4a fallback
        x, sr = librosa.load(str(path), sr=None, mono=False)
        x = np.atleast_2d(x).T.astype(np.float32)
    x = x.mean(axis=1)
    if sr != sr_out:
        g = gcd(int(sr), int(sr_out))
        x = resample_poly(x, sr_out // g, int(sr) // g).astype(np.float32)
    return x, int(sr)


def perch_normalize(w: np.ndarray, peak=0.25) -> np.ndarray:
    """Per-window input normalisation used by perch-hoplite: remove mean, scale peak to 0.25.
    A pure gain on the whole window: it does NOT change any within-window SNR, so it is safe for
    our SNR strata. Apply only at model input, never to stored audio."""
    w = w - w.mean()
    m = np.abs(w).max()
    return (w * (peak / m)).astype(np.float32) if m > 0 else w.astype(np.float32)


def window_starts(duration_s, win, hop):
    """Start times covering the whole file; the last window may run past the end (zero-padded)."""
    if duration_s <= win:
        return [0.0]
    n = int(np.ceil((duration_s - win) / hop)) + 1
    return [round(i * hop, 3) for i in range(n)]


def cut_window(x, sr, start_s, win_s):
    a = int(round(start_s * sr))
    n = int(round(win_s * sr))
    w = x[a:a + n]
    if len(w) < n:
        w = np.pad(w, (0, n - len(w)))
    return w


# ---------------------------------------------------------------- Perch grid
def hz_to_mel(f, formula="htk"):
    f = np.asarray(f, dtype=float)
    if formula == "htk":
        return 2595.0 * np.log10(1.0 + f / 700.0)
    if formula == "slaney":  # linear below 1 kHz, log above
        f_sp, min_log_hz = 200.0 / 3, 1000.0
        min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
        return np.where(f < min_log_hz, f / f_sp, min_log_mel + np.log(np.maximum(f, 1e-9) / min_log_hz) / logstep)
    raise ValueError(formula)


def mel_to_hz(m, formula="htk"):
    m = np.asarray(m, dtype=float)
    if formula == "htk":
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    if formula == "slaney":
        f_sp, min_log_hz = 200.0 / 3, 1000.0
        min_log_mel, logstep = min_log_hz / f_sp, np.log(6.4) / 27.0
        return np.where(m < min_log_mel, m * f_sp, min_log_hz * np.exp(logstep * (m - min_log_mel)))
    raise ValueError(formula)


def freq_cell_edges_hz(n_cells, f_min=60.0, f_max=16000.0, formula="htk"):
    """Hz edges of `n_cells` frequency cells, each spanning an equal number of mel bins."""
    m = np.linspace(hz_to_mel(f_min, formula), hz_to_mel(f_max, formula), n_cells + 1)
    return mel_to_hz(m, formula)


def box_to_cells(t0, t1, f0, f1, n_t, n_f, win_s=5.0, f_min=60.0, f_max=16000.0,
                 formula="htk", min_cover=0.25):
    """Return (ti0, ti1, fi0, fi1) inclusive cell ranges a box occupies, or None if it claims no cell.
    Time is linear; frequency is mel-spaced like Perch's frontend. A cell is claimed only if the box
    covers >= min_cover of it (avoids a 10 ms sliver claiming a whole 0.31 s cell)."""
    t_edges = np.linspace(0, win_s, n_t + 1)
    f_edges = freq_cell_edges_hz(n_f, f_min, f_max, formula)
    tc = (np.minimum(t1, t_edges[1:]) - np.maximum(t0, t_edges[:-1])) / np.diff(t_edges)
    fc_mel = (np.minimum(hz_to_mel(f1, formula), hz_to_mel(f_edges[1:], formula))
              - np.maximum(hz_to_mel(f0, formula), hz_to_mel(f_edges[:-1], formula))) \
        / np.diff(hz_to_mel(f_edges, formula))
    ti = np.where(tc >= min_cover)[0]
    fi = np.where(fc_mel >= min_cover)[0]
    if len(ti) == 0:  # very short call: take the cell holding its centre
        ti = np.array([min(int((t0 + t1) / 2 / win_s * n_t), n_t - 1)])
    if len(fi) == 0:  # very narrow-band call: take the cell holding its centre (in mel)
        mc = hz_to_mel((f0 + f1) / 2, formula)
        fe = hz_to_mel(f_edges, formula)
        fi = np.array([int(np.clip(np.searchsorted(fe, mc) - 1, 0, n_f - 1))])
    return int(ti.min()), int(ti.max()), int(fi.min()), int(fi.max())


def maybe_json(v):
    if isinstance(v, str) and v.strip().startswith("{"):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return {}
    return {}
