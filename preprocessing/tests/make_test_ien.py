"""Build a tiny fake IEN with the documented schema (calls at known times / bands, mixed sample rates,
stereo files, a failed box, a genus-level box, a box above 16 kHz, a duplicate B file) to test the pipeline."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
shutil.rmtree(root, ignore_errors=True)
rng = np.random.default_rng(1)
STATES = ["kerala", "karnataka", "madhyapradesh", "uttarakhand"]
SPECIES = [(2480000 + i, f"Species {i}", "SPECIES", ["Aves", "Amphibia", "Insecta", "Mammalia"][i % 4]) for i in range(12)]


def tone_call(sr, dur, f0, f1):
    t = np.arange(int(sr * dur)) / sr
    f = np.linspace(f0, f1, len(t))
    return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.hanning(len(t))


def make_file(dirp, idx, state, sr, ch, dur, n_calls, contributor):
    name = f"{idx:05d}_{state}_2025-0{1 + idx % 9}-1{idx % 9}_{rng.integers(1e8):08x}.wav"
    x = rng.standard_normal(int(sr * dur)) * 0.01
    rows = []
    for _ in range(n_calls):
        sp = SPECIES[rng.integers(len(SPECIES))]
        t0 = float(rng.uniform(0, dur - 2)); d = float(rng.uniform(0.2, 1.5))
        flo = float(rng.uniform(800, 8000)); fhi = flo + float(rng.uniform(300, 3000))
        c = tone_call(sr, d, flo + 100, fhi - 100) * rng.uniform(0.05, 0.3)
        a = int(t0 * sr); x[a:a + len(c)] += c[:len(x) - a]
        rows.append({"begin_time": round(t0, 3), "end_time": round(t0 + d, 3), "low_freq": round(flo), "high_freq": round(fhi),
                     "validation": rng.choice([1, np.nan, np.nan]), "taxa_info": json.dumps(
                         {"usageKey": sp[0], "scientificName": sp[1], "rank": sp[2], "class": sp[3],
                          "genusKey": sp[0] // 10, "familyKey": sp[0] // 100})})
    out = np.stack([x] * ch, axis=1) if ch > 1 else x
    (dirp / state).mkdir(parents=True, exist_ok=True)
    sf.write(dirp / state / name, out.astype(np.float32), sr)
    for r in rows:
        r["media_file_name"] = name
    meta = {"media_file_name": name, "author_names": contributor, "author_emails": "x@y.z",
            "media_info": json.dumps({"sample_rate": sr})}
    return rows, meta, x


# --- Type A
A = Path(root / "ien_a"); ann, meta, idx = [], [], 0
contribs = [f"Contributor {c}" for c in "ABCDEFGH"]
for i in range(28):
    st = STATES[i % 4]; con = contribs[i % 8]
    r, m, _ = make_file(A, idx, st, [44100, 48000, 32000, 22050][i % 4], 1 + i % 2, rng.uniform(20, 60), 8, con)
    ann += r; meta.append(m); idx += 1
ann[0]["validation"] = 0                                                     # failed box
ann[1]["taxa_info"] = json.dumps({"usageKey": 999, "scientificName": "Genus x", "rank": "GENUS", "class": "Aves"})
ann[2]["low_freq"], ann[2]["high_freq"] = 17000, 20000                       # above 16 kHz
ann[3]["end_time"] = ann[3]["begin_time"]                                     # zero-length
pd.DataFrame(ann).to_csv(A / "annotations.csv", index=False)
pd.DataFrame(meta).to_csv(A / "metadata.csv", index=False)

# --- Type B (one exact duplicate of an A file)
B = Path(root / "ien_b"); bann, bmeta = [], []
for i in range(10):
    st = STATES[i % 4]; con = contribs[(i + 3) % 8]
    r, m, _ = make_file(B, idx, st, 48000, 1, rng.uniform(20, 40), 3, con)
    for x in r:
        bann.append({"media_file_name": x["media_file_name"], "validation": x["validation"], "taxa_info": x["taxa_info"]})
    bmeta.append(m); idx += 1
first_a = meta[0]["media_file_name"]; st0 = first_a.split("_")[1]
dup_name = f"{idx:05d}_{st0}_2025-01-01_deadbeef.wav"
(B / st0).mkdir(parents=True, exist_ok=True)
shutil.copy(A / st0 / first_a, B / st0 / dup_name)
bmeta.append({"media_file_name": dup_name, "author_names": "Contributor A", "author_emails": "", "media_info": "{}"})
bann.append({"media_file_name": dup_name, "validation": 1, "taxa_info": ann[5]["taxa_info"]})
pd.DataFrame(bann).to_csv(B / "annotations.csv", index=False)
pd.DataFrame(bmeta).to_csv(B / "metadata.csv", index=False)

# --- background
G = Path(root / "ien_bg"); gmeta = []
for i, nt in enumerate(["wind", "traffic", "human_voice", "other"] * 3):
    st = STATES[i % 4]; con = contribs[i % 8]
    name = f"{idx:05d}_{st}_2025-02-0{1 + i % 9}_{rng.integers(1e8):08x}.wav"; idx += 1
    (G / st).mkdir(parents=True, exist_ok=True)
    sf.write(G / st / name, (rng.standard_normal(48000 * 30) * 0.05).astype(np.float32), 48000)
    gmeta.append({"media_file_name": name, "background_type": nt, "author_names": con, "author_emails": ""})
pd.DataFrame(gmeta).to_csv(G / "metadata.csv", index=False)
print(f"fake IEN written to {root}: {len(meta)} A files, {len(bmeta)} B files, {len(gmeta)} bg files")
