"""Stage 14: hand-off package for the baselines.

Writes data/export/{recordings,boxes,splits}.csv, README.md and SHA256SUMS. The audio itself is the cache folder
(`paths.cache_root`, 32 kHz mono 16-bit FLAC, one file per recording); share that folder as `audio/`.

All times are seconds from the start of the original recording; all frequencies are Hz.
"""
from __future__ import annotations

import datetime
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_table, out, p


def _nested_in_same_class(bx: pd.DataFrame) -> np.ndarray:
    """True where a box lies fully inside a larger box of the same species in the same recording."""
    flag = np.zeros(len(bx), dtype=bool)
    t0, t1 = bx["t0"].to_numpy(float), bx["t1"].to_numpy(float)
    f0, f1 = bx["f_low"].to_numpy(float), bx["f_high"].to_numpy(float)
    area = (t1 - t0) * (f1 - f0)
    for _, idx in bx.groupby(["recording_id", "species_key"], dropna=False).indices.items():
        if len(idx) < 2:
            continue
        a, b = t0[idx], t1[idx]
        lo, hi = f0[idx], f1[idx]
        ar = area[idx]
        inside = ((a[:, None] >= a[None, :]) & (b[:, None] <= b[None, :]) &
                  (lo[:, None] >= lo[None, :]) & (hi[:, None] <= hi[None, :]) & (ar[:, None] < ar[None, :]))
        flag[idx] = inside.any(axis=1)
    return flag


def _sha256(path: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _latlon(cfg, files: pd.DataFrame) -> pd.DataFrame:
    """Latitude / longitude from each source's metadata.csv (NA when hidden)."""
    parts = []
    for src, s in cfg["sources"].items():
        path = p(cfg, s["metadata_csv"])
        if not path.exists():
            continue
        fc = s["cols"]["file"]
        m = pd.read_csv(path, usecols=lambda c: c in {fc, "latitude", "longitude"}, low_memory=False)
        m = m.rename(columns={fc: "file"})
        for c in ("latitude", "longitude"):
            if c not in m:
                m[c] = np.nan
        parts.append(m[["file", "latitude", "longitude"]].drop_duplicates("file"))
    if not parts:
        return pd.DataFrame({"file": files["file"], "latitude": np.nan, "longitude": np.nan})
    return pd.concat(parts).drop_duplicates("file")


def export(cfg, hash_audio: bool = True):
    dst = p(cfg, cfg["paths"]["out_root"]).parent / "export"      # data/export/
    dst.mkdir(parents=True, exist_ok=True)
    files = load_table(out(cfg, "files"))
    boxes = load_table(out(cfg, "boxes_a"))
    report = load_table(out(cfg, "cleaning_report"))
    sr = cfg["audio"]["sample_rate"]

    files = files[files["source"] == "ien_a"].reset_index(drop=True)      # Type A only (background-only files excluded)
    if "split" not in files or files["split"].isna().any():
        raise SystemExit("Run `python run.py splits` first: some recordings have no split.")
    if "cache_path" not in files:
        raise SystemExit("Run `python run.py cache` first.")

    # ---- recordings.csv
    ll = _latlon(cfg, files)
    r = files.merge(ll, on="file", how="left")
    rec = pd.DataFrame({
        "recording_id": r["file"],
        "audio_path": [f"audio/{s}/{f}.flac" for s, f in zip(r["source"], r["file"])],
        "source": r["source"], "state": r["state"], "contributor_group": r["group"],
        "recording_date": pd.to_datetime(r["date"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d"),
        "lat": r["latitude"], "lon": r["longitude"],
        "orig_sr_hz": r["orig_sr"], "duration_s": r["duration_s"].round(3),
        "split": r["split"],
        "sr_below_32k": r["orig_sr"] < sr,
        "ultrasonic": r["orig_sr"] > 96000,
        "duplicate_audio": r["md5"].duplicated(keep=False) if "md5" in r else False,
        "time_mismatch": r["time_mismatch"].fillna(False).astype(bool) if "time_mismatch" in r else False,
    })

    # ---- boxes.csv
    bx = boxes.merge(files[["file", "split"]], on="file", how="left")
    rid = bx["file"]
    sp_key = bx["species_key"].where(bx["is_species"].astype(bool))
    box = pd.DataFrame({
        "box_id": bx["box_id"], "recording_id": rid,
        "t0": bx["t0"].round(4), "t1": bx["t1"].round(4),
        "f_low": bx["f0"].round(1), "f_high": bx["f1"].round(1),
        "freq_annotated": bx["freq_annotated"].astype(bool) if "freq_annotated" in bx else True,
        "class_key": bx["species_key"],            # GBIF usageKey of the annotated taxon (species, genus, ...)
        "species_key": sp_key.astype("Int64"),     # only for species-rank boxes
        "scientific_name": bx["species_name"],
        "canonical_name": bx["canonical_name"] if "canonical_name" in bx else np.nan,
        "rank": bx["rank"],
        "taxon_class": bx["taxon_class"],
        "order": bx["order"] if "order" in bx else np.nan,
        "family": bx["family"] if "family" in bx else np.nan,
        "genus": bx["genus"] if "genus" in bx else np.nan,
        "is_species": bx["is_species"].astype(bool),
        "validation": bx["validation"],
    })
    box["class_key"] = box["class_key"].astype("Int64")
    box["nested_in_same_class"] = _nested_in_same_class(box.assign(species_key=box["class_key"]))

    # ---- splits.csv
    spl = rec[["recording_id", "split", "contributor_group"]]
    nbp = out(cfg, "noise_bank")
    if Path(str(nbp)).exists() or Path(str(nbp) + ".csv").exists() or Path(str(nbp) + ".parquet").exists():
        nb = load_table(nbp)
        nb = nb[nb["file"].isin(rec["recording_id"])].copy()
        nb["audio_path"] = [f"audio/ien_a/{f}.flac" for f in nb["file"]]
        nb["end_s"] = nb["start_s"] + 5.0
        nb[["window_id", "file", "audio_path", "split", "start_s", "end_s", "rms_dbfs", "noise_type", "checked_by_ear"]] \
            .rename(columns={"file": "recording_id"}).to_csv(dst / "noise_bank.csv", index=False)

    rec.to_csv(dst / "recordings.csv", index=False)
    box.to_csv(dst / "boxes.csv", index=False)
    spl.to_csv(dst / "splits.csv", index=False)

    # ---- README
    seed = cfg["splits"]["seed"]
    n_noise = int(len(nb)) if "nb" in locals() else 0
    per_split = (box.merge(rec[["recording_id", "split"]], on="recording_id")
                 .assign(taxon_class=lambda d: d["taxon_class"].fillna("unknown"))
                 .pivot_table(index="split", columns="taxon_class", values="box_id", aggfunc="count", fill_value=0))
    rep = report.dropna(subset=["step"]).to_string(index=False)
    teams = cfg["splits"].get("date_grouped_contributors") or []
    readme = f"""# IEN Type A hand-off for Baselines 1 and 2

Created {datetime.date.today().isoformat()} by `python run.py export`. Tables: `recordings.csv`, `boxes.csv`, `splits.csv`.
Audio: share the folder `{cfg["paths"]["cache_root"]}/` as `audio/` (layout `audio/<source>/<recording_id>.flac`).
Times are seconds from the start of the recording; frequencies are Hz.

## Audio
- Whole recordings, **32 kHz mono, 16-bit FLAC**. Channels are averaged. No normalisation, denoising, filtering or trimming.
- Resampler: `scipy.signal.resample_poly` (polyphase, anti-aliased). Samples that overshoot full scale after resampling are
  clipped at +-1; no file is rescaled.
- File names are the metadata names (`media_file_name`). The sequence numbers in the Zenodo zips differ from the metadata,
  so audio was matched on the part after the first `_` (state_date_hash). Two metadata rows (J&K, `..._6d6d523e`) point to
  byte-identical audio: flagged `duplicate_audio`, kept in the same split.
- {int((rec["orig_sr_hz"] < sr).sum())} recordings were below 32 kHz (`sr_below_32k`, cannot reach 16 kHz);
  {int((rec["orig_sr_hz"] > 96000).sum())} are ultrasonic (>96 kHz originals, `ultrasonic`).

## Boxes (cleaning, in order)
{rep}
Also: boxes with the 1-44,000 Hz placeholder are **time-only** labels: kept, `freq_annotated = False`
({int((~box["freq_annotated"]).sum())} boxes, frogs). `f_high` is clipped to 16 kHz and to each file's Nyquist.
`nested_in_same_class` marks boxes fully inside a larger box of the same species.
`class_key` is the GBIF usageKey of the annotated taxon; `species_key` is set only for species-rank boxes.

## Splits (seed {seed}, fixed; never regenerate)
- Unit: whole contributor. The held-out state(s) {cfg["splits"].get("holdout_states")} form `split = test_region`
  (all their contributors move there wholly): report it separately from `test`.
- Every contributor group and every audio hash sits in exactly one split.
- **Exception:** {len(teams)} teams hold ~97% of all frog boxes and share no frog species, so they are split by recording
  night (group = contributor | date). Same recorders and sites can then appear in train and val/test for frogs only:
  report frog results with that caveat.
- Required: each of {cfg["splits"].get("require_taxa")} has >= {cfg["splits"].get("require_min_boxes")} boxes in val and test.

Boxes per split x taxon:
```
{per_split.to_string()}
```

## Not included yet
- Type B weak labels. `noise_bank.csv` ({n_noise} windows, {n_noise * 5 / 60:.0f} min; labelled wind/rain/vehicle/human/background stretches cut from the
  Type A recordings, same split as their recording; NOT listened to yet: `checked_by_ear` is False; no insect chorus).
- Perch features: extract with the **official Kaggle Perch v2 ONNX** export agreed for the baselines, not another copy.
"""
    (dst / "README.md").write_text(readme)

    # ---- checksums
    lines = [f"{_sha256(dst / n)}  {n}" for n in ("recordings.csv", "boxes.csv", "splits.csv", "README.md") + (("noise_bank.csv",) if (dst / "noise_bank.csv").exists() else ())]
    if hash_audio:
        n = len(files)
        for i, (s, f, cp) in enumerate(zip(files["source"], files["file"], files["cache_path"])):
            cp = Path(cp)
            if cp.exists():
                lines.append(f"{_sha256(cp)}  audio/{s}/{f}.flac")
            if i % 200 == 0:
                print(f"  checksummed {i}/{n}")
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n")

    print(f"\nwrote {dst}: recordings {len(rec):,}, boxes {len(box):,}")
    print(per_split.to_string())
    print(f"flags: sr_below_32k={int(rec['sr_below_32k'].sum())} ultrasonic={int(rec['ultrasonic'].sum())} "
          f"duplicate_audio={int(rec['duplicate_audio'].sum())} time_mismatch={int(rec['time_mismatch'].sum())}; "
          f"time-only boxes={int((~box['freq_annotated']).sum())}; nested={int(box['nested_in_same_class'].sum())}")
