"""Step 1 of preprocessing (plan steps A1-A3) for IEN Type A.

A1  Unzip every downloaded state zip into one flat folder, keeping file names
    unchanged (names are the join key). Files are MP3 without an extension.
A2  Join type_A_metadata.csv and type_A_annotations.csv on media_file_name.
A3  Drop author_emails; keep author_names only for building splits later.

Also parses the two dict-like columns (media_info, taxa_info) into plain
columns so later steps (A4 sample rate, A8 GBIF usageKey, A9 rank) can use them.
No audio is decoded, resampled or filtered here.

Usage:
    python step01_ingest_typeA.py <raw_dir> <out_dir>
"""
import ast
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd


def unzip_flat(zip_dir: Path, audio_dir: Path) -> pd.DataFrame:
    """A1: extract every zip into audio_dir with original base names."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for zp in sorted(zip_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = PurePosixPath(info.filename).name
                # Untrusted archive: refuse anything that is not a plain file name.
                if not name or name.startswith(".") or "/" in name or "\\" in name:
                    raise ValueError(f"unexpected member {info.filename!r} in {zp.name}")
                dest = audio_dir / name
                if dest.exists() and dest.stat().st_size != info.file_size:
                    raise ValueError(f"name clash with different size: {name}")
                if not dest.exists():
                    with zf.open(info) as src, open(dest, "wb") as out:
                        out.write(src.read())
                rows.append({"media_file_name": name, "zip": zp.name,
                             "bytes": info.file_size})
    return pd.DataFrame(rows)


def match_key(name: str) -> str:
    """Drop the leading running number: '00003_andhraPradesh_20240303_0d60986f'
    -> 'andhraPradesh_20240303_0d60986f'. The zips and metadata.csv number files
    differently, so the full name is NOT a safe join key (an exact match can even
    pair two different recordings)."""
    return name.split("_", 1)[1]


def parse_dict(s):
    if pd.isna(s) or s == "":
        return {}
    return ast.literal_eval(s)


def main(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    files = unzip_flat(raw_dir / "zips", out_dir / "audio")

    meta = pd.read_csv(raw_dir / "type_A_metadata.csv", keep_default_na=True)
    ann = pd.read_csv(raw_dir / "type_A_annotations.csv", keep_default_na=False,
                      na_values=[""])  # keep the literal "NA" in validation

    # A3: personal data has no modelling use.
    meta = meta.drop(columns=["author_emails"])

    # Parse media_info -> sample rate / duration (needed for A4).
    mi = meta["media_info"].map(parse_dict)
    meta["sr_khz"] = mi.map(lambda d: d.get("sampling_rate_KHz"))
    meta["duration_s"] = mi.map(lambda d: d.get("media_length_seconds"))
    meta["bit_depth"] = mi.map(lambda d: d.get("bit_depth"))
    meta["state"] = meta["media_file_name"].str.split("_").str[1]

    # Parse taxa_info -> GBIF ids and rank (needed for A8 / A9).
    ti = ann["taxa_info"].map(parse_dict)
    for col in ["usageKey", "speciesKey", "genusKey", "rank", "class",
                "order", "family", "canonicalName", "matchType"]:
        ann["gbif_" + col] = ti.map(lambda d, c=col: d.get(c))

    ann = ann.rename(columns={"notes": "box_notes"})
    meta = meta.rename(columns={"notes": "recording_notes"})

    # A2: one table of boxes with recording context.
    boxes = ann.merge(meta.drop(columns=["media_info"]), on="media_file_name",
                      how="left", validate="many_to_one", indicator=True)
    boxes = boxes.drop(columns=["taxa_info"])

    # Link audio files to metadata rows by state_date_hash, not full name.
    meta["match_key"] = meta["media_file_name"].map(match_key)
    # Same hash under two numbers = same audio annotated twice; flag it so the
    # split step keeps both rows together.
    meta["duplicate_audio"] = meta["match_key"].duplicated(keep=False)
    files = files.rename(columns={"media_file_name": "audio_file_name"})
    files["match_key"] = files["audio_file_name"].map(match_key)
    files = files.drop_duplicates("match_key")
    files = files.merge(meta[["match_key", "media_file_name"]], on="match_key",
                        how="left", validate="one_to_many")
    meta = meta.merge(files[["match_key", "audio_file_name"]].drop_duplicates(),
                      on="match_key", how="left", validate="many_to_one")
    meta["audio_present"] = meta["audio_file_name"].notna()
    boxes = boxes.merge(meta[["media_file_name", "audio_file_name", "audio_present"]],
                        on="media_file_name", how="left")
    have = set(files["audio_file_name"])

    boxes.drop(columns=["_merge"]).to_csv(out_dir / "boxes_joined.csv", index=False)
    meta.drop(columns=["media_info"]).to_csv(out_dir / "recordings.csv", index=False)
    files.to_csv(out_dir / "extracted_files.csv", index=False)

    # Summary for the report.
    pilot = boxes[boxes["audio_present"]]
    summary = {
        "recordings_in_metadata": int(len(meta)),
        "boxes_in_annotations": int(len(ann)),
        "boxes_without_metadata_row": int((boxes["_merge"] == "left_only").sum()),
        "recordings_without_boxes": int((~meta["media_file_name"].isin(ann["media_file_name"])).sum()),
        "audio_files_extracted": int(len(files)),
        "extracted_files_not_in_metadata": sorted(files.loc[files["media_file_name"].isna(), "audio_file_name"]),
        "files_whose_number_differs_from_metadata": int((files["audio_file_name"] != files["media_file_name"]).sum()),
        "pilot_recordings_missing_audio": sorted(meta.loc[meta["state"].isin(
            files["match_key"].str.split("_").str[0]) & ~meta["audio_present"], "media_file_name"]),
        "pilot_recordings_with_audio": int(meta["audio_present"].sum()),
        "pilot_boxes_with_audio": int(len(pilot)),
        "pilot_species": int(pilot["gbif_usageKey"].nunique()),
        "states_all": meta["state"].value_counts().to_dict(),
        "total_hours_all": round(float(meta["duration_s"].sum()) / 3600, 1),
        "sample_rates_khz": meta["sr_khz"].value_counts().to_dict(),
        "validation_counts": ann["validation"].astype(str).value_counts().to_dict(),
        "rank_counts": ann["gbif_rank"].value_counts(dropna=False).to_dict(),
        "class_counts": ann["gbif_class"].value_counts(dropna=False).head(10).to_dict(),
        "boxes_high_freq_above_16k": int((ann["high_freq"] > 16000).sum()),
        "boxes_low_freq_above_16k": int((ann["low_freq"] >= 16000).sum()),
        "boxes_bad_time_or_freq": int(((ann["end_time"] <= ann["begin_time"]) |
                                       (ann["low_freq"] >= ann["high_freq"]) |
                                       ann[["begin_time", "end_time", "low_freq", "high_freq"]].isna().any(axis=1)).sum()),
        "unique_author_groups": int(meta["author_names"].nunique()),
        "duplicate_audio_rows": sorted(meta.loc[meta["duplicate_audio"], "media_file_name"]),
    }
    with open(out_dir / "step01_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
