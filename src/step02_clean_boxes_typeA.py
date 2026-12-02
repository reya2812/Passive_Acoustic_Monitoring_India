"""Step 2 of preprocessing (plan steps A4-A9) for IEN Type A.

A4  Read each file's true sample rate, duration and channels from the audio
    header (metadata rounds rates: '44' is 44,100 Hz, '313' is 312,500 Hz).
    Recordings without local audio keep the metadata values, flagged as such.
A5  Drop boxes with validation == 0; keep 1 and NA.
A6  Drop boxes with missing/invalid times or frequencies; clip boxes that run
    past the end of the file or above its Nyquist frequency.
A7  Drop boxes lying entirely above 16 kHz; clip high_freq to 16 kHz.
A8  class_key = GBIF usageKey (synonyms already resolved upstream). Also keep
    species_key, which merges subspecies; not used as the class because it
    would merge e.g. Himalayan wolf with domestic dog.
A9  is_species = rank is SPECIES / SUBSPECIES / FORM.

Every dropped box is written out with its reason; nothing is lost silently.
No audio is decoded or resampled here (headers only).

Usage:
    python step02_clean_boxes_typeA.py <step01_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PERCH_MAX_HZ = 16_000
END_TOLERANCE_S = 0.05  # boxes ending this little past the file end are clipped silently
# A recording whose boxes start this far past its end has misaligned timings
# overall (e.g. a 600 s file with boxes at 1,900 s): drop all its boxes.
RECORDING_MISMATCH_S = 5.0
# metadata.csv rounds sample rates to whole kHz
ROUNDED_KHZ_TO_HZ = {44: 44_100, 22: 22_050, 11: 11_025, 313: 312_500}
SPECIES_RANKS = {"SPECIES", "SUBSPECIES", "FORM"}


def read_headers(rec: pd.DataFrame, audio_dir: Path) -> pd.DataFrame:
    """A4: true sample rate / duration / channels from the file itself."""
    rows = []
    for _, r in rec.iterrows():
        row = {"media_file_name": r.media_file_name}
        if r.audio_present:
            info = sf.info(str(audio_dir / r.audio_file_name))
            row.update(sr_hz=info.samplerate, duration_true_s=info.duration,
                       channels=info.channels, audio_format=info.format,
                       sr_source="file_header")
        else:
            khz = r.sr_khz
            row.update(sr_hz=ROUNDED_KHZ_TO_HZ.get(khz, khz * 1000) if pd.notna(khz) else np.nan,
                       duration_true_s=r.duration_s, channels=np.nan,
                       audio_format=None, sr_source="metadata_rounded")
        rows.append(row)
    h = pd.DataFrame(rows)
    h["nyquist_hz"] = h["sr_hz"] / 2
    h["sr_below_32k"] = h["sr_hz"] < 32_000      # no content up to 16 kHz even after resampling
    h["ultrasonic_recorder"] = h["sr_hz"] > 96_000
    return h


def main(in_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(in_dir / "recordings.csv")
    boxes = pd.read_csv(in_dir / "boxes_joined.csv", keep_default_na=False,
                        na_values=[""])

    hdr = read_headers(rec, in_dir / "audio")
    rec = rec.merge(hdr, on="media_file_name", how="left", validate="one_to_one")
    boxes = boxes.merge(hdr, on="media_file_name", how="left", validate="many_to_one")

    for c in ["begin_time", "end_time", "low_freq", "high_freq"]:
        boxes[c + "_orig"] = boxes[c]
    boxes["drop_reason"] = None
    boxes["clipped"] = ""

    def drop(mask, reason):
        m = mask & boxes["drop_reason"].isna()
        boxes.loc[m, "drop_reason"] = reason
        return int(m.sum())

    def note_clip(mask, what):
        boxes.loc[mask, "clipped"] = boxes.loc[mask, "clipped"] + what + ";"
        return int(mask.sum())

    counts = {}
    # A5
    counts["A5_failed_validation"] = drop(boxes["validation"].astype(str) == "0",
                                          "A5_failed_validation")
    # A6: missing or inverted coordinates
    coords = ["begin_time", "end_time", "low_freq", "high_freq"]
    counts["A6_missing_coord"] = drop(boxes[coords].isna().any(axis=1), "A6_missing_coord")
    counts["A6_end_le_begin"] = drop(boxes["end_time"] <= boxes["begin_time"], "A6_end_le_begin")
    counts["A6_low_ge_high"] = drop(boxes["low_freq"] >= boxes["high_freq"], "A6_low_ge_high")
    # A6: time outside the file
    dur = boxes["duration_true_s"]
    overshoot = (boxes["begin_time"] - dur).groupby(boxes["media_file_name"]).transform("max")
    rec_mismatch = overshoot > RECORDING_MISMATCH_S
    counts["A6_recording_time_mismatch"] = drop(rec_mismatch, "A6_recording_time_mismatch")
    counts["A6_starts_after_file_end"] = drop(boxes["begin_time"] >= dur, "A6_starts_after_file_end")
    keep = boxes["drop_reason"].isna()
    m = keep & (boxes["begin_time"] < 0)
    counts["clip_begin_below_0"] = note_clip(m, "begin<0")
    boxes.loc[m, "begin_time"] = 0.0
    m = keep & (boxes["end_time"] > dur)
    counts["clip_end_past_file"] = note_clip(m & (boxes["end_time"] > dur + END_TOLERANCE_S), "end>duration")
    boxes.loc[m, "end_time"] = dur[m]
    # Time-only labels: the annotator left the frequency range at the tool's
    # default (1-44,000 Hz). Keep the box, mark it, and give it the full band.
    nyq = boxes["nyquist_hz"]
    keep = boxes["drop_reason"].isna()
    no_freq = (boxes["low_freq"] <= 1) & (boxes["high_freq"] >= 40_000)
    boxes["freq_annotated"] = ~no_freq
    counts["time_only_boxes_full_band"] = int((keep & no_freq).sum())
    boxes.loc[no_freq, "low_freq"] = 0.0
    boxes.loc[no_freq, "high_freq"] = np.minimum(nyq[no_freq], PERCH_MAX_HZ)

    # A6: frequency above what the file can contain
    counts["A6_low_above_nyquist"] = drop(keep & (boxes["low_freq"] >= nyq), "A6_low_above_nyquist")
    keep = boxes["drop_reason"].isna()
    m = keep & (boxes["high_freq"] > nyq)
    counts["clip_high_above_nyquist"] = note_clip(m, "high>nyquist")
    boxes.loc[m, "high_freq"] = nyq[m]
    boxes.loc[keep & (boxes["low_freq"] < 0), "low_freq"] = 0.0
    # A7: Perch sees nothing above 16 kHz
    counts["A7_entirely_above_16k"] = drop(boxes["low_freq"] >= PERCH_MAX_HZ, "A7_entirely_above_16k")
    keep = boxes["drop_reason"].isna()
    m = keep & (boxes["high_freq"] > PERCH_MAX_HZ)
    counts["clip_high_to_16k"] = note_clip(m, "high>16k")
    boxes.loc[m, "high_freq"] = PERCH_MAX_HZ
    boxes["frac_bandwidth_kept"] = ((boxes["high_freq"] - boxes["low_freq"]) /
                                    (boxes["high_freq_orig"] - boxes["low_freq_orig"]))

    # A8 / A9
    boxes["class_key"] = boxes["gbif_usageKey"].astype("Int64")
    boxes["species_key"] = boxes["gbif_speciesKey"].astype("Int64")
    boxes["is_species"] = boxes["gbif_rank"].isin(SPECIES_RANKS) & boxes["class_key"].notna()

    clean = boxes[boxes["drop_reason"].isna()].drop(columns=["drop_reason"])
    dropped = boxes[boxes["drop_reason"].notna()]
    clean.to_csv(out_dir / "boxes_clean.csv", index=False)
    dropped.to_csv(out_dir / "boxes_dropped.csv", index=False)
    rec.to_csv(out_dir / "recordings_checked.csv", index=False)

    pilot = clean[clean["audio_present"]]
    hdr_pilot = rec[rec["audio_present"]]
    summary = {
        "boxes_in": int(len(boxes)),
        "boxes_kept": int(len(clean)),
        "boxes_dropped": int(len(dropped)),
        "steps": counts,
        "recordings_time_mismatch": sorted(boxes.loc[boxes["drop_reason"] == "A6_recording_time_mismatch",
                                                     "media_file_name"].unique()),
        "kept_freq_annotated": int(clean["freq_annotated"].sum()),
        "kept_time_only": int((~clean["freq_annotated"]).sum()),
        "kept_species_level": int(clean["is_species"].sum()),
        "kept_coarser_than_species": int((~clean["is_species"]).sum()),
        "classes_species_level": int(clean.loc[clean["is_species"], "class_key"].nunique()),
        "classes_with_ge_10_boxes": int((clean.loc[clean["is_species"], "class_key"]
                                         .value_counts() >= 10).sum()),
        "species_keys_merging_two_classes": (
            clean[clean["is_species"]].groupby("species_key")["gbif_canonicalName"]
            .agg(lambda s: sorted(set(s))).loc[lambda s: s.map(len) > 1].to_dict()),
        "recordings_sr_below_32k_all": int(rec["sr_below_32k"].sum()),
        "recordings_ultrasonic_all": int(rec["ultrasonic_recorder"].sum()),
        "pilot": {
            "recordings": int(len(hdr_pilot)),
            "boxes_kept": int(len(pilot)),
            "classes": int(pilot.loc[pilot["is_species"], "class_key"].nunique()),
            "formats": hdr_pilot["audio_format"].value_counts().to_dict(),
            "channels": hdr_pilot["channels"].value_counts().to_dict(),
            "sample_rates_hz": hdr_pilot["sr_hz"].value_counts().to_dict(),
            "max_duration_mismatch_s": float((hdr_pilot["duration_true_s"] - hdr_pilot["duration_s"]).abs().max()),
            "boxes_dropped": dropped.loc[dropped["audio_present"], "drop_reason"].value_counts().to_dict(),
        },
    }
    def str_keys(o):
        if isinstance(o, dict):
            return {str(k): str_keys(v) for k, v in o.items()}
        return o

    summary = str_keys(summary)
    with open(out_dir / "step02_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
