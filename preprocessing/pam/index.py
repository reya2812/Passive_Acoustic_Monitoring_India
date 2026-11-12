"""Stage 0-1: inspect raw schemas, then build clean file / box / label tables for IEN A, B and background.
Implements plan steps A1-A9, B1-B4, N1 (with fixes noted inline)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import soundfile as sf

from .common import find_audio, file_md5, load_config, norm_name, out, p, parse_filename, save_table

SPECIES_RANKS = {"SPECIES", "SUBSPECIES", "VARIETY", "FORM"}


def _parse_dict(v):
    """IEN stores taxa_info / media_info as Python-style dicts (single quotes), so try JSON then literal_eval."""
    if not isinstance(v, str) or not v.strip():
        return {}
    try:
        return json.loads(v)
    except ValueError:
        import ast
        try:
            out = ast.literal_eval(v)
            return out if isinstance(out, dict) else {}
        except (ValueError, SyntaxError):
            return {}


def _read(path):
    df = pd.read_csv(path, low_memory=False)
    # If taxa_info is stored as one JSON column, flatten it to taxa_info.<field>
    for c in list(df.columns):
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].astype(str).str.strip().str.startswith("{").mean() > 0.9:
            flat = pd.json_normalize(df[c].apply(_parse_dict))
            flat.columns = [f"{c}.{k}" for k in flat.columns]
            df = pd.concat([df.drop(columns=[c]), flat], axis=1)
    return df


def inspect(cfg):
    """Print real columns and flag every configured column that does not exist. Run this first."""
    ok = True
    for src, s in cfg["sources"].items():
        for key in ("metadata_csv", "annotations_csv"):
            if key not in s:
                continue
            path = p(cfg, s[key])
            if not path.exists():
                print(f"[{src}] {key}: MISSING {path}")
                ok = False
                continue
            df = _read(path)
            print(f"\n[{src}] {path.name}: {len(df):,} rows\n  columns: {list(df.columns)}")
            print(df.head(3).to_string(max_colwidth=40))
        cols = {}
        for key in ("metadata_csv", "annotations_csv"):
            if key in s and p(cfg, s[key]).exists():
                cols.update({c: key for c in _read(p(cfg, s[key])).columns})
        for role, name in s["cols"].items():
            if role == "drop":
                continue
            if name not in cols:
                print(f"  !! [{src}] configured column '{role}: {name}' not found -> edit config.yaml")
                ok = False
    print("\nSchema OK" if ok else "\nFix config.yaml before running `index`.")
    return ok


def _merge_meta_ann(cfg, s):
    c = s["cols"]
    meta = _read(p(cfg, s["metadata_csv"]))
    if "annotations_csv" in s and p(cfg, s["annotations_csv"]).exists():
        ann = _read(p(cfg, s["annotations_csv"]))
        dup = [x for x in meta.columns if x in ann.columns and x != c["file"]]
        df = ann.merge(meta.drop(columns=dup), on=c["file"], how="left", validate="many_to_one")
    else:
        df = meta
    df = df.drop(columns=[x for x in c.get("drop", []) if x in df.columns])  # A3: no personal data
    return df


def _contributor(v):
    if not isinstance(v, str) or not v.strip():
        return "unknown"
    names = sorted(n.strip().lower() for n in v.replace("|", ";").replace(",", ";").split(";") if n.strip())
    return ";".join(names)


def _files_table(cfg, src, s, df):
    c = s["cols"]
    audio = find_audio(p(cfg, s["audio_dir"]))
    rows = []
    for fname, g in df.groupby(c["file"]):
        path = audio.get(norm_name(fname))
        r = {"file": fname, "source": src, "path": str(path) if path else None,
             "contributor": _contributor(g[c["contributor"]].iloc[0]) if c.get("contributor") in g else "unknown"}
        r.update({k: v for k, v in parse_filename(fname, s["filename_regex"]).items() if k in ("state", "date")})
        if path is not None:
            info = sf.info(str(path))          # A4: true rate and duration from the file itself
            r.update(orig_sr=info.samplerate, channels=info.channels, duration_s=info.frames / info.samplerate)
        rows.append(r)
    files = pd.DataFrame(rows)
    files["state"] = files.get("state", pd.Series(dtype=str)).fillna("unknown").str.lower()
    return files


def build_ien_a(cfg, report):
    s = cfg["sources"]["ien_a"]; c = s["cols"]; fmax = cfg["audio"]["f_max"]
    df = _merge_meta_ann(cfg, s)
    n0 = len(df)
    files = _files_table(cfg, "ien_a", s, df)
    dur = files.set_index("file")["duration_s"]
    b = pd.DataFrame({
        "file": df[c["file"]], "t0": pd.to_numeric(df[c["begin"]], errors="coerce"),
        "t1": pd.to_numeric(df[c["end"]], errors="coerce"),
        "f0": pd.to_numeric(df[c["f_low"]], errors="coerce"), "f1": pd.to_numeric(df[c["f_high"]], errors="coerce"),
        "validation": pd.to_numeric(df[c["validation"]], errors="coerce"),
        "species_key": pd.to_numeric(df[c["species_key"]], errors="coerce").astype("Int64"),
    })
    for role in ("species_name", "rank", "taxon_class", "genus_key", "family_key"):
        b[role] = df[c[role]].values if c.get(role) in df else np.nan
    b["rank"] = b["rank"].astype(str).str.upper()
    for role, col in (("canonical_name", "taxa_info.canonicalName"), ("order", "taxa_info.order"),
                      ("family", "taxa_info.family"), ("genus", "taxa_info.genus")):
        b[role] = df[col].values if col in df else np.nan
    # IEN marks time-only labels with a placeholder 1-44,000 Hz box (all frogs from one team): keep them but flag
    b["freq_annotated"] = ~((b["f0"] <= 1) & (b["f1"] >= 40000))

    def drop(mask, reason):
        nonlocal b
        report.append({"source": "ien_a", "step": reason, "dropped": int(mask.sum())})
        b = b[~mask]

    drop(b["validation"] == 0, "A5 failed validation")                    # keep 1 and NA
    drop(b[["t0", "t1", "f0", "f1"]].isna().any(axis=1), "A6 missing time/freq")
    drop(b["t1"] <= b["t0"], "A6 end<=begin")
    drop(b["f1"] <= b["f0"], "A6 high<=low freq")
    drop(b["species_key"].isna(), "A8 missing GBIF usageKey")
    drop(b["file"].map(files.set_index("file")["path"]).isna(), "A1 audio file not found")
    sr_of = files.set_index("file")["orig_sr"]
    drop(b["f0"] >= np.minimum(b["file"].map(sr_of) / 2, fmax), "A7 entirely above 16 kHz / the file's Nyquist")
    b["f1"] = np.minimum(b["f1"], np.minimum(b["file"].map(sr_of) / 2, fmax))   # A7 clip to 16 kHz and Nyquist
    b["f0"] = b["f0"].clip(lower=0)
    d = b["file"].map(dur)
    bad = set(b.loc[b["t0"] > d + 5, "file"])      # timings misaligned with the audio: distrust the whole recording
    drop(b["file"].isin(bad), "A10 recording with boxes >5 s past the audio end (all its boxes)")
    files["time_mismatch"] = files["file"].isin(bad)
    d = b["file"].map(dur)
    drop(b["t0"] >= d, "boxes starting after file end (<=5 s)")
    b["t1"] = np.minimum(b["t1"], b["file"].map(dur))
    b["is_species"] = b["rank"].isin(SPECIES_RANKS)                      # A9
    b = b.reset_index(drop=True)
    b.insert(0, "box_id", [f"a{i:06d}" for i in range(len(b))])
    report.append({"source": "ien_a", "step": "kept boxes", "dropped": -len(b), "of": n0})
    files = files[files["file"].isin(b["file"]) | files["path"].notna()]
    files["n_boxes"] = files["file"].map(b["file"].value_counts()).fillna(0).astype(int)
    return files, b


def build_ien_b(cfg, report, files_a):
    s = cfg["sources"]["ien_b"]; c = s["cols"]
    if not p(cfg, s["metadata_csv"]).exists():
        print("ien_b: metadata not found, skipping"); return None, None
    df = _merge_meta_ann(cfg, s)
    files = _files_table(cfg, "ien_b", s, df)
    lab = pd.DataFrame({"file": df[c["file"]],
                        "validation": pd.to_numeric(df.get(c["validation"]), errors="coerce"),
                        "species_key": pd.to_numeric(df[c["species_key"]], errors="coerce").astype("Int64")})
    for role in ("species_name", "rank", "taxon_class", "genus_key", "family_key"):
        lab[role] = df[c[role]].values if c.get(role) in df else np.nan
    lab["rank"] = lab["rank"].astype(str).str.upper()
    lab["is_species"] = lab["rank"].isin(SPECIES_RANKS)
    bad_files = set(lab.loc[lab["validation"] == 0, "file"])               # B4: drop whole failed files
    report.append({"source": "ien_b", "step": "B4 files failed validation", "dropped": len(bad_files)})
    # B2: exact duplicates within B and against A, by content hash
    files = files[files["path"].notna() & ~files["file"].isin(bad_files)].copy()
    files["md5"] = [file_md5(x) for x in files["path"]]
    a_md5 = set(files_a["md5"])
    dup = files["md5"].isin(a_md5) | files["md5"].duplicated()
    report.append({"source": "ien_b", "step": "B2 duplicate of A or within B", "dropped": int(dup.sum())})
    files = files[~dup]
    lab = lab[lab["file"].isin(files["file"]) & lab["species_key"].notna()].drop_duplicates(["file", "species_key"])
    return files, lab.reset_index(drop=True)


def _noise_kind(text) -> str:
    """Map the contributors' free-text background labels to a few classes."""
    t = str(text).lower()
    for kind, keys in (("rain", ("rain", "thunder", "water", "storm")),
                       ("wind", ("wind", "leaf", "rustl", "breeze")),
                       ("vehicle", ("vehic", "car ", "bike", "truck", "plane", "traffic", "engine", "horn", "motor")),
                       ("human", ("human", "voice", "speech", "talk", "music", "people"))):
        if any(k in t for k in keys):
            return kind
    if any(k in t for k in ("backgr", "backgro", "noise", "not an organism")):
        return "background"
    return "unknown"          # unlabelled sound: may be a call, so listen before use


def build_ien_bg(cfg, report, known_md5):
    s = cfg["sources"]["ien_bg"]; c = s["cols"]
    if not p(cfg, s["metadata_csv"]).exists():
        print("ien_bg: metadata not found, skipping"); return None
    meta = _read(p(cfg, s["metadata_csv"]))
    meta = meta.drop(columns=[x for x in c.get("drop", []) if x in meta.columns])
    files = _files_table(cfg, "ien_bg", s, meta)
    # noise type per recording from its annotation labels (most specific wins)
    kinds = {}
    if "annotations_csv" in s and p(cfg, s["annotations_csv"]).exists():
        ann = pd.read_csv(p(cfg, s["annotations_csv"]), usecols=[c["file"], c["noise_type"]])
        ann["kind"] = ann[c["noise_type"]].map(_noise_kind)
        order = ["rain", "wind", "vehicle", "human", "background", "unknown"]
        for f, g in ann.groupby(c["file"]):
            kinds[f] = sorted(set(g["kind"]), key=order.index)[0]
    files["noise_type"] = files["file"].map(kinds).fillna("background")
    print("ien_bg noise types:", files["noise_type"].value_counts().to_dict())
    files = files[files["path"].notna()].copy()
    files["md5"] = [file_md5(x) for x in files["path"]]
    dup = files["md5"].isin(known_md5) | files["md5"].duplicated()
    report.append({"source": "ien_bg", "step": "duplicate of A/B or within bg", "dropped": int(dup.sum())})
    return files[~dup]


def build_index(cfg):
    report = []
    files_a, boxes = build_ien_a(cfg, report)
    files_a["md5"] = [file_md5(x) for x in files_a["path"]]
    files_b, labels_b = build_ien_b(cfg, report, files_a)
    known = set(files_a["md5"]) | (set(files_b["md5"]) if files_b is not None else set())
    files_bg = build_ien_bg(cfg, report, known)
    files = pd.concat([f for f in (files_a, files_b, files_bg) if f is not None], ignore_index=True)

    # One class vocabulary across sources (B3): species-rank GBIF keys from A, plus B-only keys flagged.
    vocab = (pd.concat([boxes.assign(src="a"), labels_b.assign(src="b") if labels_b is not None else None])
             .query("is_species")
             .groupby("species_key").agg(species_name=("species_name", "first"), taxon_class=("taxon_class", "first"),
                                         genus_key=("genus_key", "first"), family_key=("family_key", "first"),
                                         n_boxes_a=("src", lambda s: int((s == "a").sum())),
                                         n_files_b=("src", lambda s: int((s == "b").sum())))
             .reset_index())
    vocab["in_type_a"] = vocab["n_boxes_a"] > 0
    vocab = vocab.sort_values("n_boxes_a", ascending=False).reset_index(drop=True)
    vocab.insert(0, "class_idx", range(len(vocab)))

    save_table(files, out(cfg, "files"))
    save_table(boxes, out(cfg, "boxes_a"))
    if labels_b is not None:
        save_table(labels_b, out(cfg, "labels_b"))
    save_table(vocab, out(cfg, "species_vocab"))
    rep = pd.DataFrame(report)
    save_table(rep, out(cfg, "cleaning_report"))

    print(rep.to_string(index=False))
    print(f"\nfiles: {files.groupby('source').size().to_dict()}")
    print(f"boxes (A): {len(boxes):,}  species-rank: {boxes['is_species'].mean():.1%}  classes: {len(vocab)}")
    print("\nboxes per state (pick holdout_states from this):")
    st = boxes.merge(files[["file", "state", "contributor"]], on="file")
    print(st.groupby("state").agg(boxes=("box_id", "size"), files=("file", "nunique"),
                                  contributors=("contributor", "nunique")).sort_values("boxes", ascending=False).to_string())
    print("\nboxes per taxon class:\n", boxes["taxon_class"].value_counts(dropna=False).to_string())
