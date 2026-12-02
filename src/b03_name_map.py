"""Baselines, step 3: map IEN classes (GBIF usageKey) to Perch 2.0 output labels.

Order of matching, for species-level IEN classes:
  1. exact     the IEN canonical name (or its binomial, for subspecies) is a Perch label
  2. gbif      a GBIF synonym / accepted name of the IEN taxon is a Perch label
               (e.g. Cuculus varius -> Hierococcyx varius). GBIF responses are
               cached in gbif_cache.json so the map can be rebuilt offline.
  3. manual    checked by hand: genus moves GBIF does not list yet, spelling
               variants, and one lump (MANUAL below, with the reason).
Classes coarser than species (genus/family/order) are not mapped: Perch has no
such outputs, so Baseline 1a cannot score them.

Output name_map.csv: class_key, canonical_name, rank, taxon_class, n_boxes,
perch_label ('|'-separated if several), perch_idx, how.

Usage: python b03_name_map.py <boxes.csv> <perch_labels.csv> <out_dir>
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

SPECIES_RANKS = {"SPECIES", "SUBSPECIES", "FORM"}
MANUAL = {  # IEN name -> (Perch label, reason)
    "Accipiter badius": ("Tachyspiza badia", "genus split from Accipiter"),
    "Accipiter trivirgatus": ("Lophospiza trivirgata", "genus split from Accipiter"),
    "Pycnonotus priocephalus": ("Microtarsus priocephalus", "genus move"),
    "Mirafra assamica": ("Plocealauda assamica", "genus split from Mirafra"),
    "Mirafra erythroptera": ("Plocealauda erythroptera", "genus split from Mirafra"),
    "Mirafra affinis": ("Plocealauda affinis", "genus split from Mirafra"),
    "Ictinaetus malayensis": ("Ictinaetus malaiensis", "spelling variant"),
    "Corvus macrorhynchus": ("Corvus macrorhynchos", "spelling variant"),
    "Carduelis caniceps": ("Carduelis carduelis", "LUMP: caniceps treated as a subspecies of C. carduelis"),
}


def binom(n: str) -> str:
    return " ".join(str(n).split()[:2])


def gbif_names(key: int, cache: dict) -> list:
    k = str(key)
    if k in cache:
        return cache[k]

    def get(u):
        req = urllib.request.Request(u, headers={"User-Agent": "research-script"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)

    names, keys = [], [key]
    sp = get(f"https://api.gbif.org/v1/species/{key}")
    if sp.get("acceptedKey"):
        names.append(get(f"https://api.gbif.org/v1/species/{sp['acceptedKey']}").get("canonicalName", ""))
        keys.insert(0, sp["acceptedKey"])
    if sp.get("speciesKey") and sp["speciesKey"] not in keys:
        keys.append(sp["speciesKey"])
    for kk in keys:
        syn = get(f"https://api.gbif.org/v1/species/{kk}/synonyms?limit=200")
        names += [s.get("canonicalName", "") for s in syn.get("results", [])]
    time.sleep(0.1)
    cache[k] = [n for n in names if n]
    return cache[k]


def main(boxes_csv: Path, labels_csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(labels_csv).iloc[:, 0].tolist()
    idx = {l.lower(): i for i, l in enumerate(labels)}
    cache_f = out / "gbif_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}

    b = pd.read_csv(boxes_csv)
    c = (b.groupby(["class_key", "canonical_name", "rank", "taxon_class"]).size()
          .rename("n_boxes").reset_index())
    rows = []
    for r in c.itertuples():
        hits, how = [], "not_species_level"
        if r.rank in SPECIES_RANKS:
            for cand in (r.canonical_name, binom(r.canonical_name)):
                if cand.lower() in idx:
                    hits, how = [labels[idx[cand.lower()]]], "exact"; break
            if not hits and r.canonical_name in MANUAL:
                hits, how = [MANUAL[r.canonical_name][0]], "manual: " + MANUAL[r.canonical_name][1]
            if not hits:
                syn = {labels[idx[binom(n).lower()]] for n in gbif_names(int(r.class_key), cache)
                       if binom(n).lower() in idx}
                if syn:
                    hits, how = sorted(syn), "gbif_synonym"
            if not hits:
                how = "not_in_perch"
        rows.append(dict(class_key=r.class_key, canonical_name=r.canonical_name, rank=r.rank,
                         taxon_class=r.taxon_class, n_boxes=r.n_boxes,
                         perch_label="|".join(hits),
                         perch_idx="|".join(str(idx[h.lower()]) for h in hits), how=how))
    cache_f.write_text(json.dumps(cache, indent=1))
    m = pd.DataFrame(rows)
    m.to_csv(out / "name_map.csv", index=False)
    m["kind"] = m["how"].str.split(":").str[0]
    print(m.groupby("kind").agg(classes=("class_key", "size"), boxes=("n_boxes", "sum")))
    print(m.groupby(["taxon_class", m["perch_label"] != ""]).n_boxes.sum().unstack(fill_value=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
