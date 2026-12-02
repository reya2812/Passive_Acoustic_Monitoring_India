"""Render the Baseline A vs B tables (markdown) straight from metrics.json, so no number is copied by hand.

Usage: python b13_report_tables.py <metrics.json> <out.md>
"""
import json
import sys
from pathlib import Path


def f(x, d=3):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def main(mpath: Path, opath: Path) -> None:
    r = json.loads(mpath.read_text())
    L = []
    models = [("Perch logits (ref.)", "Perch_logits"), ("Baseline A", "A"), ("Baseline B", "B")]

    L.append("### Main table\n")
    L.append("| Split | Model | cmAP | sample mAP | AUROC | micro F1 | macro F1 | P / R | top-1 / top-5 (single) | seen cmAP (n) | unseen cmAP (n) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in ["val", "test", "test_region"]:
        for lab, k in models:
            x = r[k][s]
            L.append(f"| {s} | {lab} | {f(x['cmAP'])} | {f(x['sample_mAP'])} | {f(x['AUROC'])} | {f(x['micro_F1'])} | "
                     f"{f(x['macro_F1'])} | {f(x['precision'], 2)} / {f(x['recall'], 2)} | "
                     f"{f(x.get('top1_single'), 2)} / {f(x.get('top5_single'), 2)} | "
                     f"{f(x['cmAP_seen'])} ({x['n_seen']}) | {f(x['cmAP_unseen'])} ({x['n_unseen']}) |")

    L.append("\n### Per taxon (test): cmAP · macro F1 (number of classes)\n")
    L.append("| Model | Birds | Frogs | Mammals | Other |")
    L.append("|---|---|---|---|---|")
    for lab, k in models:
        x = r[k]["test"]
        L.append(f"| {lab} | " + " | ".join(f"{f(x[t + '_cmAP'])} · {f(x[t + '_macroF1'])} ({x[t + '_n']})"
                                           for t in ["Aves", "Amphibia", "Mammalia", "other"]) + " |")

    for s in ["test", "test_region"]:
        L.append(f"\n### Slices ({s}): cmAP / recall at val thresholds\n")
        L.append("| Slice | windows | positives | " + " | ".join(lab for lab, _ in models) + " |")
        L.append("|---|---|---|" + "---|" * len(models))
        for key, v in r["A"][s]["slices"].items():
            if not v["positives"]:
                continue
            cells = []
            for _, k in models:
                y = r[k][s]["slices"].get(key, {})
                cells.append(f"{f(y.get('cmAP'))} / {f(y.get('recall'), 2)}")
            L.append(f"| {key} | {v['windows']} | {v['positives']} | " + " | ".join(cells) + " |")

    L.append("\n### Empty windows with at least one detection (val thresholds)\n")
    L.append("| Model | test | test_region |")
    L.append("|---|---|---|")
    for lab, k in models:
        L.append(f"| {lab} | {f(r[k]['test']['empty_windows_any_detection'], 2)} | "
                 f"{f(r[k]['test_region']['empty_windows_any_detection'], 2)} |")

    L.append("\n### B − A, bootstrap over recordings\n")
    L.append("| Split | A cmAP [95% CI] | B cmAP [95% CI] | B − A [95% CI] | P(B > A) |")
    L.append("|---|---|---|---|---|")
    for s in ["test", "test_region"]:
        b = r[f"bootstrap_{s}"]
        L.append(f"| {s} | {f(r['A'][s]['cmAP'])} [{f(b['A_ci95'][0])}, {f(b['A_ci95'][1])}] | "
                 f"{f(r['B'][s]['cmAP'])} [{f(b['B_ci95'][0])}, {f(b['B_ci95'][1])}] | "
                 f"{r['B'][s]['cmAP'] - r['A'][s]['cmAP']:+.3f} [{b['B_minus_A_ci95'][0]:+.3f}, {b['B_minus_A_ci95'][1]:+.3f}] | "
                 f"{b['P(B>A)']:.2f} |")

    L.append("\n### Same classes as Perch logits (341 mappable species): cmAP\n")
    L.append("| Split | Perch logits | A | B |")
    L.append("|---|---|---|---|")
    for s in ["val", "test", "test_region"]:
        L.append(f"| {s} | {f(r['Perch_logits'][s]['cmAP'])} | {f(r['A_on_perch_classes'][s])} | {f(r['B_on_perch_classes'][s])} |")

    p = r["protocol"]
    L.append("\n### Run details\n")
    L.append(f"- Repo commit `{p['repo_commit'][:7]}`; Perch ONNX SHA-256 `{p['perch_onnx_sha256'][:16]}…`; input: {p['input_normalisation']}.")
    L.append(f"- Head: {p['head']}. L2 grid {p['l2_grid']}, chosen on val cmAP: A = {p['l2_A']}, B = {p['l2_B']}.")
    L.append(f"- Baseline B: cost option {p['B_cost_option']}. Mixed items: {p['mixing']['mixed']:,} of {p['mixing']['items']:,} "
             f"({p['mixing']['mixed_frac']:.0%}); labels per clip {p['mixing']['labels_per_clip_A']:.2f} → {p['mixing']['labels_per_clip_B']:.2f}; "
             f"clips with ≥ 2 species {p['mixing']['clips_with_2plus_labels_A']:.1%} → {p['mixing']['clips_with_2plus_labels_B']:.1%}.")
    L.append(f"- Excluded: {p['excluded']}.")
    opath.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
