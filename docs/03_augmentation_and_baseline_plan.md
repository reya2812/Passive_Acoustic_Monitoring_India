# PAM India: augmentation and baseline plan

> Live, editable version: https://claude.ai/artifact/TMh3vyKUTEyRpBWbrWxr2B (exported 2026-11-10; the live doc is the latest).

Nov 7, 2026 · @Rohan Goyal

## Summary

The TA's method is **on-the-fly mixing augmentation with label union** — a variant of *mixup* for multi-label audio. During training, a segment cut from one clip is added on top of another clip at a random time, and the new clip's label is the combined set of species from both (the "label pooling"). Nothing is saved to disk: each epoch makes fresh mixtures, reproducibly, from a fixed seed.

Names you will see for the same idea:

- **Mixup** (Zhang et al. 2018) — the original: blend two inputs and blend their labels by the same weight.
- **Additive mixing / overlay mixing with OR labels** — the version used in BirdCLEF solutions: add two clips, and the label is 1 for any species present in either. This is what the TA described.
- **Generalised mixup** — Perch 2.0's training trick: mix several clips, multi-hot labels.
- **Online (on-the-fly) augmentation** — applied inside the training loop, as opposed to building a new dataset.

The plan, in order:

1. Build the mixing step (Rohan + friend) and a shared training loop.
2. Baseline A: frozen model + small classifier, trained on plain clips.
3. Baseline B: identical, but with mixing switched on. Same seed, same everything else.
4. Repeat A and B for two or three models, not only Perch.
5. Compare on the test set, broken down by how many animals call at once; read off the shortcomings; plan fixes.

## Learn it: mixing with label pooling, step by step

**The idea in one sentence.** Sound adds up: two animals calling at once is, physically, their two waveforms added together. So we can manufacture "two animals at once" by adding two real clips, and we know the right answer because we know what was in each.

**Why it should help.** In our data most labelled clips have one species. In the forest, many have several. A model that has rarely heard overlaps learns "one loud call = the answer" and misses the quiet one. Mixing shows it thousands of overlaps it would never see otherwise.

![On-the-fly mixing with label union](figures/mixing_augmentation.png)

**What happens to each training example (every time it is loaded):**

1. **Pick the main clip (A).** A normal 5-second training clip and its species list, for example {Indian robin}.
2. **Flip a coin.** With probability *p* (we start at 0.5) we mix; otherwise A goes through unchanged. Keeping some clean clips stops the model forgetting what single calls sound like.
3. **Pick a partner clip (B).** Another training clip from a *different recording* (and ideally a different volunteer), for example one containing a frog.
4. **Cut a segment from B.** Choose a random length (1–5 s) and a random start. We prefer segments that contain at least one labelled call, otherwise there is nothing to learn from.
5. **Choose where to paste it in A.** A random start time inside A, so the overlap can be at the start, middle or end.
6. **Set the loudness.** Scale B's segment so it is between 6 dB quieter and 6 dB louder than A. This teaches the model that a quiet animal still counts. Short fades (20 ms) at the edges stop clicks the model could cheat on.
7. **Add the waveforms.** A + scaled segment of B. We add, never replace, because that is what real overlap is.
8. **Pool the labels.** The new label is the union: every species in A, plus every species whose call is mostly inside B's segment (we use at least 50% of the call, or at least 0.3 s). Example: {Indian robin} + {frog} = {Indian robin, frog}. For box labels, B's boxes are moved to their new times.
9. **Feed it to the model.** Perch (or any model) sees the mixed audio; the loss compares its output to the pooled label.

Nothing is saved. Next epoch, the same clip A gets a different partner, cut and position, so the model sees a new mixture every time.

**Label pooling, three ways.** "Pooling" means how two label lists are combined.

| Method | Rule | Example (robin + frog) | When it fits |
| --- | --- | --- | --- |
| Union / max (what we use) | Species is 1 if present in either clip | robin = 1, frog = 1 | Sound: a quieter animal is still present |
| Mixup (weighted) | Blend labels by the mixing weight | robin = 0.7, frog = 0.3 | Images, single-label tasks |
| Drop-if-quiet | Union, but drop a species whose pasted call is far below the background | frog = 0 if pasted at −20 dB | A refinement to try later |

Mixup's weighted labels would tell the model the frog is "30% present", which makes no sense for audio. That is why BirdCLEF solutions and Perch 2.0 use union labels.

**The fixed seed, and why it matters.** Mixing is random, so two runs would differ by luck. We give every example its own random number generator, seeded from (global seed, epoch, clip index). The same run always makes exactly the same mixtures, and Baseline A and B differ only in whether mixing is on. Without this, a 1% gain could just be luck.

**One cost to know about.** With a frozen model you would normally compute every clip's features once and reuse them. Mixing creates new audio every epoch, so the frozen model must run again each time. On a GPU this is minutes per epoch for IEN; on a laptop CPU it is too slow. Plan to use Colab or the Plaksha cluster for Baseline B.

## Which models to baseline

Run the same two baselines on three models: **Perch 2.0, BirdNET v2.4 and BirdMAE**, with BEATs as an optional fourth. They differ in exactly the ways that matter for us: trained on birds only vs many taxa, CNN vs transformer, supervised vs self-supervised.

| Model | Type | Input | Features | Trained on | Why include it |
| --- | --- | --- | --- | --- | --- |
| [Perch 2.0](https://arxiv.org/abs/2508.04665) | EfficientNet-B3 CNN, supervised, \~102 M params | 5 s, 32 kHz | 1,536 | \~1.5 M recordings, \~14,600 species incl. frogs, insects, mammals | Strongest general choice; only one here trained on many taxa |
| BirdNET v2.4 | EfficientNet-B0-like CNN, supervised, \~20 M | 3 s, 48 kHz | 1,024 | Mostly birds, some frogs | The tool field ecologists actually use; the practical baseline |
| BirdMAE | ViT-L transformer, self-supervised (masked autoencoder), \~300 M | 5 s, 32 kHz | 1,024 | Birds (Xeno-canto + BirdSet) | Best on the BirdSet soundscape benchmark in the 2025 review |
| BEATs (optional) | ViT-B transformer, self-supervised, \~90 M | 10 s, 16 kHz | 768 | AudioSet (general sounds) | Not bird-specific; tells us if general audio models help for insects and frogs |

Model facts are from [Perch 2.0 transfers to underwater tasks](https://arxiv.org/html/2512.03219v1) (Table 1) and the [2025 comparative review of bioacoustic foundation models](https://arxiv.org/abs/2508.01277).

**Things to know before running them.**

- BirdNET uses 3 s clips at 48 kHz, BEATs 10 s at 16 kHz. Our 5 s, 32 kHz clips must be resampled, and cut or padded per model. The mixing step works on raw audio before this, so it works for every model.
- The review found transformers (BirdMAE, BEATs) need an *attentive probe* (a small attention layer over their patch outputs) to show their full strength; a plain linear probe undersells them. Run both for those two.
- BirdCODE (2026) is a bird detector, not a feature extractor. Use it only as an off-the-shelf comparison on birds, not in the A/B test.
- Check each model's weight licence and download before committing; the reviews don't state them.

## The experiment

A fair A/B test changes one thing. Baseline A and B are identical except that mixing is off in A and on in B.

**The setup for each model.** Frozen backbone → its feature vector → one linear layer with one output per species → sigmoid. Multi-label loss: binary cross-entropy. This is a "linear probe": it measures how good the frozen features already are.

| Kept the same in A and B | Value |
| --- | --- |
| Splits | `splits` stage output, by volunteer; never changes |
| Species list | The `species_vocab` table (species-rank classes only) |
| Seed | 1404 for everything (data order, mixing, weight init) |
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4, batch 64 (tune once on A, then freeze) |
| Epochs | Same number, chosen by best validation score on A |
| Evaluation | Plain, unmixed val and test clips; never augmented |

**What we measure** (on the test split, and later on our fully labelled hour):

- **cmAP** (class-wise mean average precision): for each species, how well the model ranks clips that contain it above clips that don't; averaged over species. Our main number.
- **AUROC**: similar ranking quality; more stable for rare species.
- **Both split by polyphony** (1, 2, 3+ species in the clip) and by taxon. If mixing works, the gain should be largest on clips with 2+ species. That breakdown is the evidence, not the overall number.
- **Run each config with 3 seeds** (1404, 1405, 1406) and report mean ± spread, so a small gain can be told apart from noise.

One caution: IEN labels are incomplete, so on the IEN test split a "wrong" detection may be a real but unlabelled call. Treat IEN test scores as a first look; the fully labelled hour gives the honest number.

## Team plan

Five roles, in the order the work unblocks. Fill in names in the Owner column. Nothing in step 3 can start until steps 1 and 2 hand over their outputs.

| Step | Work | Owner | Done when |
| --- | --- | --- | --- |
| 1a | Download IEN Type A, B, background; run the preprocessing pipeline up to `windows` | Data person | `windows.csv`, `window_boxes.csv`, splits fixed and shared |
| 1b | Build the mixing step and test it by listening and on spectrograms | Rohan + friend | 20 mixed clips checked by ear; labels match what you hear; same seed gives identical clips |
| 1c | Wrap Perch 2.0 as `features = model(audio)`, on GPU, batch in / features out | Perch person | Features match the ONNX model on 5 test clips |
| 1d | Shared training + evaluation script (linear probe, cmAP, AUROC, polyphony breakdown) | Eval person | Runs end to end on fake data with random features |
| 2 | Wrap BirdNET v2.4 and BirdMAE the same way | Models person | Same interface as Perch; resampling per model handled |
| 3a | Baseline A and B on Perch, 3 seeds each | Perch person + Rohan | Table: cmAP / AUROC overall and by polyphony, A vs B |
| 3b | Baseline A and B on BirdNET and BirdMAE | Models person | Same table for each model |
| 4 | Read the results: where does each model fail (taxon, polyphony, noise, rare species)? | Everyone | One-page list of shortcomings, each with evidence |
| 5 | Pick strategies for the top 2–3 shortcomings | Everyone | Plan for the next phase |

**One rule for the team.** Every result goes in one shared results table with: model, augmentation on/off, seed, git commit, date. Runs without these can't be compared later.

## The augmentation code

The mixing step is written: `pam/augment.py` in `D:\DL Project\preprocessing`. It plugs into any training loop and any model, because it hands over raw 5-second audio plus labels, and each model's wrapper does its own resampling and normalisation.

**The three pieces, so you can read the file in order.**

1. `MixConfig` — every setting in one place: mixing chance `p_mix` (0 = Baseline A), segment length 1–5 s, relative level −6 to +6 dB, 20 ms fades, and the 50% / 0.3 s rule for keeping a partner's call.
2. `mix_pair(a, boxes_a, b, boxes_b, rng)` — the actual mixing, about 40 lines of plain numpy: steps 4–8 from the learning section. Start reading here.
3. `IENWindows` — the PyTorch dataset: loads a clip, flips the coin, picks a partner from a different recording and volunteer, calls `mix_pair`, and returns `audio`, `target` (multi-hot species vector) and the pooled `boxes`. `make_loader` adds a seeded shuffle.

**How your friend plugs it into the Perch run.**

```python
train = IENWindows(cfg, "train", MixConfig(p_mix=0.5))  # Baseline B; mix=None for A
loader = make_loader(train, batch_size=64)
for epoch in range(n_epochs):
    train.set_epoch(epoch)                  # new but reproducible mixtures each epoch
    for batch in loader:
        feats = perch(batch["audio"])       # frozen
        loss = bce(head(feats), batch["target"])
```

**What I checked (on the fake dataset).**

- Same seed gives byte-identical mixtures, including with 0 vs 2 data-loading workers.
- A new epoch gives new mixtures (5 of 5 test clips changed).
- Asking to mix val or test data raises an error.
- Species per training clip go from 1.21 (plain) to 1.77 (mixed, p = 0.5); clips with 2+ species go from 30% to 59%.
- Spectrograms show pasted calls landing inside their shifted boxes.

**Your step 1b checklist.**

- [ ] On real IEN, run `python run.py aug-preview -n 20`: it writes 20 mixed clips (`.wav`) and spectrograms with boxes (cyan = clip A's calls, green = pasted).
- [ ] Listen to all 20. For each, does the label list match what you hear? Note any where a pasted call is inaudible.
- [ ] Run `python run.py aug-stats` and record species per clip, plain vs mixed.
- [ ] Agree `p_mix` and the level range with the team before Baseline B runs; don't change them after.

## Shortcomings to expect, and what to try next

These are predictions to check against the baseline results, not conclusions. Each has a fix ready if the evidence shows it.

| Likely shortcoming | How we would see it | What to try |
| --- | --- | --- |
| Pasted segment brings its own background, leaving a visible "edge" the model can learn instead of the call (it shows as a brighter band in the preview spectrograms) | Big gain on mixed training clips, little on real test clips | Longer crossfades; paste full 5 s more often; band-pass the segment to the call's band |
| Inaudible pasted calls still labelled present (at −6 dB under a loud clip) | Precision drops on quiet species | Drop-if-quiet pooling: remove a label when its call ends up far below the background |
| Incomplete IEN labels: clip A may contain unlabelled calls, so the union is still missing some | Many "false positives" that are real calls when you listen | The contributor-aware loss from our main novelty |
| One label per clip hides *where* the calls are; the linear probe cannot separate two calls | Gains stop at 2 species; 3+ stays poor | The multi-scale head and the slot-based (set prediction) head |
| Frogs, insects, mammals score far below birds | Taxon breakdown | Compare Perch 2.0 (multi-taxa) vs bird-only models; more mixing across taxa |
| Mixing helps one model but not another | A/B gap differs by model | Tells us which backbone to build on; that is the point of running three |

The baseline phase ends with a one-page list like this one, but filled with our own numbers. That list decides what the team builds next.
