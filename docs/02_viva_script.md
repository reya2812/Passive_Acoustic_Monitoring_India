# Viva script: PAM India update

> Live, editable version: https://claude.ai/artifact/9HEA6xog3A1W5XadgypHai (exported 2026-11-10; the live doc is the latest).

Nov 7, 2026 · @Rohan Goyal

## The script (about 3 minutes)

**1. What the project is (20 s)**

"We are building a model that listens to forest recordings from India and tells you which animals are calling: birds, frogs, insects and mammals. Current tools like BirdNET and Perch were trained mostly on Western birds and do badly in Indian forests, where many animals call at once and there is a lot of noise."

**2. Our data (30 s)**

"We use one dataset: IEN, the India Ecoacoustics Network. It is new, about 97 hours from 25 states, 518 species, recorded and labelled by 59 volunteers. We dropped BirdCLEF and Xeno-canto because they are bird-only recordings of single calls and don't match IEN. For a fair final test we will label 2 to 4 hours ourselves, marking every single call."

**3. Novelty 1: learning from incomplete labels (40 s)**

"Each volunteer only marked the species they were interested in. So if a stretch of audio has no label, it does not mean no animal is calling. Normal training treats it as silence, which teaches the model to ignore real calls. Our method remembers which species each volunteer was looking for. Where they were looking and found nothing, we treat it as a real negative. Where they were not looking, we treat it as unknown. We also use labels that only go to genus or family, and when the model is unsure of the species it says, for example, 'unknown tree frog' instead of guessing wrong."

**4. Novelty 2: many animals at once (40 s)**

"In Indian forests a bird often sings over a frog chorus and cicadas. Existing tools give one score per species per clip, so the loudest animal wins. Our model has about 8 'slots'. Each slot finds one call and labels it, so overlapping calls each get their own answer, and the model also tells you how many animals are calling. Slots are split by group, so a loud bird can't take the slot a frog needs. All earlier work on overlapping calls is birds only; ours is across birds, frogs, insects and mammals."

**5. The model (60 s)**

"The model has four parts, and the audio flows through them in order.

- **Perch, frozen.** Perch is Google's bird-sound model, trained on about 1.5 million recordings. We feed it a 5-second clip and use it only to turn the sound into features, a kind of summary of what is in the clip. We don't retrain it, because our labelled data is small and retraining it would overfit.
- **Looking at several zoom levels.** Perch's final output is coarse: it splits the clip into only 4 frequency bands, so a bird at 3 kHz and an insect at 6 kHz land in the same band and blur together. So we also take Perch's earlier, more detailed layers and combine all three levels. That gives us a finer grid of 63 time steps by 16 frequency bands.
- **The detection head.** This is the part we train. It has about 8 slots; each slot looks at the grid, picks out one call, draws a box around it in time and frequency, and names it at four levels: species, genus, family, and group (bird, frog, insect, mammal). If it is unsure of the species, it can still give the genus or family.
- **A noise checker.** A small side part guesses the background: rain, wind, traffic, insects or quiet. We use this to adjust how confident the model should be, because the same score means less in heavy rain.

Only the small parts on top are trained, a few million parameters, so it trains on one GPU. Our two novelties live in how we train the head: the incomplete-label loss, and the slots that handle overlapping calls."

**6. Preprocessing: what is done (40 s)**

"The preprocessing pipeline is written and tested end to end on test data in the same format as IEN. It:

- cleans the labels: removes ones that failed checking, broken boxes, and sounds above 16 kHz that Perch can't hear;
- splits data by volunteer, so the same person's recordings are never in both training and testing; this stops the model cheating;
- converts all audio to one format and cuts it into 5-second clips, which is what Perch takes;
- for each clip, records how loud each call is against the background, whether calls overlap, and how many animals call at once;
- builds training mixtures by placing real IEN calls over real forest background noise, with exact labels, including mixes of several animals;
- picks about an hour of the most crowded clips for us to label fully as the test set."

**7. Status and next steps (20 s)**

"Code is ready. Next: download the full IEN data, run the pipeline, measure how BirdNET and Perch do on IEN as our baseline, and start labelling the test set. Then we train our two methods and compare."

## If they ask

| Question | Short answer |
| --- | --- |
| Isn't multi-label classification already done? | Yes, for birds. Nobody has done it across birds, frogs and insects, or reported results by type of overlap. That is our gap. |
| Why not just use BirdNET or Perch? | They score poorly in Asia and the tropics, and give one score per species per clip, so quiet overlapping calls get missed. They are our baselines. |
| Why freeze Perch? | Our labelled data is small. Training the whole model would overfit; Perch's features are already strong. |
| How do you test fairly if labels are incomplete? | On the 2–4 hours we label fully ourselves. Nothing from that set is used in training. |
| Isn't synthetic data unrealistic? | Partly. We only train on it, mix it with real audio, and test only on real recordings. |
| Why split by volunteer? | The same person uses the same recorder and site. Mixing them across train and test inflates the scores. |
| Can this be sold? | IEN is non-commercial, so this version is for research. A commercial model would need our own recordings or permission from IEN. |
| What's not done yet? | Real data isn't downloaded yet, and no training has started. The code is ready and tested. |
