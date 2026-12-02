# PAM India: script for the animated video

This script was written for a 7:00 silent cut of `PAM_India_Animated_Video.html`, which the team then recorded their voices over.

> **Final version (Dec 2):** `PAM_India_Final_Video.mp4`, 6:50. It uses the five recordings (`recordings/DL1.mov` … `DL5.mov`) played back to back, with each speaker in the face-cam corner: DL1 (scenes 1–3), DL2 (4–6), DL3 (7–8), DL4 (9–11) and DL5 (12–14). Every animation now starts when its words are spoken. The times and cues below are for the original 7:00 silent cut. In the final video the scenes start at 0:00, 0:10, 0:27, 1:05, 1:35, 2:07, 2:39, 3:31, 4:31, 4:55, 5:25, 6:05, 6:32 and 6:43. To rebuild it, run `render/build.sh` (about 22 minutes). The recordings and their volume settings are listed in `render/clips.json`.
>
> **Speakers and name tags:** DL1 Vir Dang, DL2 Rohan Goyal, DL3 Reya Saigal, DL4 Aditya Arora, DL5 Vedant Kapoor. Each name shows in the bottom-left of the face cam. The tag images come from `render/tags.mjs`. Run it again (`cd render && node tags.mjs`) if a name changes.
>
> **Subtitles and voice cleanup:** the subtitle text lives in `render/subtitles.json` (seconds into each speaker's own recording). After you edit it, run `cd render && python3 subs.py`. That updates the video page and `PAM_India_Final_Video.srt`; then render again (`build.sh` runs `subs.py` for you). The subtitles sit in a single line at the bottom, left of the face cam, below all slide content. The section progress bar moved to the top to make room. Press `s` in the player to hide them.
> `render/build.sh` renders the frames with `COMPOSE=1 node render.mjs`, then runs `voice`. `voice` copies the picture and cleans the speech: low cut, Apple voice isolation, clarity EQ, gentle compression, even loudness and a peak limiter. It removes the isolation's 62 ms delay, so lips stay in sync.
>
> **Scene 8 (Reya):** when she says "this model uses two complementary views", the slide turns into our two-branch model, marked "Our original idea". Branch A sends the full clip straight to Perch. Branch B splits the clip into calls and runs Perch on each close-up (max + mean). Both branches meet in the learned fusion, which gives the 362 species scores.

**How to use this:**
- Each block below is one scene, with its start and end time in the video.
- The *[cue]* lines tell you what is moving on screen at that moment, so you can match your words to it. Do not read them out.
- Read only the plain text. **Bold** words are the ones to stress.
- About 850 words at about 150 words a minute, so you have a few seconds of slack in every scene.
- To practise, open the HTML file in a browser and press Space. The arrow keys jump between scenes.

| Section (course format) | Scenes | Time |
|---|---|---|
| 1. Introduction | 1–2 | 0:00–0:30 |
| 2. Dataset | 3 | 0:30–1:00 |
| 3. Baseline | 4–6 | 1:00–3:00 |
| 4. Innovations and results | 7–14 | 3:00–7:00 |

**Who reads what:** this is a suggestion for five speakers. Change it however you like.
- Aditya: scenes 1–3
- Reya: scenes 4–6
- Rohan: scenes 7–8
- Vir: scenes 9–11
- Vedant: scenes 12–14

---

## 1 · Title (0:00–0:12)
*[cue 0:01: "PAM India" rises into place; 0:02: "Passive Acoustic Monitoring", then "Deep Learning Project"; 0:04: names appear; 0:07: "Group 33"]*

> Hi, we are Group 33. Our project is **PAM India**: passive acoustic monitoring. Given a field recording, **which species are calling?**

## 2 · The task (0:12–0:30)
*[cue 0:13: the waveform draws, then becomes a spectrogram; 0:17: three boxes appear; 0:19: a grid of 362 dots; 0:21: three dots light up; 0:24: the metric line]*

> The **input** is five seconds of audio, here a real clip from Kerala as a **mel spectrogram**: time across, pitch up. Three birds call at once. The **output** is a yes or no for each of **362 species**. We score the ranking with **cmAP**.

## 3 · Dataset (0:30–1:00)
*[cue 0:31: four numbers count up; 0:37: five species with photos and real calls; 0:44: four facts; 0:52: the split bar]*

> Our data comes from the India Ecoacoustics Network: **1,703 ten-minute recordings** from 22 states, about **36 thousand labelled calls**, and 67 thousand five-second clips. Here are five of our species. Four things make it hard: **46 percent** of clips are empty, **half** the species have under 20 calls, **one clip in seven** has several species, and labels are incomplete. We split by volunteer and hold out **Jharkhand** as an unseen region.

## 4 · Perch 2.0 (1:00–1:40)
*[cue 1:01: audio; 1:05: log-mel; 1:10: network layers; 1:15: embedding; 1:19: classifier; 1:24: pretraining bubbles; 1:34: "Frozen"]*

> Our baseline is the closest state of the art: Google's **Perch 2.0**. Step by step: five seconds of audio becomes a **log-mel spectrogram**, 128 frequency bands by 500 time steps. An **EfficientNet-B3**, about 12 million parameters, turns that into an **embedding** of 1,536 numbers. A linear classifier then scores almost **15 thousand** classes worldwide. It was pretrained on **1.5 million recordings**, mostly Xeno-canto and iNaturalist. We keep Perch **frozen**: we never fine-tune it.

## 5 · How Perch was trained, and its score (1:40–2:20)
*[cue 1:41, 1:46, 1:51: the three losses appear one by one; 1:56: the total; 2:02: the score counts up; 2:08: ten dots, seven missed; 2:14: "the number to beat"]*

> Perch was trained with three losses. A **softmax cross-entropy** over species. **Self-distillation**, where a prototype classifier teaches the linear one. And a self-supervised **source** loss: which recording did this clip come from? Training runs in two phases. Used as it is on our data, Perch scores **0.581 cmAP** on test and 0.418 on Jharkhand. Precision is good, but recall is only **0.31**: out of every ten species present, it misses about **seven**. **This is the number we have to beat.**

## 6 · Where Perch fails (2:20–3:00)
*[cue 2:21: the bars grow one by one; 2:30: card 1, overlap; 2:37: card 2, frogs and rare species; 2:44: card 3, new region]*

> So where does Perch fail? We broke its test results into slices. Red marks the weak spots. First, **overlap**: when another species calls at the same time, recall falls to **0.16**. Second, **frogs and rare species**: recall 0.03 and 0.06, so they are almost never found. Third, the **new region**: on Jharkhand, almost a third of empty clips get a false alarm, against 6.5 percent on test. Birds and mammals are fine. Our three innovations target these gaps.

## 7 · Innovation 1: learned fusion (3:00–3:40)
*[cue 3:01: the Perch card; 3:03: our head; 3:05: both feed into Σ; 3:12: the per-species weights; 3:16: the loss; 3:22: the rare bird's bars move toward the birds' average; 3:28: the results bars]*

> Our first innovation is **learned fusion**. Perch knows birds worldwide. Our own head, a small layer trained on our data, knows Indian frogs and local calls. So for every species we learn **two non-negative weights**: how much to trust Perch, and how much to trust our head. A forest bird leans on Perch, and a frog leans on our head. The loss also pulls each species toward its taxon, so **rare species borrow** from related ones. Recall goes from **0.31 to 0.49**, F1 from 0.44 to **0.63**, and precision goes up too.

## 8 · Innovation 2: look at each call (3:40–4:15)
*[cue 3:42: boxes on the clip; 3:44: each call flies out into its own close-up; 3:48: the flow on the right; 3:56: +0.063; 4:06: "the catch"]*

> Our second idea goes after overlap directly: **look at each call on its own**. Each call gets a close-up, the same clip with everything else turned down. Perch scores each close-up, we pool with a max and a mean, and add the result to the fusion. Using the call boxes drawn by humans, this gave **plus 0.063 cmAP**, our biggest gain. But at test time there are no human boxes. **Something has to find the calls.**

## 9 · Six detectors failed (4:15–4:45)
*[cue 4:16: six detector names; 4:18: the points drop in; 4:24: recall arrow 0.17 → 0.45; 4:25: "≈ 0"; 4:28: the human-box point at top right; 4:35: the conclusion]*

> So we trained **six call detectors**: YOLO, a CRNN, RT-DETR, BirdNET, a learned combination, and a CRNN with extra data. Their recall rose from 0.17 to 0.45. But the gain for the full system stayed at **about zero** every time. Human boxes sit way up here. **Finding more calls did not help**, so recall was not the problem.

## 10 · Why (4:45–5:20)
*[cue 4:46: loud and faint calls; 4:52: the two gain bars; 5:01: confidence 5.2 vs 1.0; 5:09: the conclusion]*

> To find out why, we split the human-labelled calls into the ones a detector **found** and the ones it **missed**. The found calls were worth nothing: minus 0.008. The missed calls carried the gain: **plus 0.046**. Even before any close-up, Perch was already confident about the found calls, 5.2 against 1.0. **Detectors pick the loud, clear calls Perch already hears.** The value is in the **faint, overlapping** calls that detectors skip.

## 11 · Innovation 3: the grid (5:20–6:00)
*[cue 5:23: a window sweeps across the clip; 5:30: nine pieces; 5:31: pieces fly into Perch; 5:37: the final equation; 5:45: +0.034 with its confidence interval]*

> That gave us the fix: **drop the detector and look everywhere**. We cut every clip into one-second pieces every half second, so **nine pieces** per clip. Each piece gets the same close-up through Perch. Nothing can be skipped, and there is nothing to train. We pool the nine scores and add **BirdNET**, a bird specialist, to the same learned fusion. Compared with the same system without the grid, it adds **plus 0.034 cmAP**, and the confidence interval stays above zero.

## 12 · Results (6:00–6:40)
*[cue 6:01: the table, one row at a time; 6:11: +0.069; 6:17: the unseen region; 6:25: recall 0.31 → 0.57]*

> Here is the final model against the benchmark. cmAP goes from **0.581 to 0.650**: plus **0.069**, with a confidence interval well above zero. On **Jharkhand**, the region we never trained on, it gains **0.054**. Recall nearly doubles, from **0.31 to 0.57**, and F1 goes from 0.44 to **0.68**. The final model is best on every column except precision, where learned fusion alone is just ahead.

## 13 · Summary (6:40–6:53)
*[cue 6:40: three columns; 6:46: the rule line]*

> To sum up: learned fusion and **close-up views** worked. Detectors and source separation did not. And we **picked on validation, never on test.**

## 14 · Thank you (6:53–7:00)

> Thank you for watching. We're happy to take questions.

---

## Recording tips
- Watch the video once while reading along before you record.
- Record each scene as its own file (`s01` … `s14`). Then a retake is one scene, not the whole video. Each file must be no longer than its scene.
- Use a quiet room. Keep the phone about 20 cm from your mouth, and use the same phone for every take.
- If a scene runs long, cut the sentence in that scene that has no **bold** word.
- To check: the gaps in the video are generous, so short silences are fine. Running over is the only problem.
