"""Subtitles: render/subtitles.json → (1) the SUBS list inside PAM_India_Animated_Video.html, (2) PAM_India_Final_Video.srt.
Run from the render folder: python3 subs.py   (then re-render the video)."""
import json, re, pathlib

here = pathlib.Path(__file__).resolve().parent
clips = json.loads((here / 'clips.json').read_text())
cues = json.loads((here / 'subtitles.json').read_text())['cues']

# clip start times in the video = recordings back to back (same lengths compose.swift and the HTML use)
html_p = here.parent / 'PAM_India_Animated_Video.html'
html = html_p.read_text()
lens = json.loads(re.search(r'const CLIPS = (\[[^\]]*\])', html).group(1))
off = [0.0]
for d in lens: off.append(off[-1] + d)

# no overlaps; keep a hair of gap between cues from the same speaker
cues = sorted(cues, key=lambda c: off[c[0] - 1] + c[1])
for i, c in enumerate(cues[:-1]):
    n = cues[i + 1]
    if off[c[0] - 1] + c[2] > off[n[0] - 1] + n[1] - 0.04:
        c[2] = off[n[0] - 1] + n[1] - 0.04 - off[c[0] - 1]
    assert len(c[3]) <= 80, ('too long for one line', c)

js = json.dumps([[c[0], round(c[1], 2), round(c[2], 2), c[3]] for c in cues], ensure_ascii=False)
html, n = re.subn(r'/\*SUBS\*/.*?/\*SUBS\*/', lambda m: '/*SUBS*/' + js + '/*SUBS*/', html, flags=re.S)
assert n == 1, 'SUBS marker not found in the HTML'
html_p.write_text(html)

def ts(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'
srt = []
for i, c in enumerate(cues, 1):
    a, b = off[c[0] - 1] + c[1], off[c[0] - 1] + c[2]
    srt.append(f'{i}\n{ts(a)} --> {ts(b)}\n{c[3]}\n')
(here.parent / 'PAM_India_Final_Video.srt').write_text('\n'.join(srt))
print(f'{len(cues)} subtitles → HTML and PAM_India_Final_Video.srt; last ends at {ts(off[cues[-1][0]-1] + cues[-1][2])}')
