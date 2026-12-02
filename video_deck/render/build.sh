#!/bin/sh
# Rebuilds ../PAM_India_Final_Video.mp4 (about 22 minutes):
#   1. renders the animation frame by frame, with the five recordings (../recordings/DL1-5.mov) in the face-cam corner,
#      the speakers' name tags and the subtitles;
#   2. cleans the voice track (Apple voice isolation, EQ, even loudness) and keeps lips in sync.
# Needs macOS with Xcode command-line tools (swiftc), Node 22+ and Playwright's Chromium (npx playwright install chromium).
set -e
cd "$(dirname "$0")"
[ -x compose ] || swiftc -O compose.swift -o compose
[ -x voice ] || swiftc -O voice.swift -o voice
[ -x encode ] || swiftc -O encode.swift -o encode
python3 subs.py
COMPOSE=1 node render.mjs ../PAM_India_Final_Video_raw.mp4 30
./voice ../PAM_India_Final_Video_raw.mp4 ../PAM_India_Final_Video.mp4
rm ../PAM_India_Final_Video_raw.mp4
echo "done: video_deck/PAM_India_Final_Video.mp4"
