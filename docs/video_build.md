# TraceLoop demo video build

## What this builds

`scripts/build_demo_video.py` regenerates the OpenCV 5 annotated fixture steps and
assembles a **1080p, H.264, no-voice draft** at
`outputs/traceloop_demo_draft.mp4`.

Scenes (draft hold times in parentheses):

1. `title` (12s) - problem + one-sentence positioning.
2. `pass` (18s) - green LED / seated connector / low defect -> `accept` in 1 step.
3. `fault` (24s) - red LED + offset -> `rerun_fixture` -> `human_review`.
4. `ambiguous` (24s) - low focus -> `capture_closeup` before rerun.
5. `arch_eval` (24s) - AWS event path + three-policy comparison + replay/robustness.
6. `close` (10s) - reproducibility + repo link.

Draft length: about 1:52. It uses synthetic fixtures only; no camera, hardware, or
private data.

## Reproduce

```bash
cd work/repo
python scripts/build_demo_video.py
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height,r_frame_rate -of default=noprint_wrappers=1 outputs/../../outputs/traceloop_demo_draft.mp4
```

The script finds `ffmpeg` on PATH, then falls back to the WinGet link path.

## From draft to 4:30 final

The final submission stretches each scene's hold time and adds TTS narration.
`docs/narration.md` carries the timestamped voiceover (about 650 words) mapped to
the five-minute demo in `work/docs/demo_script.md`. Overlay timestamps in the
final cut should follow `narration.md`, not the shortened draft durations.

## Recording notes

- Keep API keys, account IDs, credentials, and private email out of the canvas.
- Use `yuv420p` and `+faststart` (already set) for broad player compatibility.
- If an AWS endpoint is unavailable, show the local OpenCV replay plus the SAM
  template; do not imply a cloud measurement that has not been run.
