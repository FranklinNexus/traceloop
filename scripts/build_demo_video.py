"""Build the synthetic TraceLoop demo draft (1920x1080, no voice).

Regenerates annotated fixture steps with OpenCV 5, composes them into still
posters, and concatenates the posters into one H.264 mp4 with ffmpeg. The draft
is a visual skeleton; the final cut stretches scene hold times and adds TTS from
docs/narration.md.

Run from the repo root: python scripts/build_demo_video.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from evidence_loop import FixtureEvidence, InspectionAgent, annotate_fixture, generate_fixture_frames

WIDTH, HEIGHT = 1920, 1080
FPS = 30

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT.parent.parent / "outputs" / "traceloop_demo_draft.mp4"


def _blank() -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), (24, 28, 32), dtype=np.uint8)


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 1.0, color=(235, 240, 242), thickness: int = 2) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _fit(src: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = src.shape[:2]
    scale = min(max_w / w, max_h / h)
    return cv2.resize(src, (int(w * scale), int(h * scale)))


def _paste_fit(img: np.ndarray, src: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    resized = _fit(src, w, h)
    rh, rw = resized.shape[:2]
    ox = x + (w - rw) // 2
    oy = y + (h - rh) // 2
    img[oy:oy + rh, ox:ox + rw] = resized


def _cells(count: int) -> list[tuple[int, int, int, int]]:
    gap = 40
    total_w = WIDTH - 120
    cell_w = (total_w - gap * (count - 1)) // count
    max_h = 600
    cell_h = min(int(cell_w * 420 / 640), max_h)
    y0 = 260 + (max_h - cell_h) // 2
    cells = []
    for index in range(count):
        x = 60 + index * (cell_w + gap)
        cells.append((x, y0, cell_w, cell_h))
    return cells


def _annotated_steps(mode: str, count: int = 5) -> list[tuple[str, np.ndarray]]:
    frames = list(generate_fixture_frames(mode, count=count))
    run = InspectionAgent().run(frames, frame_prefix=mode)
    steps = []
    for event in run.events:
        index = int(event.frame_id.rsplit("-", 1)[-1])
        evidence = FixtureEvidence(
            frame_id=str(event.evidence["frame_id"]),
            focus_score=float(event.evidence["focus_score"]),
            alignment_score=float(event.evidence["alignment_score"]),
            connector_offset_px=float(event.evidence["connector_offset_px"]),
            led_state=str(event.evidence["led_state"]),
            defect_score=float(event.evidence["defect_score"]),
            confidence=float(event.evidence["confidence"]),
            opencv_version=str(event.evidence["opencv_version"]),
            regions=tuple(dict(region) for region in event.evidence.get("regions", [])),
        )
        rendered = annotate_fixture(frames[index], evidence, event.action.value)
        steps.append((event.action.value, rendered))
    return steps


def title_slide() -> np.ndarray:
    img = _blank()
    _text(img, "TraceLoop", (80, 320), 4.2, (80, 210, 120), 8)
    _text(img, "Evidence-driven autonomous visual inspection", (84, 440), 1.9, (235, 240, 242), 4)
    _text(img, "OpenCV 5 core | bounded agentic decisions | AWS event path", (84, 540), 1.5, (180, 200, 210), 3)
    _text(img, "synthetic fixtures only - no private hardware or data", (84, 980), 1.0, (120, 135, 145), 2)
    return img


def montage(steps: list[tuple[str, np.ndarray]], title: str, subtitle: str) -> np.ndarray:
    img = _blank()
    _text(img, title, (60, 100), 2.0, (80, 210, 120), 4)
    _text(img, subtitle, (60, 170), 1.0, (200, 210, 215), 2)
    cells = _cells(len(steps))
    for index, ((action, frame), (x, y, w, h)) in enumerate(zip(steps, cells)):
        _paste_fit(img, frame, x, y, w, h)
        _text(img, f"step {index}: {action}", (x, y + h + 45), 0.9, (120, 200, 255), 2)
    _text(img, "every decision is traceable to an OpenCV observation", (60, HEIGHT - 70), 1.0, (150, 165, 175), 2)
    return img


def arch_slide() -> np.ndarray:
    img = _blank()
    _text(img, "AWS event path (Free Tier, us-east-1)", (60, 100), 2.0, (80, 210, 120), 4)
    lines = [
        "fixture -> OpenCV 5 evidence -> API Gateway -> Lambda ingest -> SQS",
        "        -> arm64 Graviton worker -> S3 (evidence) + DynamoDB (trace)",
        "",
        "Policy comparison (deterministic synthetic set):",
        "  one-shot  f1=1.00  actions=1.00   (no evidence trail)",
        "  guardless f1=1.00  actions=3.67   (no rerun/closeup guard)",
        "  bounded   f1=1.00  actions=2.00   (TraceLoop production policy)",
        "",
        "Replay determinism=100%  |  robustness +-15%=5/5  |  escalation recall=1.00",
    ]
    y = 230
    for line in lines:
        _text(img, line, (80, y), 1.35 if line and not line.startswith("  ") else 1.1, (220, 230, 235), 2)
        y += 72
    _text(img, "zip ingest is wired routing; the Graviton worker image runs OpenCV", (60, HEIGHT - 70), 1.0, (150, 165, 175), 2)
    return img


def close_slide() -> np.ndarray:
    img = _blank()
    _text(img, "Reproducible by design", (80, 360), 2.4, (80, 210, 120), 5)
    _text(img, "pytest green  |  pinned opencv-python-headless==5.0.0.93  |  deterministic fixtures", (80, 520), 1.2, (220, 230, 235), 2)
    _text(img, "github.com/FranklinNexus/traceloop", (80, 620), 1.3, (120, 200, 255), 3)
    return img


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    candidates = [
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe",
        Path("C:/Program Files/ffmpeg/bin/ffmpeg.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise RuntimeError("ffmpeg not found")


def build(output: Path) -> None:
    scenes = [
        ("title", title_slide(), 12),
        ("pass", montage(_annotated_steps("pass"), "Pass: one-step accept", "green LED, seated connector, low defect"), 18),
        ("fault", montage(_annotated_steps("fault"), "Fault: rerun then escalate", "red LED and connector offset persist after rerun"), 24),
        ("ambiguous", montage(_annotated_steps("ambiguous"), "Ambiguous: closeup before rerun", "low focus requests a closer frame before acting"), 24),
        ("arch_eval", arch_slide(), 24),
        ("close", close_slide(), 10),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        inputs: list[str] = []
        filters: list[str] = []
        for index, (name, poster, duration) in enumerate(scenes):
            poster_path = tmp_path / f"{name}.png"
            if not cv2.imwrite(str(poster_path), poster):
                raise RuntimeError(f"could not write poster: {poster_path}")
            inputs += ["-framerate", str(FPS), "-loop", "1", "-t", str(duration), "-i", str(poster_path)]
            filters.append(f"[{index}:v]")
        concat = "".join(filters) + f"concat=n={len(scenes)}:v=1:a=0[v]"
        cmd = [_ffmpeg(), "-y", *inputs, "-filter_complex", concat, "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(output)]
        subprocess.run(cmd, check=True)
    print(f"wrote draft -> {output}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the TraceLoop demo draft mp4.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

