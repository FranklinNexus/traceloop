"""Command-line entry points for local demos and recorded inspections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import cv2

from .agent import InspectionAgent
from .demo import generate_demo_frames
from .fixture import generate_fixture_frames
from .pipeline import EvidenceLoop, InspectionConfig, inspect_image
from .vision import FixtureEvidence, annotate_fixture


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evidence-loop",
        description="Run a deterministic OpenCV evidence loop on images or video.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="generate and inspect a synthetic sequence")
    demo.add_argument("--output", type=Path, default=Path("run"))
    demo.add_argument("--frames", type=int, default=24)
    demo.add_argument("--fps", type=float, default=8.0)
    demo.add_argument("--write-video", action="store_true", help="also write annotated.mp4")

    inspect = subparsers.add_parser("inspect", help="inspect one image or a video file")
    inspect.add_argument("--input", type=Path, required=True)
    inspect.add_argument("--output", type=Path, default=Path("run"))
    inspect.add_argument("--write-video", action="store_true", help="write annotated.mp4 for video input")

    agent_demo = subparsers.add_parser("agent-demo", help="run the perception-decision-action fixture demo")
    agent_demo.add_argument("--mode", choices=("pass", "fault", "ambiguous"), default="fault")
    agent_demo.add_argument("--output", type=Path, default=Path("agent-run"))
    agent_demo.add_argument("--frames", type=int, default=5)
    return parser


def _config() -> InspectionConfig:
    # Keep defaults in one place so a future learned stage can share the same CLI.
    return InspectionConfig()


def _write_report(output: Path, results: list) -> None:
    payload = {
        "schema_version": "0.1",
        "results": [result.to_dict() for result in results],
        "summary": {
            "frames": len(results),
            "fault_frames": sum(result.status.value == "fault" for result in results),
            "watch_frames": sum(result.status.value == "watch" for result in results),
        },
    }
    (output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_video(path: Path, frames: list, fps: float) -> None:
    if not frames:
        return
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer: {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def run_demo(args: argparse.Namespace) -> int:
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    frame_dir = args.output / "frames"
    frame_dir.mkdir(exist_ok=True)
    loop = EvidenceLoop(_config())
    source_frames = list(generate_demo_frames(args.frames))
    results = []
    annotated = []
    for index, frame in enumerate(source_frames):
        result = loop.process(frame, frame_index=index, timestamp_s=index / args.fps)
        results.append(result)
        rendered = loop.annotate(frame, result)
        annotated.append(rendered)
        cv2.imwrite(str(frame_dir / f"frame_{index:04d}.png"), rendered)
    _write_report(args.output, results)
    if args.write_video:
        _write_video(args.output / "annotated.mp4", annotated, args.fps)
    print(f"processed {len(results)} frames -> {args.output / 'report.json'}")
    return 0


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def run_inspect(args: argparse.Namespace) -> int:
    args.output.mkdir(parents=True, exist_ok=True)
    loop = EvidenceLoop(_config())
    if not _is_video(args.input):
        image, result = inspect_image(args.input, loop)
        rendered = loop.annotate(image, result)
        image_path = args.output / "annotated.png"
        if not cv2.imwrite(str(image_path), rendered):
            raise RuntimeError(f"could not write image: {image_path}")
        _write_report(args.output, [result])
        print(f"processed 1 frame -> {args.output / 'report.json'}")
        return 0

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise FileNotFoundError(f"could not open video: {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 8.0
    results = []
    annotated = []
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result = loop.process(frame, frame_index=index, timestamp_s=index / fps)
            results.append(result)
            annotated.append(loop.annotate(frame, result))
            index += 1
    finally:
        capture.release()
    if not results:
        raise ValueError(f"video contained no readable frames: {args.input}")
    _write_report(args.output, results)
    if args.write_video:
        _write_video(args.output / "annotated.mp4", annotated, fps)
    print(f"processed {len(results)} frames -> {args.output / 'report.json'}")
    return 0


def run_agent_demo(args: argparse.Namespace) -> int:
    if args.frames < 2:
        raise ValueError("--frames must be at least 2")
    args.output.mkdir(parents=True, exist_ok=True)
    frame_dir = args.output / "frames"
    frame_dir.mkdir(exist_ok=True)
    frames = list(generate_fixture_frames(args.mode, count=args.frames))
    run = InspectionAgent().run(frames, frame_prefix=args.mode)
    for event in run.events:
        index = int(event.frame_id.rsplit("-", 1)[-1])
        evidence = event.evidence
        frame = frames[index]
        evidence_obj = FixtureEvidence(
            frame_id=str(evidence["frame_id"]),
            focus_score=float(evidence["focus_score"]),
            alignment_score=float(evidence["alignment_score"]),
            connector_offset_px=float(evidence["connector_offset_px"]),
            led_state=str(evidence["led_state"]),
            defect_score=float(evidence["defect_score"]),
            confidence=float(evidence["confidence"]),
            opencv_version=str(evidence["opencv_version"]),
            regions=tuple(dict(region) for region in evidence.get("regions", [])),
        )
        rendered = annotate_fixture(
            frame,
            evidence_obj,
            event.action.value,
        )
        cv2.imwrite(str(frame_dir / f"step_{event.step:02d}.png"), rendered)
    (args.output / "trace.json").write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
    print(f"outcome={run.outcome.value} steps={len(run.events)} -> {args.output / 'trace.json'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return run_demo(args)
    if args.command == "inspect":
        return run_inspect(args)
    if args.command == "agent-demo":
        return run_agent_demo(args)
    raise AssertionError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
