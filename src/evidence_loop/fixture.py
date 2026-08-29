"""Deterministic electronics-fixture frames for demos and regression tests."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np


def generate_fixture_frames(
    mode: str = "fault",
    *,
    count: int = 5,
    width: int = 640,
    height: int = 420,
) -> Iterator[np.ndarray]:
    """Yield reproducible BGR frames for the agentic inspection loop.

    ``pass`` is a seated connector with a green status LED, ``fault`` has a
    red LED and a displaced connector, and ``ambiguous`` starts blurred before
    returning a clear fault frame. The fixtures are intentionally synthetic so
    judges can reproduce the trace without private hardware or data.
    """

    if mode not in {"pass", "fault", "ambiguous"}:
        raise ValueError("mode must be pass, fault, or ambiguous")
    if count < 2:
        raise ValueError("count must be at least 2")
    if width < 320 or height < 240:
        raise ValueError("fixture dimensions are too small")

    rng = np.random.default_rng(23)
    for index in range(count):
        frame = np.full((height, width, 3), (28, 34, 39), dtype=np.uint8)
        # Work surface and fixture outline.
        cv2.rectangle(frame, (36, 28), (width - 36, height - 28), (92, 104, 112), 3)
        cv2.rectangle(frame, (80, 68), (width - 80, height - 70), (58, 69, 75), -1)
        cv2.rectangle(frame, (80, 68), (width - 80, height - 70), (145, 157, 163), 2)
        # Board and connector. A cyan connector is easy to measure in HSV.
        cv2.rectangle(frame, (170, 132), (470, 300), (76, 84, 88), -1)
        cv2.rectangle(frame, (170, 132), (470, 300), (188, 194, 196), 2)
        connector_x = 292
        if mode == "fault":
            connector_x += 38
        cv2.rectangle(frame, (connector_x, 112), (connector_x + 56, 148), (210, 228, 42), -1)
        cv2.rectangle(frame, (connector_x, 112), (connector_x + 56, 148), (240, 246, 246), 2)
        # LED state: green pass or red fault.
        led = (40, 210, 70) if mode == "pass" else (45, 45, 220)
        cv2.circle(frame, (225, 184), 18, led, -1)
        cv2.circle(frame, (225, 184), 22, (220, 230, 230), 2)
        # A localized scratch makes the failure evidence visually obvious.
        if mode == "fault":
            cv2.line(frame, (205, 230), (430, 282), (235, 235, 235), 5)
            cv2.line(frame, (205, 236), (430, 288), (35, 35, 35), 2)
        noise = rng.normal(0.0, 1.0, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        if mode == "ambiguous" and index == 0:
            frame = cv2.GaussianBlur(frame, (31, 31), 0)
        yield frame


def save_fixture_sequence(output_dir: str, mode: str = "fault", count: int = 5) -> list[str]:
    """Write fixture frames and return their paths."""

    from pathlib import Path

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for index, frame in enumerate(generate_fixture_frames(mode, count=count)):
        path = root / f"{mode}_{index:02d}.png"
        if not cv2.imwrite(str(path), frame):
            raise OSError(f"could not write fixture frame: {path}")
        paths.append(str(path))
    return paths
