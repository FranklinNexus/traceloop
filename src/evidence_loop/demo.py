"""Synthetic sequence used for smoke tests, demos, and reproducible videos."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np


def generate_demo_frames(
    count: int = 24,
    *,
    width: int = 320,
    height: int = 240,
    defect_start: int | None = None,
) -> Iterator[np.ndarray]:
    """Yield deterministic BGR frames with a late, localized defect."""

    if count < 1:
        raise ValueError("count must be positive")
    if width < 32 or height < 32:
        raise ValueError("width and height must be at least 32")
    if defect_start is None:
        defect_start = max(1, min(8, count // 2))
    if defect_start < 1 or defect_start > count:
        raise ValueError("defect_start must be between 1 and count")

    rng = np.random.default_rng(7)
    for index in range(count):
        frame = np.full((height, width, 3), (36, 43, 48), dtype=np.uint8)
        # Panel and fasteners provide stable, realistic edges for the baseline.
        cv2.rectangle(frame, (24, 22), (width - 24, height - 22), (94, 106, 112), 2)
        cv2.line(frame, (24, height // 2), (width - 24, height // 2), (58, 68, 74), 1)
        for x, y in ((42, 40), (width - 42, 40), (42, height - 40), (width - 42, height - 40)):
            cv2.circle(frame, (x, y), 5, (145, 155, 158), -1)
        if index >= defect_start:
            wobble = int(2 * np.sin(index / 2.0))
            cv2.rectangle(
                frame,
                (118 + wobble, 82),
                (205 + wobble, 154),
                (32, 32, 205),
                -1,
            )
            cv2.line(frame, (128 + wobble, 92), (194 + wobble, 144), (235, 235, 235), 2)
        noise = rng.normal(0.0, 1.2, frame.shape).astype(np.int16)
        yield np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
