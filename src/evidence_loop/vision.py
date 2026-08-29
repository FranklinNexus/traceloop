"""OpenCV 5 visual evidence extraction for the electronics fixture."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FixtureEvidence:
    """Evidence fields consumed by the policy agent."""

    frame_id: str
    focus_score: float
    alignment_score: float
    connector_offset_px: float
    led_state: str
    defect_score: float
    confidence: float
    opencv_version: str
    regions: tuple[dict[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["focus_score"] = round(self.focus_score, 4)
        payload["alignment_score"] = round(self.alignment_score, 4)
        payload["connector_offset_px"] = round(self.connector_offset_px, 2)
        payload["defect_score"] = round(self.defect_score, 4)
        payload["confidence"] = round(self.confidence, 4)
        return payload


def _hsv_mask(hsv: np.ndarray, low: tuple[int, int, int], high: tuple[int, int, int]) -> np.ndarray:
    return cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))


def analyze_fixture(frame: np.ndarray, *, frame_id: str = "frame-0") -> FixtureEvidence:
    """Extract geometry, LED state, focus, and defect evidence with OpenCV 5."""

    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("frame must be a uint8 numpy array")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must have shape (H, W, 3)")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    focus_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    focus_score = float(np.clip(focus_raw / 900.0, 0.0, 1.0))

    # The yellow/cyan connector is measured against the fixture's nominal center.
    # Synthetic/real fixtures can expose cyan or yellow connector housings;
    # both live in the high-hue portion of this broad mask.
    connector_mask = _hsv_mask(hsv, (65, 70, 80), (105, 255, 255))
    contours, _ = cv2.findContours(connector_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    connector = max(contours, key=cv2.contourArea, default=None)
    if connector is None or cv2.contourArea(connector) < 40:
        connector_offset = 999.0
        regions: tuple[dict[str, int], ...] = ()
    else:
        x, y, w, h = cv2.boundingRect(connector)
        center_x = x + w / 2.0
        connector_offset = abs(center_x - 320.0)
        regions = ({"x": int(x), "y": int(y), "width": int(w), "height": int(h)},)
    alignment_score = float(np.clip(1.0 - connector_offset / 80.0, 0.0, 1.0))

    # Restrict LED classification to its expected region so the connector
    # housing cannot overpower the status signal.
    led_hsv = hsv[140:230, 175:275]
    green = cv2.countNonZero(_hsv_mask(led_hsv, (35, 70, 70), (95, 255, 255)))
    red_a = cv2.countNonZero(_hsv_mask(led_hsv, (0, 90, 80), (10, 255, 255)))
    red_b = cv2.countNonZero(_hsv_mask(led_hsv, (170, 90, 80), (179, 255, 255)))
    red = red_a + red_b
    if red > green * 1.2 and red > 120:
        led_state = "red"
    elif green > 120:
        led_state = "green"
    else:
        led_state = "unknown"

    # Scratches and displaced parts increase high-frequency edge density.
    edges = cv2.Canny(gray, 70, 170)
    defect_score = float(np.clip(cv2.countNonZero(edges) / edges.size * 4.0, 0.0, 1.0))
    if led_state == "red":
        defect_score = max(defect_score, 0.72)
    confidence = float(np.clip(0.55 * focus_score + 0.35 * alignment_score + 0.10 * (led_state != "unknown"), 0.0, 1.0))
    return FixtureEvidence(
        frame_id=frame_id,
        focus_score=focus_score,
        alignment_score=alignment_score,
        connector_offset_px=connector_offset,
        led_state=led_state,
        defect_score=defect_score,
        confidence=confidence,
        opencv_version=cv2.__version__,
        regions=regions,
    )


def annotate_fixture(frame: np.ndarray, evidence: FixtureEvidence, action: str | None = None) -> np.ndarray:
    """Render the evidence envelope for a judge-facing trace frame."""

    canvas = frame.copy()
    for region in evidence.regions:
        x, y, w, h = (region[key] for key in ("x", "y", "width", "height"))
        color = (50, 210, 80) if evidence.led_state == "green" and evidence.alignment_score >= 0.65 else (40, 70, 230)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    lines = [
        f"OpenCV {evidence.opencv_version} | LED={evidence.led_state}",
        f"align={evidence.alignment_score:.2f} defect={evidence.defect_score:.2f} focus={evidence.focus_score:.2f}",
    ]
    if action:
        lines.append(f"agent -> {action}")
    cv2.rectangle(canvas, (12, 12), (canvas.shape[1] - 12, 78 if action else 58), (18, 22, 26), -1)
    for index, line in enumerate(lines):
        cv2.putText(canvas, line, (22, 34 + index * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 242), 1, cv2.LINE_AA)
    return canvas
