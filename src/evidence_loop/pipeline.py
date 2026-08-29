"""Deterministic OpenCV baseline-difference inspection pipeline.

The pipeline deliberately has no model-serving dependency. A competition
submission can replace ``_build_mask`` or add a learned stage while keeping the
frame/result contract and the evidence trail stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .models import BoundingBox, InspectionResult, InspectionStatus


@dataclass(frozen=True, slots=True)
class InspectionConfig:
    """Tunable, domain-neutral thresholds for the baseline detector."""

    pixel_delta: int = 24
    min_contour_area: int = 80
    watch_area_ratio: float = 0.008
    fault_area_ratio: float = 0.035
    blur_kernel: int = 5
    morphology_kernel: int = 3
    max_regions: int = 12
    baseline_update_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.pixel_delta < 0 or self.pixel_delta > 255:
            raise ValueError("pixel_delta must be in [0, 255]")
        if self.min_contour_area < 1:
            raise ValueError("min_contour_area must be positive")
        if self.fault_area_ratio <= 0.0:
            raise ValueError("fault_area_ratio must be > 0")
        if not 0.0 <= self.watch_area_ratio <= self.fault_area_ratio:
            raise ValueError("watch_area_ratio must be <= fault_area_ratio")
        if self.fault_area_ratio > 1.0:
            raise ValueError("fault_area_ratio must be <= 1")
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer")
        if self.morphology_kernel < 1 or self.morphology_kernel % 2 == 0:
            raise ValueError("morphology_kernel must be a positive odd integer")
        if self.max_regions < 1:
            raise ValueError("max_regions must be positive")
        if not 0.0 <= self.baseline_update_rate <= 1.0:
            raise ValueError("baseline_update_rate must be in [0, 1]")


class EvidenceLoop:
    """Process BGR frames and emit explainable visual evidence."""

    def __init__(self, config: InspectionConfig | None = None) -> None:
        self.config = config or InspectionConfig()
        self._baseline: np.ndarray | None = None
        self._frame_index = 0

    @property
    def baseline_ready(self) -> bool:
        return self._baseline is not None

    def reset(self) -> None:
        """Drop the baseline and frame counter before a new sequence."""

        self._baseline = None
        self._frame_index = 0

    def process(
        self,
        frame: np.ndarray,
        *,
        frame_index: int | None = None,
        timestamp_s: float | None = None,
    ) -> InspectionResult:
        """Inspect one BGR or grayscale frame.

        The first frame establishes the reference and is always nominal. This
        makes the component useful for camera streams as well as recorded clips.
        """

        gray = self._to_gray(frame)
        blurred = cv2.GaussianBlur(gray, (self.config.blur_kernel,) * 2, 0)
        current_index = self._frame_index if frame_index is None else frame_index
        if current_index < 0:
            raise ValueError("frame_index must be non-negative")

        if self._baseline is None:
            self._baseline = blurred.copy()
            self._frame_index = current_index + 1
            return InspectionResult(
                frame_index=current_index,
                status=InspectionStatus.NOMINAL,
                score=0.0,
                changed_area_ratio=0.0,
                timestamp_s=timestamp_s,
                metadata={"baseline_initialized": True},
            )

        if blurred.shape != self._baseline.shape:
            raise ValueError("frame shape must match the initialized baseline")

        self._frame_index = current_index + 1
        delta = cv2.absdiff(blurred, self._baseline)
        mask = self._build_mask(delta)
        regions = self._regions(mask)
        changed_area_ratio = float(cv2.countNonZero(mask)) / float(mask.size)
        score = float(np.clip(changed_area_ratio / self.config.fault_area_ratio, 0.0, 1.0))
        if changed_area_ratio >= self.config.fault_area_ratio:
            status = InspectionStatus.FAULT
        elif changed_area_ratio >= self.config.watch_area_ratio:
            status = InspectionStatus.WATCH
        else:
            status = InspectionStatus.NOMINAL

        if status is InspectionStatus.NOMINAL and self.config.baseline_update_rate:
            cv2.addWeighted(
                self._baseline,
                1.0 - self.config.baseline_update_rate,
                blurred,
                self.config.baseline_update_rate,
                0.0,
                dst=self._baseline,
            )

        return InspectionResult(
            frame_index=current_index,
            status=status,
            score=score,
            changed_area_ratio=changed_area_ratio,
            regions=tuple(regions),
            timestamp_s=timestamp_s,
            metadata={
                "baseline_initialized": False,
                "pixel_delta": self.config.pixel_delta,
                "mask_pixels": int(cv2.countNonZero(mask)),
                "frame_shape": [int(v) for v in frame.shape],
            },
        )

    def process_many(
        self,
        frames: Iterable[np.ndarray],
        *,
        fps: float | None = None,
    ) -> list[InspectionResult]:
        """Process an iterable, assigning timestamps when ``fps`` is supplied."""

        if fps is not None and fps <= 0:
            raise ValueError("fps must be positive")
        results: list[InspectionResult] = []
        for index, frame in enumerate(frames):
            timestamp = index / fps if fps is not None else None
            results.append(self.process(frame, frame_index=index, timestamp_s=timestamp))
        return results

    def annotate(self, frame: np.ndarray, result: InspectionResult) -> np.ndarray:
        """Return a display-ready copy with status and evidence boxes."""

        if frame.ndim == 2:
            canvas = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 3:
            canvas = frame.copy()
        else:
            raise ValueError("frame must be grayscale or BGR")
        color = {
            InspectionStatus.NOMINAL: (70, 180, 70),
            InspectionStatus.WATCH: (0, 190, 255),
            InspectionStatus.FAULT: (40, 60, 230),
        }[result.status]
        for region in result.regions:
            cv2.rectangle(
                canvas,
                (region.x, region.y),
                (region.x + region.width, region.y + region.height),
                color,
                2,
            )
        label = f"{result.status.value.upper()}  score={result.score:.2f}"
        cv2.rectangle(canvas, (8, 8), (230, 38), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            label,
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _build_mask(self, delta: np.ndarray) -> np.ndarray:
        _, mask = cv2.threshold(
            delta,
            self.config.pixel_delta,
            255,
            cv2.THRESH_BINARY,
        )
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.config.morphology_kernel,) * 2,
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _regions(self, mask: np.ndarray) -> list[BoundingBox]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: list[BoundingBox] = []
        for contour in contours:
            if cv2.contourArea(contour) < self.config.min_contour_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            regions.append(BoundingBox(x, y, width, height))
        regions.sort(key=lambda region: region.area, reverse=True)
        return regions[: self.config.max_regions]

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a numpy.ndarray")
        if frame.dtype != np.uint8:
            raise ValueError("frame dtype must be uint8")
        if frame.ndim == 2:
            gray = frame
        elif frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError("frame must have shape (H, W) or (H, W, 3)")
        if gray.size == 0:
            raise ValueError("frame must not be empty")
        return gray


def inspect_image(path: str | Path, loop: EvidenceLoop | None = None) -> tuple[np.ndarray, InspectionResult]:
    """Read and inspect one image, raising a useful error for bad paths."""

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    active_loop = loop or EvidenceLoop()
    return image, active_loop.process(image, frame_index=0)
