"""Small, serializable data models shared by the pipeline and adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class InspectionStatus(str, Enum):
    """Decision emitted for each processed frame."""

    NOMINAL = "nominal"
    WATCH = "watch"
    FAULT = "fault"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Pixel-space rectangle around one evidence region."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class InspectionResult:
    """One frame-level observation, ready for JSON or an event bus."""

    frame_index: int
    status: InspectionStatus
    score: float
    changed_area_ratio: float
    regions: tuple[BoundingBox, ...] = ()
    timestamp_s: float | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["regions"] = [region.to_dict() for region in self.regions]
        payload["score"] = round(self.score, 6)
        payload["changed_area_ratio"] = round(self.changed_area_ratio, 6)
        return payload

