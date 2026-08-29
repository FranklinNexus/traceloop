"""OpenCV Evidence Loop public API."""

from .demo import generate_demo_frames
from .agent import AgentAction, AgentRun, InspectionAgent, TraceEvent
from .fixture import generate_fixture_frames, save_fixture_sequence
from .models import BoundingBox, InspectionResult, InspectionStatus
from .pipeline import EvidenceLoop, InspectionConfig
from .vision import FixtureEvidence, analyze_fixture, annotate_fixture

__all__ = [
    "BoundingBox",
    "AgentAction",
    "AgentRun",
    "EvidenceLoop",
    "FixtureEvidence",
    "InspectionConfig",
    "InspectionAgent",
    "InspectionResult",
    "InspectionStatus",
    "TraceEvent",
    "analyze_fixture",
    "annotate_fixture",
    "generate_demo_frames",
    "generate_fixture_frames",
    "save_fixture_sequence",
]

__version__ = "0.1.0"
