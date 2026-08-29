"""A transparent perception-decision-action policy for Agentic Vision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from collections.abc import Iterable
from typing import Any, Callable

import numpy as np

from .vision import FixtureEvidence, analyze_fixture


class AgentAction(str, Enum):
    CAPTURE_CLOSEUP = "capture_closeup"
    RERUN_FIXTURE = "rerun_fixture"
    ACCEPT = "accept"
    HUMAN_REVIEW = "human_review"


@dataclass(frozen=True, slots=True)
class TraceEvent:
    step: int
    frame_id: str
    action: AgentAction
    reason: str
    evidence: dict[str, Any]
    tool_call: str
    next_frame_index: int | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        return payload


@dataclass(frozen=True, slots=True)
class AgentRun:
    outcome: AgentAction
    events: tuple[TraceEvent, ...]
    accepted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "accepted": self.accepted,
            "events": [event.to_dict() for event in self.events],
        }


class InspectionAgent:
    """Choose the next tool call from OpenCV evidence, with bounded autonomy."""

    def __init__(self, *, max_steps: int = 4) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2")
        self.max_steps = max_steps

    def run(
        self,
        frames: Iterable[np.ndarray],
        *,
        frame_prefix: str = "fixture",
        human_approval: Callable[[FixtureEvidence], bool] | None = None,
    ) -> AgentRun:
        # Capture streams and fixture generators are one-shot iterables. Keep
        # the policy's indexed, bounded state machine deterministic by
        # materializing them once at the boundary.
        frames = tuple(frames)
        if len(frames) < 2:
            raise ValueError("at least two frames are required")
        events: list[TraceEvent] = []
        index = 0
        reruns = 0
        for step in range(self.max_steps):
            evidence = analyze_fixture(frames[index], frame_id=f"{frame_prefix}-{index}")
            if evidence.focus_score < 0.20:
                action = AgentAction.CAPTURE_CLOSEUP
                reason = "focus below 0.20; request a closer, sharper frame"
                tool = "camera.capture_closeup(distance='near', exposure='auto')"
                next_index = min(index + 1, len(frames) - 1)
            elif evidence.led_state == "green" and evidence.alignment_score >= 0.65 and evidence.defect_score < 0.45:
                action = AgentAction.ACCEPT
                reason = "green status, seated connector, and low defect evidence"
                tool = "fixture.record_pass(frame_id)"
                next_index = None
            elif reruns < 1:
                action = AgentAction.RERUN_FIXTURE
                reason = "visual evidence indicates a possible assembly fault; rerun fixture test"
                tool = "fixture.rerun_test(cycles=1, capture='full')"
                reruns += 1
                next_index = min(index + 1, len(frames) - 1)
            else:
                action = AgentAction.HUMAN_REVIEW
                reason = "fault evidence persisted after one rerun; request human disposition"
                tool = "human.request_review(priority='high', attach_evidence=True)"
                approved = human_approval(evidence) if human_approval else False
                if approved:
                    reason += "; human approved containment"
                next_index = None

            events.append(
                TraceEvent(
                    step=step,
                    frame_id=evidence.frame_id,
                    action=action,
                    reason=reason,
                    evidence=evidence.to_dict(),
                    tool_call=tool,
                    next_frame_index=next_index,
                )
            )
            if action in {AgentAction.ACCEPT, AgentAction.HUMAN_REVIEW}:
                return AgentRun(outcome=action, events=tuple(events), accepted=action is AgentAction.ACCEPT)
            index = next_index if next_index is not None else index
        return AgentRun(outcome=AgentAction.HUMAN_REVIEW, events=tuple(events), accepted=False)
