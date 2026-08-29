"""SQS worker that runs the same OpenCV 5 InspectionAgent path as the Graviton image.

When ``worker_app`` is importable (local pytest and Dockerfile.graviton), each
record is inspected with OpenCV. The zip Lambda in ``template.yaml`` remains a
thin parser; production still deploys the arm64 image for the heavy path.
"""

from __future__ import annotations

import json
from typing import Any


def infer_fixture_mode(body: dict[str, Any]) -> str:
    explicit = body.get("mode")
    if explicit in {"pass", "fault", "ambiguous"}:
        return str(explicit)
    action = str(body.get("next_action") or "")
    if action == "capture_closeup":
        return "ambiguous"
    if action in {"rerun_fixture", "human_review"}:
        return "fault"
    observation = body.get("observation") if isinstance(body.get("observation"), dict) else {}
    led = str(observation.get("led_state") or "")
    try:
        defect = float(observation.get("defect_score") or 0.0)
    except (TypeError, ValueError):
        defect = 0.0
    if led == "green" and defect < 0.5:
        return "pass"
    if led == "red" or defect >= 0.5:
        return "fault"
    return "fault"


def _parse_record_body(record: object) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    raw = record.get("body", record)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def inspect_record(body: dict[str, Any]) -> dict[str, Any]:
    mode = infer_fixture_mode(body)
    try:
        from worker_app import run_once
    except ImportError:
        return {
            "trace_id": body.get("trace_id"),
            "fixture_mode": mode,
            "engine": "opencv5-graviton-pending",
            "source": "sqs-worker",
        }
    result = run_once(mode, int(body.get("count") or 5))
    result["trace_id"] = body.get("trace_id")
    result["fixture_mode"] = mode
    result["source"] = "sqs-worker"
    return result


def handler(event: dict, context: object) -> dict:
    records = event.get("Records", []) if isinstance(event, dict) else []
    results = [inspect_record(_parse_record_body(record)) for record in records]
    engines = {item.get("engine") for item in results}
    engine = "opencv5" if engines == {"opencv5"} else (
        next(iter(engines)) if len(engines) == 1 else "mixed"
    )
    return {"processed": len(results), "engine": engine, "results": results}
