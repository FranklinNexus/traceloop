"""Minimal AWS Lambda ingestion adapter; the local CLI remains the replay path."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from aws_lambda.worker import infer_fixture_mode


def handler(event: dict, context: object) -> dict:
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body)
    if not isinstance(body, dict):
        return {"statusCode": 400, "body": json.dumps({"error": "body must be an object"})}
    trace_id = str(body.get("trace_id") or uuid.uuid4())
    envelope = {
        "trace_id": trace_id,
        "received_at": datetime.now(timezone.utc).isoformat(),
        "opencv_version": body.get("opencv_version", "5.x"),
        "frame_uri": body.get("frame_uri"),
        "observation": body.get("observation", {}),
        "next_action": body.get("next_action"),
        "mode": body.get("mode"),
        "count": body.get("count", 5),
        "fixture_mode": infer_fixture_mode(body),
    }
    if os.getenv("TRACE_TABLE"):
        envelope["persistence"] = "configured"
    if os.getenv("EVIDENCE_QUEUE_URL"):
        envelope["queued"] = True
    return {"statusCode": 202, "body": json.dumps(envelope)}
