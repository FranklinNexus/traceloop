from __future__ import annotations

import json

from aws_lambda import ingest, worker


def test_ingest_returns_trace_envelope() -> None:
    response = ingest.handler({"body": json.dumps({"observation": {"led_state": "red"}})}, None)
    assert response["statusCode"] == 202
    body = json.loads(response["body"])
    assert body["observation"]["led_state"] == "red"
    assert body["trace_id"]
    assert body["fixture_mode"] == "fault"


def test_ingest_marks_queue_when_configured(monkeypatch) -> None:
    monkeypatch.setenv("EVIDENCE_QUEUE_URL", "https://sqs.example/queue")
    monkeypatch.setenv("TRACE_TABLE", "TraceLoop")
    response = ingest.handler({"observation": {"led_state": "green"}, "mode": "pass"}, None)
    body = json.loads(response["body"])
    assert body["queued"] is True
    assert body["persistence"] == "configured"
    assert body["fixture_mode"] == "pass"


def test_queue_worker_runs_opencv_on_fault_envelope() -> None:
    ingest_response = ingest.handler(
        {"body": json.dumps({"trace_id": "fixture-demo-0001", "observation": {"led_state": "red", "defect_score": 0.72}, "next_action": "rerun_fixture"})},
        None,
    )
    envelope = json.loads(ingest_response["body"])
    result = worker.handler({"Records": [{"body": json.dumps(envelope)}]}, None)
    assert result["processed"] == 1
    assert result["engine"] == "opencv5"
    payload = result["results"][0]
    assert payload["trace_id"] == "fixture-demo-0001"
    assert payload["fixture_mode"] == "fault"
    assert payload["opencv_version"].startswith("5.")
    assert payload["outcome"] == "human_review"
    assert payload["source"] == "sqs-worker"
