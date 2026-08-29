from __future__ import annotations

import json

from evidence_loop.eval import (
    MODES,
    POLICIES,
    _run_bounded,
    _run_guardless,
    _run_one_shot,
    compute_metrics,
    main,
    replay_determinism,
    robustness_sweep,
    run_scenarios,
)
from evidence_loop.fixture import generate_fixture_frames


def test_replay_determinism_is_total() -> None:
    determination = replay_determinism(frames_per_mode=5)
    assert set(determination) == set(MODES)
    for mode in MODES:
        assert determination[mode]["identical"] is True, mode


def test_metric_ranges_are_bounded() -> None:
    metrics = compute_metrics(run_scenarios(frames_per_mode=5))
    assert set(metrics) == set(POLICIES)
    for policy in POLICIES:
        row = metrics[policy]
        for key in ("precision", "recall", "f1", "closed_loop_success_rate", "human_escalation_recall"):
            assert 0.0 <= row[key] <= 1.0, (policy, key, row[key])
        assert row["mean_actions"] >= 0.0
        assert row["false_actuations"] == 0


def test_bounded_policy_wins_the_comparison() -> None:
    metrics = compute_metrics(run_scenarios(frames_per_mode=5))
    assert metrics["bounded"]["f1"] == 1.0
    assert metrics["bounded"]["closed_loop_success_rate"] == 1.0
    assert metrics["bounded"]["human_escalation_recall"] == 1.0
    assert metrics["bounded"]["mean_actions"] <= 2.5
    assert metrics["bounded"]["mean_actions"] <= metrics["guardless"]["mean_actions"]


def test_policies_materialize_generators() -> None:
    bounded = _run_bounded(generate_fixture_frames("fault", count=4), mode="fault")
    assert bounded.outcome == "human_review"

    one_shot = _run_one_shot(generate_fixture_frames("pass", count=4), mode="pass")
    assert one_shot.outcome == "accept"

    guardless = _run_guardless(generate_fixture_frames("pass", count=4), mode="pass")
    assert guardless.outcome == "accept"


def test_robustness_ratios_are_bounded() -> None:
    sweep = robustness_sweep(frames_per_mode=5, variants=5)
    assert set(sweep) == set(MODES)
    for mode in MODES:
        assert 0 <= sweep[mode]["stable"] <= sweep[mode]["variants"]
        assert 0.0 <= sweep[mode]["ratio"] <= 1.0


def test_main_writes_metrics_and_report(tmp_path) -> None:
    exit_code = main(["--frames", "5", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    metrics_file = tmp_path / "metrics.json"
    report_file = tmp_path / "report.md"
    assert metrics_file.exists()
    assert report_file.exists()
    payload = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert set(payload["policies"]) == set(POLICIES)
    assert set(payload["replay_determinism"]) == set(MODES)
    assert set(payload["robustness"]) == set(MODES)
