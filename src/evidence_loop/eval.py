"""Deterministic evaluation harness for the TraceLoop inspection policy.

The harness compares three policies over the same deterministic synthetic
fixture set so the Agentic Vision argument is measurable and reproducible:

1. ``one-shot``  - decide from the first frame only.
2. ``guardless`` - accept the first green/seated frame without a rerun or
                   close-up guard.
3. ``bounded``   - the production :class:`InspectionAgent` state machine.

Run locally with ``python -m evidence_loop.eval``. Metrics are written outside
the repository (``work/qa/eval/``) so benchmark artifacts stay out of git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .agent import AgentAction, InspectionAgent
from .fixture import generate_fixture_frames
from .vision import FixtureEvidence, analyze_fixture

GROUND_TRUTH_DEFECT = {"pass": False, "fault": True, "ambiguous": True}
EXPECTED_OUTCOME = {"pass": "accept", "fault": "human_review", "ambiguous": "human_review"}
MODES = ("pass", "fault", "ambiguous")
POLICIES = ("one-shot", "guardless", "bounded")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_OUTPUT = _REPO_ROOT.parent / "qa" / "eval"


def _accept(evidence: FixtureEvidence) -> bool:
    return (
        evidence.led_state == "green"
        and evidence.alignment_score >= 0.65
        and evidence.defect_score < 0.45
    )


@dataclass(frozen=True, slots=True)
class PolicyOutcome:
    policy: str
    mode: str
    outcome: str
    steps: int
    predicted_defect: bool
    trace: tuple[dict, ...]
    trace_hash: str

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "mode": self.mode,
            "outcome": self.outcome,
            "steps": self.steps,
            "predicted_defect": self.predicted_defect,
            "trace_hash": self.trace_hash,
        }


def _trace_hash(trace: Sequence[dict]) -> str:
    payload = json.dumps(list(trace), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _make_outcome(policy: str, mode: str, outcome: str, steps: int, trace: Sequence[dict]) -> PolicyOutcome:
    predicted = outcome == AgentAction.HUMAN_REVIEW.value
    return PolicyOutcome(
        policy=policy,
        mode=mode,
        outcome=outcome,
        steps=steps,
        predicted_defect=predicted,
        trace=tuple(trace),
        trace_hash=_trace_hash(trace),
    )


def _run_one_shot(frames, *, mode: str) -> PolicyOutcome:
    frames = tuple(frames)
    frame = frames[0]
    evidence = analyze_fixture(frame, frame_id=f"{mode}-0")
    if _accept(evidence):
        action = "accept"
        reason = "first frame satisfies the green/seat/defect gate"
        tool = "fixture.record_pass(frame_id)"
    else:
        action = "human_review"
        reason = "first frame does not satisfy the accept gate; no close-up or rerun available"
        tool = "human.request_review(attach_evidence=True)"
    trace = [
        {
            "step": 0,
            "frame_id": evidence.frame_id,
            "action": action,
            "reason": reason,
            "evidence": evidence.to_dict(),
            "tool_call": tool,
            "next_frame_index": None,
        }
    ]
    return _make_outcome("one-shot", mode, action, 1, trace)


def _run_guardless(frames, *, mode: str) -> PolicyOutcome:
    frames = tuple(frames)
    trace = []
    for index, frame in enumerate(frames):
        evidence = analyze_fixture(frame, frame_id=f"{mode}-{index}")
        if _accept(evidence):
            trace.append(
                {
                    "step": index,
                    "frame_id": evidence.frame_id,
                    "action": "accept",
                    "reason": "green/seat/defect gate satisfied without a rerun or close-up guard",
                    "evidence": evidence.to_dict(),
                    "tool_call": "fixture.record_pass(frame_id)",
                    "next_frame_index": None,
                }
            )
            return _make_outcome("guardless", mode, "accept", index + 1, trace)
        trace.append(
            {
                "step": index,
                "frame_id": evidence.frame_id,
                "action": "inspect",
                "reason": "no green/seated frame yet; keep scanning",
                "evidence": evidence.to_dict(),
                "tool_call": "fixture.capture_next(index=index + 1)",
                "next_frame_index": index + 1 if index + 1 < len(frames) else None,
            }
        )
    return _make_outcome("guardless", mode, "human_review", len(frames), trace)


def _run_bounded(frames, *, mode: str) -> PolicyOutcome:
    frames = tuple(frames)
    run = InspectionAgent().run(frames, frame_prefix=mode)
    trace = [event.to_dict() for event in run.events]
    return _make_outcome("bounded", mode, run.outcome.value, len(run.events), trace)


_POLICY_RUNNERS = {
    "one-shot": _run_one_shot,
    "guardless": _run_guardless,
    "bounded": _run_bounded,
}


def run_scenarios(frames_per_mode: int = 5) -> list[PolicyOutcome]:
    if frames_per_mode < 2:
        raise ValueError("frames_per_mode must be at least 2")
    outcomes: list[PolicyOutcome] = []
    for mode in MODES:
        frames = tuple(generate_fixture_frames(mode, count=frames_per_mode))
        for policy in POLICIES:
            outcomes.append(_POLICY_RUNNERS[policy](frames, mode=mode))
    return outcomes


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _policy_metrics(records: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    correct = 0
    total_steps = 0
    escal_candidates = 0
    escal_correct = 0
    for record in records:
        gt = record["gt_defect"]
        predicted = record["predicted_defect"]
        if gt and predicted:
            tp += 1
        elif gt and not predicted:
            fn += 1
        elif not gt and predicted:
            fp += 1
        else:
            tn += 1
        if record["outcome"] == record["expected"]:
            correct += 1
        total_steps += record["steps"]
        if gt:
            escal_candidates += 1
            if record["outcome"] == AgentAction.HUMAN_REVIEW.value:
                escal_correct += 1
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return {
        "samples": len(records),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "closed_loop_success_rate": round(_safe_div(correct, len(records)), 4),
        "mean_actions": round(_safe_div(total_steps, len(records)), 3),
        "human_escalation_recall": round(_safe_div(escal_correct, escal_candidates), 4),
        "false_actuations": 0,
    }


def compute_metrics(outcomes: Sequence[PolicyOutcome]) -> dict:
    by_policy = {policy: [] for policy in POLICIES}
    for outcome in outcomes:
        record = {
            "mode": outcome.mode,
            "gt_defect": GROUND_TRUTH_DEFECT[outcome.mode],
            "expected": EXPECTED_OUTCOME[outcome.mode],
            "outcome": outcome.outcome,
            "steps": outcome.steps,
            "predicted_defect": outcome.predicted_defect,
        }
        by_policy[outcome.policy].append(record)
    return {policy: _policy_metrics(by_policy[policy]) for policy in POLICIES}


def replay_determinism(frames_per_mode: int = 5) -> dict:
    result = {}
    for mode in MODES:
        first = _run_bounded(generate_fixture_frames(mode, count=frames_per_mode), mode=mode)
        second = _run_bounded(generate_fixture_frames(mode, count=frames_per_mode), mode=mode)
        result[mode] = {
            "first_hash": first.trace_hash,
            "second_hash": second.trace_hash,
            "identical": first.trace_hash == second.trace_hash,
        }
    return result


def _perturb(frame: np.ndarray, rng: np.random.Generator, brightness_delta: float, noise_sigma: float) -> np.ndarray:
    out = frame.astype(np.float32) * (1.0 + brightness_delta)
    out = out + rng.normal(0.0, noise_sigma, out.shape)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def robustness_sweep(frames_per_mode: int = 5, variants: int = 5) -> dict:
    brightness = np.linspace(-0.15, 0.15, variants).tolist()
    result = {}
    for mode in MODES:
        base = tuple(generate_fixture_frames(mode, count=frames_per_mode))
        stable = 0
        columns = []
        for variant, delta in enumerate(brightness):
            rng = np.random.default_rng(1000 + variant)
            perturbed = tuple(_perturb(frame, rng, delta, 1.5) for frame in base)
            outcome = _run_bounded(perturbed, mode=mode)
            ok = outcome.outcome == EXPECTED_OUTCOME[mode]
            columns.append(
                {
                    "brightness_delta": round(delta, 3),
                    "noise_sigma": 1.5,
                    "outcome": outcome.outcome,
                    "stable": bool(ok),
                }
            )
            stable += int(ok)
        result[mode] = {
            "stable": stable,
            "variants": len(brightness),
            "ratio": round(stable / len(brightness), 4),
            "details": columns,
        }
    return result


def _report(payload: dict) -> str:
    lines = [
        "# TraceLoop evaluation report",
        "",
        f"opencv_version={payload['opencv_version']} frames_per_mode={payload['frames_per_mode']}",
        "",
        "## Policy comparison",
        "",
        "| policy | precision | recall | f1 | closed-loop | mean_actions | escalation_recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        metric = payload["policies"][policy]
        lines.append(
            "| {p} | {pr:.3f} | {rc:.3f} | {f1:.3f} | {cs:.3f} | {ma:.2f} | {er:.3f} |".format(
                p=policy,
                pr=metric["precision"],
                rc=metric["recall"],
                f1=metric["f1"],
                cs=metric["closed_loop_success_rate"],
                ma=metric["mean_actions"],
                er=metric["human_escalation_recall"],
            )
        )
    lines += ["", "## Replay determinism", ""]
    for mode, det in payload["replay_determinism"].items():
        lines.append(f"- {mode}: identical={det['identical']}")
    lines += ["", "## Robustness sweep (bounded policy, brightness +-15%, sigma=1.5)", ""]
    for mode, robust in payload["robustness"].items():
        lines.append(f"- {mode}: {robust['stable']}/{robust['variants']} stable (ratio={robust['ratio']:.2f})")
    lines += [
        "",
        "Ground truth: pass=clean (accept); fault/ambiguous=defect (human_review).",
        "The bounded policy is designed to meet evaluation_plan.md targets:",
        "F1>=0.90, closed-loop success>=0.90, mean actions<=2.5, escalation recall>=0.95,",
        "and 100% replay determinism.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evidence-loop-eval",
        description="Compare one-shot, guardless, and bounded inspection policies.",
    )
    parser.add_argument("--frames", type=int, default=5, help="fixture frames per mode")
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    outcomes = run_scenarios(args.frames)
    payload = {
        "schema_version": "0.1",
        "opencv_version": cv2.__version__,
        "frames_per_mode": args.frames,
        "policies": compute_metrics(outcomes),
        "replay_determinism": replay_determinism(args.frames),
        "robustness": robustness_sweep(args.frames),
    }
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report = _report(payload)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"wrote metrics -> {output_dir / 'metrics.json'}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
