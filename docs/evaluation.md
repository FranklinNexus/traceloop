# TraceLoop evaluation

## Scope

This harness compares three policies over the deterministic synthetic fixture set
(`pass`, `fault`, `ambiguous`) so the Agentic Vision argument is measurable and
reproducible without private hardware or data.

- `one-shot`: decide from frame 0 only.
- `guardless`: accept the first green/seated frame with no rerun or close-up guard.
- `bounded`: the production `InspectionAgent` state machine.

Ground truth: `pass` is clean and must end in `accept`; `fault` and `ambiguous` are
defects and must end in `human_review`. A defect prediction is any terminal
`human_review`.

## Reproduce

```bash
python -m pytest tests/test_eval.py -v
python -m evidence_loop.eval
```

Metrics are written outside the repository to `work/qa/eval/metrics.json` and
`work/qa/eval/report.md` so benchmark artifacts stay out of git.

## Milestone results

On the 3-mode deterministic regression set (5 frames per mode) the `bounded`
policy reaches F1=1.0, closed-loop success=1.0, mean actions=2.0, human-escalation
recall=1.0, and 100% replay determinism. The `one-shot` policy matches label
accuracy but keeps no close-up/rerun evidence trail, and the `guardless` scanner
takes more actions on fault/ambiguous sequences. The generated `report.md` carries
the exact numbers at run time.

## Known gaps vs. evaluation_plan.md

The plan's 5-class / 30-frames-per-class held-out set and capture-session split are
not implemented yet. The fixture generator currently exposes 3 deterministic modes
and a fixed geometry seed. The harness is structured to extend to more classes and
more perturbation axes; the robustness sweep already reports decision stability
under brightness +-15% and Gaussian noise.

Targets from `evaluation_plan.md`: defect F1>=0.90, closed-loop success>=0.90,
mean actions<=2.5, human-escalation recall>=0.95, replay determinism=100%.
