# TraceLoop: Agentic Visual HIL Inspection

TraceLoop is a reproducible starting point for **EvidenceLoop: Agentic Visual
HIL Inspection for Auditable Fault Closure**. It turns each fixture frame into
machine-readable evidence and lets that evidence choose the next action: a
close-up capture, a fixture rerun, acceptance, or a human review request.

The project is deliberately deterministic before a learned planner is added.
That makes the OpenCV 5 output-to-action dependency visible in a judge replay,
while leaving a clean seam for a constrained planner and real hardware.

The baseline stage establishes a reference frame, computes a thresholded
difference mask with OpenCV 5, extracts connected regions, and renders an
annotated frame. The fixture stage adds HSV LED/connector checks, focus and
defect evidence, and an auditable `TraceEvent` for every policy decision.

## Quick start

```powershell
cd work/repo
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e .
python -m evidence_loop.cli demo --output run --frames 24 --write-video
python -m evidence_loop.cli agent-demo --mode fault --output agent-run
```

The command writes:

* `run/report.json` with one result per frame and a summary;
* `run/frames/frame_XXXX.png` annotated evidence frames;
* `run/annotated.mp4` when `--write-video` is supplied.

`agent-demo` writes `agent-run/trace.json` plus one annotated PNG per policy
step. The three modes are `pass`, `fault`, and `ambiguous`. The fault path
proves the required Agentic Vision behavior: OpenCV evidence selects a fixture
rerun, the next observation persists the fault, and the agent escalates to
human review. The ambiguous path first requests a sharper close-up.

The installed console entry point is equivalent:

```text
evidence-loop demo --output run
evidence-loop inspect --input inspection.mp4 --output run --write-video
evidence-loop inspect --input inspection.png --output run
```

`inspect` accepts common image formats and video containers. The first frame
of each sequence initializes the baseline, so a real deployment should start a
capture at a known-good state or provide a domain-specific reference stage.

## Layout

```text
src/evidence_loop/
  models.py       JSON-friendly result and region models
  pipeline.py     OpenCV baseline, mask, regions, and annotation
  demo.py         deterministic synthetic inspection sequence
  fixture.py      deterministic electronics-fixture frames
  vision.py       OpenCV 5 fixture evidence and annotations
  agent.py        bounded perception-decision-action policy + trace
  cli.py          baseline, image/video, and agent demo commands
src/aws_lambda/   AWS API/queue adapters used by `template.yaml`
tests/            unit, agent, Lambda, and CLI smoke tests
examples/         starter threshold configuration
template.yaml     API Gateway -> Lambda -> SQS -> worker skeleton (arm64)
Dockerfile.graviton arm64 container that runs the actual OpenCV 5 worker
```

## Adapting the scaffold

1. Keep `InspectionResult` as the evidence envelope. Add model IDs, camera
   IDs, calibration data, or a trace ID in `metadata` rather than dropping
   fields into ad-hoc logs.
2. Replace or augment `_build_mask` and `_regions` in `pipeline.py` with a
   detector/tracker. OpenCV preprocessing, drawing, codecs, and geometric
   checks remain the core runtime path.
3. Use `InspectionAgent` as the constrained policy seam. Every action has an
   allow-listed tool string, a bounded step count, and a serialized evidence
   envelope. Replace the deterministic policy only after replay tests remain
   green.
4. For AWS, deploy `template.yaml` for the ingress/event resources and build
   `Dockerfile.graviton` for the actual arm64 worker. `worker_app.py` and the
   SQS worker handler share the same OpenCV 5 `InspectionAgent` path locally
   and in the Graviton image. Push that image to ECR before claiming the
   worker is running on AWS. S3 stores frame evidence and DynamoDB stores traces.

The optional COOL path is intentionally a later benchmark adapter. Do not
claim the special award until COOL is measured on AWS Graviton with a baseline.

The repository contains no credentials and does not require network access at
runtime. AWS SDK and model-serving dependencies should be added only when the
chosen deployment boundary is settled.

## Verification

```powershell
python -m pytest
```

The tests cover baseline initialization/reset, grayscale and BGR input,
threshold validation, synthetic defect detection, JSON serialization, the
three agent branches, Lambda ingest plus SQS worker OpenCV inspection, and
the CLI output path.

## Container

```powershell
docker build -t opencv-evidence-loop .
docker run --rm -v "${PWD}/run:/app/run" opencv-evidence-loop
```

The image is CPU-only and uses the pinned `opencv-python-headless==5.0.0.93`
package. GPU/model-serving layers can be added in a separate deployment image
once the AWS target is selected.
