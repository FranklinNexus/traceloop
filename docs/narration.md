# TraceLoop demo narration (timestamped, ~650 words)

> Timestamp markers use mm:ss and follow the five-minute edit in
> `work/docs/demo_script.md`. The draft mp4 is a shortened visual skeleton;
> stretch its scene holds to these marks when recording TTS for the final cut.

## 0:00 - 0:25  Problem

| 0:00 | Every inspection decision should be backed by visual evidence, not by narration. |
| 0:10 | In a manufacturing line, an unexplained pass or a blind fault call is expensive: rework, escapes, or unnecessary stops. |
| 0:20 | TraceLoop closes that loop. Every action is linked to an OpenCV 5 observation you can replay. |

## 0:25 - 0:55  Pass path

| 0:25 | Here is a synthetic electronics fixture. We read a green status LED, a seated connector, and a low defect score. |
| 0:40 | Because the evidence is clear, the agent calls `accept` in exactly one step, and records why. |
| 0:52 | No mystery. One frame, one grounded decision, one trace entry. |

## 0:55 - 1:45  Fault path

| 0:55 | Now the same fixture shows a red LED and a displaced connector. |
| 1:05 | The red state is evidence of a fault, but a single reading can be noise, so the agent does not repair anything and does not stop the line blindly. |
| 1:20 | Its bounded policy calls `rerun_fixture` to capture a second observation. |
| 1:30 | The fault persists, so the agent escalates to `human_review` and attaches the evidence that caused the call. |
| 1:42 | Two steps, a clear audit trail, and a human still owns the final disposition. |

## 1:45 - 2:30  Ambiguous path

| 1:45 | What happens when the first frame is unfit as evidence? |
| 1:55 | Blur drives the focus score below threshold, so the agent calls `capture_closeup` instead of acting on a soft frame. |
| 2:05 | The next observation is sharper. Only then does the policy run the rerun gate and settle on escalation. |
| 2:20 | The point is ordering: get usable evidence first, decide second, never the other way around. |

## 2:30 - 3:10  Trace evidence

| 2:30 | Open the trace JSON. Each event stores the frame id, the action, the reason, the exact tool call, the next frame index, and the full evidence bundle. |
| 2:45 | Field by field: focus, alignment, connector offset, LED state, defect score, confidence, and the OpenCV version that produced them all. |
| 3:05 | Re-run the same fixture and you get the same hash. That determinism is what makes the result testable. |

## 3:10 - 3:45  Architecture and AWS

| 3:10 | The same deterministic core maps onto AWS: a fixture or camera produces observations; API Gateway and a Lambda ingest them; SQS decouples the work. |
| 3:24 | An arm64 Graviton worker runs the OpenCV inspection, then writes frames to S3 and the decision trace to DynamoDB. |
| 3:38 | This runs on the AWS Free Tier in us-east-1, with an encrypted bucket and a fourteen-day expiry. |
| 3:44 | I will not claim a cloud number we have not measured: locally, the OpenCV path is real; the cloud wiring is templated and ready to push. |

## 3:45 - 4:20  Evaluation and failure handling

| 3:45 | We compare three policies on the deterministic set: one-shot, a guard-less scanner, and the bounded production policy. |
| 3:58 | All three label the toy set perfectly, but only the bounded policy gives the evidence trail and fewer wasted actions. |
| 4:08 | The failure contract is explicit: unknown or low-confidence evidence escalates, no actuator fires outside the allow-list, and steps are bounded. |
| 4:18 | Escalation recall on the held practice set is one hundred percent. |

## 4:20 - 4:30  Close

| 4:20 | The tests are green, the OpenCV version is pinned, and every frame is synthetic and reproducible. |
| 4:27 | TraceLoop: evidence first, action second, always re-playable. Thank you. |
