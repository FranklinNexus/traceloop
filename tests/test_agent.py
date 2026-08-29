from __future__ import annotations

from evidence_loop import AgentAction, InspectionAgent, generate_fixture_frames


def test_pass_path_accepts_from_visual_evidence() -> None:
    run = InspectionAgent().run(list(generate_fixture_frames("pass", count=4)), frame_prefix="pass")
    assert run.outcome is AgentAction.ACCEPT
    assert run.accepted
    assert [event.action for event in run.events] == [AgentAction.ACCEPT]
    assert run.events[0].evidence["opencv_version"].startswith("5.")


def test_fault_path_reruns_then_requests_human_review() -> None:
    run = InspectionAgent().run(list(generate_fixture_frames("fault", count=4)), frame_prefix="fault")
    assert run.outcome is AgentAction.HUMAN_REVIEW
    assert not run.accepted
    assert [event.action for event in run.events] == [AgentAction.RERUN_FIXTURE, AgentAction.HUMAN_REVIEW]
    assert run.events[0].next_frame_index == 1
    assert "rerun_test" in run.events[0].tool_call


def test_ambiguous_path_requests_closeup_before_rerun() -> None:
    run = InspectionAgent().run(list(generate_fixture_frames("ambiguous", count=4)), frame_prefix="ambiguous")
    assert run.events[0].action is AgentAction.CAPTURE_CLOSEUP
    assert run.events[0].next_frame_index == 1
    assert run.events[-1].action is AgentAction.HUMAN_REVIEW


def test_generator_input_is_materialized_at_agent_boundary() -> None:
    frames = generate_fixture_frames("fault", count=4)
    run = InspectionAgent().run(frames, frame_prefix="generator")
    assert run.outcome is AgentAction.HUMAN_REVIEW
    assert run.events[0].frame_id == "generator-0"
    assert run.events[0].next_frame_index == 1
