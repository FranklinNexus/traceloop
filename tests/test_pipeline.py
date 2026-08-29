from __future__ import annotations

import numpy as np
import pytest

from evidence_loop import EvidenceLoop, InspectionConfig, InspectionStatus, generate_demo_frames


def test_demo_sequence_transitions_to_fault() -> None:
    frames = list(generate_demo_frames(16, defect_start=6))
    results = EvidenceLoop().process_many(frames, fps=8)

    assert results[0].status is InspectionStatus.NOMINAL
    assert all(result.timestamp_s == pytest.approx(i / 8) for i, result in enumerate(results))
    assert any(result.status is InspectionStatus.FAULT for result in results[6:])
    assert any(result.regions for result in results[6:])


def test_grayscale_and_annotation_are_supported() -> None:
    frame = np.zeros((64, 80), dtype=np.uint8)
    loop = EvidenceLoop()
    first = loop.process(frame)
    changed = frame.copy()
    changed[20:45, 25:55] = 255
    result = loop.process(changed)
    rendered = loop.annotate(changed, result)

    assert first.status is InspectionStatus.NOMINAL
    assert rendered.shape == (64, 80, 3)
    assert result.regions[0].area >= 500


def test_invalid_config_is_rejected() -> None:
    with pytest.raises(ValueError, match="odd"):
        InspectionConfig(blur_kernel=4)
    with pytest.raises(ValueError, match="fault_area_ratio"):
        InspectionConfig(watch_area_ratio=0.2, fault_area_ratio=0.1)
    with pytest.raises(ValueError, match="fault_area_ratio"):
        InspectionConfig(fault_area_ratio=0.0)


def test_reset_starts_a_new_baseline() -> None:
    loop = EvidenceLoop()
    frame_a = np.zeros((32, 32, 3), dtype=np.uint8)
    frame_b = np.full_like(frame_a, 255)
    loop.process(frame_a)
    loop.reset()
    result = loop.process(frame_b)

    assert result.frame_index == 0
    assert result.status is InspectionStatus.NOMINAL


def test_identical_frames_do_not_accumulate_edge_difference() -> None:
    frame = np.zeros((72, 96, 3), dtype=np.uint8)
    frame[8:64, 12:84] = (80, 100, 120)
    loop = EvidenceLoop()
    results = [loop.process(frame.copy(), frame_index=index) for index in range(4)]

    assert all(result.status is InspectionStatus.NOMINAL for result in results)
    assert all(result.changed_area_ratio == 0.0 for result in results)


def test_shape_mismatch_does_not_advance_the_stream() -> None:
    loop = EvidenceLoop()
    baseline = np.zeros((40, 40, 3), dtype=np.uint8)
    loop.process(baseline)
    with pytest.raises(ValueError, match="shape"):
        loop.process(np.zeros((32, 40, 3), dtype=np.uint8))
    result = loop.process(baseline)

    assert result.frame_index == 1
