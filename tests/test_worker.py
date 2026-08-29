from __future__ import annotations

from worker_app import run_once


def test_worker_runs_real_opencv_path() -> None:
    result = run_once("pass", 4)
    assert result["engine"] == "opencv5"
    assert result["opencv_version"].startswith("5.")
    assert result["architecture_target"] == "arm64-graviton"
    assert result["outcome"] == "accept"
