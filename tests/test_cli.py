from __future__ import annotations

import json

from evidence_loop.cli import main


def test_demo_cli_writes_report_and_frames(tmp_path) -> None:
    output = tmp_path / "demo"
    assert main(["demo", "--frames", "8", "--output", str(output)]) == 0

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == "0.1"
    assert report["summary"]["frames"] == 8
    assert (output / "frames" / "frame_0000.png").exists()

