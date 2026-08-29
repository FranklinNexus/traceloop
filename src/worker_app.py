"""Small HTTP/CLI worker that exercises the actual OpenCV 5 path.

The SAM Lambda adapter is intentionally lightweight. This container is the
next deployment step for an AWS Graviton worker and is also runnable locally:
``python -m worker_app --mode fault``.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2

from evidence_loop import InspectionAgent, generate_fixture_frames


def run_once(mode: str = "fault", count: int = 5) -> dict:
    frames = list(generate_fixture_frames(mode, count=count))
    run = InspectionAgent().run(frames, frame_prefix=f"worker-{mode}")
    payload = run.to_dict()
    payload["engine"] = "opencv5"
    payload["opencv_version"] = cv2.__version__
    payload["architecture_target"] = "arm64-graviton"
    return payload


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - stdlib handler API
        if self.path != "/health":
            self.send_error(404)
            return
        body = json.dumps({"ok": True, "opencv_version": cv2.__version__}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - stdlib handler API
        if self.path != "/inspect":
            self.send_error(404)
            return
        length = int(self.headers.get("content-length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        result = run_once(str(request.get("mode", "fault")), int(request.get("count", 5)))
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="TraceLoop OpenCV 5 worker")
    parser.add_argument("--mode", choices=("pass", "fault", "ambiguous"), default="fault")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.serve:
        HTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
        return 0
    print(json.dumps(run_once(args.mode, args.count), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
