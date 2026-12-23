"""Record the exact chat requests an agent harness (OpenCode, Pi) sends, then turn one into a profile.

Proxy mode: listen on --port and forward everything to LM Studio, saving each chat-completions body.
  python scripts/capture_harness_request.py
Extract mode: write data/harness_profiles/<harness>.json from one saved request.
  python scripts/capture_harness_request.py --extract out/harness_capture/001.json --harness opencode --version 2.4.2
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import urllib.error
import urllib.request
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "host"}


WORKDIR = "C:\\projects\\app"


def scrub_system(system: str) -> str:
    """Drop the user's own instruction files and replace machine paths, so profiles hold only harness text."""
    system = re.sub(r"(?s)Instructions from: .*?(?=\n\n\nToday's date|\nInstructions from: |\n<env>|\Z)", "", system)
    system = re.sub(r"(?m)^(\s*(?:Working directory|Workspace root folder): ).*$", lambda m: m.group(1) + WORKDIR, system)
    system = re.sub(r"Prefer \S.*? over generic", lambda m: "Prefer C:\\Users\\user\\AppData\\Local\\Temp\\opencode over generic", system)
    if re.search(r"\\Users\\(?!user\\)|/Users/|/home/(?!user/)", system):
        raise ValueError("A user path survived scrubbing; extend scrub_system before saving this profile")
    return system


def extract_profile(request: dict, harness: str, version: str, captured: str) -> dict:
    if not request.get("tools"):
        raise ValueError("Request has no tools; capture a request from an agent session")
    messages = request.get("messages") or []
    system = messages[0]["content"] if messages and messages[0].get("role") == "system" else None
    system = scrub_system(system) if system else system
    return {"harness": harness, "version": version, "captured": captured, "system": system, "tools": request["tools"]}


def serve(port: int, upstream: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    counter = itertools.count(len(list(out_dir.glob("*.json"))) + 1)

    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # close after each response, so streamed bodies need no chunking

        def relay(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.command == "POST" and self.path.rstrip("/").endswith("/chat/completions"):
                path = out_dir / f"{next(counter):03d}.json"
                path.write_text(json.dumps(json.loads(body), indent=1), encoding="utf-8")
                print(f"saved {path}", flush=True)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
            request = urllib.request.Request(upstream + self.path, data=body or None, headers=headers, method=self.command)
            try:
                response = urllib.request.urlopen(request, timeout=600)
            except urllib.error.HTTPError as error:
                response = error
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in HOP_HEADERS:
                    self.send_header(key, value)
            self.end_headers()
            while chunk := response.read(4096):  # relay as it arrives so SSE streams keep flowing
                self.wfile.write(chunk)
                self.wfile.flush()

        do_GET = do_POST = do_DELETE = relay

    print(f"proxy 127.0.0.1:{port} -> {upstream}, saving to {out_dir}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Proxy).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument("--upstream", default="http://127.0.0.1:1234")
    parser.add_argument("--out-dir", type=Path, default=Path("out/harness_capture"))
    parser.add_argument("--extract", type=Path, help="Saved request to turn into a profile.")
    parser.add_argument("--harness")
    parser.add_argument("--version")
    parser.add_argument("--profiles-dir", type=Path, default=Path("data/harness_profiles"))
    args = parser.parse_args()
    if not args.extract:
        serve(args.port, args.upstream, args.out_dir)
        return
    if not (args.harness and args.version):
        parser.error("--extract needs --harness and --version")
    profile = extract_profile(json.loads(args.extract.read_text(encoding="utf-8")), args.harness, args.version,
                              date.today().isoformat())
    args.profiles_dir.mkdir(parents=True, exist_ok=True)
    target = args.profiles_dir / f"{args.harness}.json"
    target.write_text(json.dumps(profile, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {target}: {len(profile['tools'])} tools, system prompt {len(profile['system'] or '')} chars")


if __name__ == "__main__":
    main()
