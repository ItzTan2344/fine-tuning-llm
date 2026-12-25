"""Create a Colab runtime through Google's public Colab API instead of `colab new`.

`colab new` uses an older endpoint that returns HTTP 503 for L4/A100/G4 and is due to be shut down
(googlecolab/google-colab-cli#282, #289). This needs a free one-time setup: docs/colab/README.md.
From PowerShell at the repo root; without --gpu it only lists the GPUs the account may request:

    & "$(uv tool dir)\\google-colab-cli\\Scripts\\python.exe" training/colab_new.py [-s v53 --gpu L4]
"""
import argparse
import os
import time
import uuid

API = "https://colaboratory.googleapis.com/v1beta/"


def make_call(session, project):
    def call(method, path, **kwargs):
        response = session.request(method, API + path, headers={"x-goog-user-project": project},
                                   timeout=120, **kwargs)
        if not response.ok:
            raise SystemExit(f"{method} {path} failed: HTTP {response.status_code}\n{response.text}")
        return response.json()
    return call


def eligible_specs(call):
    return [s["key"] for s in call("GET", "runtimespecs").get("runtimeSpecs", []) if s.get("eligible")]


def create(call, gpu, wait_seconds=300):
    """Create a runtime with `gpu` and return it as the API describes it, or exit with Google's reason."""
    specs = [k for k in eligible_specs(call) if k["accelerator"] == gpu]
    if not specs:
        raise SystemExit(f"This account may not request {gpu}. Run without --gpu to list what it may.")
    # Prefer the standard shape; some GPUs only come in one.
    spec = min(specs, key=lambda k: k["shape"] != "SHAPE_STANDARD")
    op = call("POST", "runtimes", params={"requestId": str(uuid.uuid4())}, json={"runtimeSpec": spec})
    deadline = time.monotonic() + wait_seconds
    while not op.get("done"):
        if time.monotonic() > deadline:
            raise SystemExit(f"Still creating after {wait_seconds}s. It may yet start and use compute units: "
                             "check `colab sessions` before trying again.")
        time.sleep(1)
        op = call("GET", op["name"] + ":wait", params={"timeout": "30s"})
    if "error" in op:
        raise SystemExit(f"Google refused the runtime: {op['error']}")
    return op["response"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--session", help="Local name for the new runtime (required with --gpu)")
    parser.add_argument("--gpu", type=str.upper, help="For example L4, A100, G4 or T4")
    parser.add_argument("--project", default=os.getenv("COLAB_QUOTA_PROJECT"),
                        help="Google Cloud project ID with the Colab API enabled (default: $COLAB_QUOTA_PROJECT)")
    args = parser.parse_args()
    if not args.project:
        parser.error("no Google Cloud project; do the one-time setup in docs/colab/README.md")
    if args.gpu and not args.session:
        parser.error("--gpu needs --session")

    from colab_attach import register
    from colab_cli.common import state

    call = make_call(state.client.session, args.project)
    if not args.gpu:
        for k in eligible_specs(call):
            print(k["accelerator"], k["variant"], k["shape"])
        return
    if args.session in state.sync_sessions()[0]:
        raise SystemExit(f"Session '{args.session}' already exists; use it or choose another name.")
    runtime = create(call, args.gpu)
    url = runtime["connectionInfo"]["url"].rstrip("/")
    for a in state.client.list_assignments():
        if a.runtime_proxy_info.url.rstrip("/") == url:
            return register(state, a, args.session)
    raise SystemExit(f"{runtime['name']} is running and using compute units, but `colab` can't see it. "
                     "Stop it at https://colab.research.google.com (Runtime > Manage sessions).")


if __name__ == "__main__":
    main()
