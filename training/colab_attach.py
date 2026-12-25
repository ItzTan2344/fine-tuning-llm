"""Register a Colab runtime started in the web UI with the local `colab` CLI.

`colab new` often gets HTTP 503 for L4/A100/G4 while the web UI can allocate one
(googlecolab/google-colab-cli#282). See docs/colab/README.md. Connect the GPU in the browser, then attach here.
Run with the CLI's own interpreter, from PowerShell at the repo root:

    & "$(uv tool dir)\\google-colab-cli\\Scripts\\python.exe" training/colab_attach.py -s v53
"""
import argparse


def pick_runtime(assignments, sessions, name, endpoint=None):
    """Return the one server-side runtime to register as `name`, or exit with the reason."""
    if name in sessions:
        raise SystemExit(f"Session '{name}' already exists; use it or choose another name.")
    known = {s.endpoint: n for n, s in sessions.items()}
    if endpoint in known:
        raise SystemExit(f"{endpoint} is already attached as '{known[endpoint]}'.")
    free = [a for a in assignments if a.endpoint not in known and endpoint in (None, a.endpoint)]
    if not free:
        raise SystemExit("No unattached runtime found. Connect one at https://colab.research.google.com first.")
    if len(free) > 1:
        raise SystemExit("Several runtimes found; pass --endpoint: " + ", ".join(a.endpoint for a in free))
    return free[0]


def register(state, a, name):
    """Save assignment `a` in the CLI's session store as `name`."""
    from colab_cli.state import SessionState

    proxy = a.runtime_proxy_info
    state.store.add(SessionState(
        name=name, endpoint=a.endpoint, url=proxy.url, token=proxy.token,
        token_expires_at=proxy.expires_at(), variant=a.variant.name,
        accelerator=a.accelerator.value, machine_shape=a.machine_shape.name,
    ))
    print(f"Attached {a.endpoint} ({a.accelerator.value}) as '{name}'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-s", "--session", required=True, help="Local name to give the runtime")
    parser.add_argument("--endpoint", help="Runtime to attach when several are active (see `colab sessions`)")
    args = parser.parse_args()

    from colab_cli.common import state

    sessions, assignments = state.sync_sessions()
    register(state, pick_runtime(assignments, sessions, args.session, args.endpoint), args.session)


if __name__ == "__main__":
    main()
