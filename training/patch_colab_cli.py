"""Fix `colab exec` failing with "Connection was lost." and then hanging (googlecolab/google-colab-cli#285).

The kernel websocket can take 15-40 s to open, but the client gives up after 10 s, and its
non-daemon thread then keeps the process alive. Safe to rerun; rerun after every
`uv tool upgrade google-colab-cli`. From PowerShell at the repo root:

    & "$(uv tool dir)\\google-colab-cli\\Scripts\\python.exe" training/patch_colab_cli.py
"""
import importlib.util
import os
from pathlib import Path

PATCHES = [
    ("jupyter_kernel_client", "constants.py",
     b'os.getenv("REQUEST_TIMEOUT", 10)', b'os.getenv("REQUEST_TIMEOUT", 60)'),
    ("jupyter_kernel_client", "wsclient.py",
     b"Thread(target=self._run_websocket)", b"Thread(target=self._run_websocket, daemon=True)"),
]


def patched(source, old, new):
    """Return `source` with `old` replaced by `new`, or None if that is already done."""
    if new in source:
        return None
    if source.count(old) != 1:
        raise SystemExit(f"Expected exactly one {old.decode()!r}; the CLI changed, check if #285 is fixed upstream.")
    return source.replace(old, new)


def main():
    todo = []
    for package, name, old, new in PATCHES:
        path = Path(importlib.util.find_spec(package).origin).with_name(name)
        todo.append((path, patched(path.read_bytes(), old, new)))
    for path, content in todo:  # only write once every patch is known to apply
        if content is not None:
            # uv hard-links installed files to its cache, so replace the file instead of editing it in place.
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(content)
            os.replace(tmp, path)
        print(f"{'already patched' if content is None else 'patched'}: {path}")


if __name__ == "__main__":
    main()
