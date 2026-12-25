# `colab-cli` Session Difficulties & Constraints Log

- **Date:** 2026-12-25
- **CLI version:** `google-colab-cli` (`colab.exe`) `0.8.1` (installed via `uv` on Windows / PowerShell 5.1)
- **Context:** Provisioning an L4/A100 GPU runtime and running `v5.3-rebal` (`Qwen/Qwen3.5-4B` BF16 LoRA, 8K context, 2 epochs) via `training/train_qwen35.py`.

---

## Summary of Issues

| # | Severity | Area | Short Description |
| --- | --- | --- | --- |
| 1 | **Blocker** | Provisioning | `POST /tun/m/assign` hangs ~31s then returns HTML `503` for `A100`, `L4`, `G4` while web UI connects immediately |
| 2 | **High** | Public API | `--public-api` only affects `list_assignments()`; `assign()` and `unassign()` still hardcode legacy `/tun/m/assign` |
| 3 | **High** | Session Mgmt | No `attach` / `adopt` command for browser-created or orphan (`[?]`) runtimes returned by `colab sessions` |
| 4 | **High** | Execution | `colab exec` hangs indefinitely after `RuntimeError: Connection was lost.` on stale/reused `kernel_id` |
| 5 | **Medium** | Long Jobs | No detached/background job runner or log-follow command; `colab exec` relies on a live websocket |
| 6 | **Low** | Inspection | No read-only accelerator entitlement / availability check (`colab usage` only shows balance & active count) |
| 7 | **Low** | File Transfer | `colab upload` / `download` is single-file only (no recursive dir sync or compression) |
| 8 | **Low** | Ergonomics | Executable is `colab` (not `colab-cli`), and `colab exec` has no `-c` inline-code flag |

### Status (updated 2026-12-25 21:30)

| # | Status |
| --- | --- |
| 1 | **Possible workaround, needs a one-time setup.** `colab new` uses an old endpoint that is due to be shut down ([#289](https://github.com/googlecolab/google-colab-cli/issues/289)); the 503s themselves are Google's side ([#282](https://github.com/googlecolab/google-colab-cli/issues/282)). `training/colab_new.py` creates runtimes through the public API instead. Not yet tried with a real GPU. Fallback: connect in the browser, then attach. |
| 2 | **Worked around for creating:** `training/colab_new.py`. Correction: the public API does support creating and deleting; only the CLI lacks it (upstream PR [#260](https://github.com/googlecolab/google-colab-cli/pull/260), planned for 1.0). This account gets HTTP 403 there until a Google Cloud quota project is set. `colab stop` still uses the old endpoint. |
| 3 | **Worked around:** `training/colab_attach.py`. |
| 4 | **Fixed locally:** `training/patch_colab_cli.py`. The cause was not a stale `kernel_id`: the websocket took 16-17 s to open, the client gave up after 10 s, and a non-daemon thread kept the process alive ([#285](https://github.com/googlecolab/google-colab-cli/issues/285)). Rerun after each CLI upgrade. The 21:14 recurrence below was the same bug, just before the patch. |
| 5 | **Workaround documented** (detached process plus log polling). |
| 6 | **Worked around:** `training/colab_new.py` without `--gpu` lists them after the setup; until then `colab usage` logs `eligibleGpus` to `~/.config/colab-cli/colab.log`. Both show entitlement, not availability. |
| 7 | **Workaround documented** (tar, upload, extract). |
| 8 | **Workaround documented:** pipe code into `colab exec`. |

Workarounds are in `docs/colab/README.md`.

---

## Detailed Findings

### 1. High-tier GPU assignment (`A100`, `L4`, `G4`) hangs ~31s and returns HTML `503`
- **Observed behavior:**
  - `colab --logtostderr run --gpu A100`, `--gpu L4`, and `--gpu G4` all passed the initial `GET https://colab.research.google.com/tun/m/assign?...` check (`200 OK` in `<0.5s`).
  - The subsequent `POST /tun/m/assign?...` hung for **~31.0 seconds** on every attempt and returned Google's generic HTML error page (`503. That's an error.`), entering the exponential backoff retry loop (`Assignment request failed; retrying in 10s`).
  - On the **same account at the same time**:
    - `--gpu T4` provisioned in `3.3s` (`200 OK`).
    - `--gpu H100` failed fast (`<0.6s`) with `400 Bad Request` (not entitled).
    - Connecting a new notebook to **L4 (High RAM)** in the Colab web UI succeeded immediately (`gpu-l4-s-ass1a1-2jkn9hvwolwoo`, `2.73 CU/hr`).
- **Impact:** Completely prevents CLI-only provisioning of BF16-capable GPUs (`L4`, `A100`, `G4`), and mimics a capacity outage even when capacity is available.
- **Workaround used:** Provision the L4 runtime manually in the browser, then attach via `colab-cli`.
- **Suggested fix:** Investigate header/payload differences vs. the Colab web frontend or migrate `assign()` to the Colab Public API (`colaboratory.googleapis.com`). Also surface a clearer message when `/tun/m/assign` times out at ~30s with an HTML `503`.

### 2. `--public-api` does not cover `assign()` or `unassign()`
- **Observed behavior:** Passing `colab --public-api --logtostderr run --gpu A100 ...` still issued `GET`/`POST` to `https://colab.research.google.com/tun/m/assign`.
- **Root cause in `colab_cli/client.py` (v0.8.1):**
  - `self.use_public_api` is only checked in `list_assignments()` (`client.py:360-363`, calling `/v1beta/runtimes`).
  - `assign()` (`client.py:431-517`) and `unassign()` (`client.py:419-428`) unconditionally build URLs against `self.colab_domain` (`https://colab.research.google.com/tun/m/...`).
- **Impact:** `--public-api` cannot be used to bypass legacy `/tun/m/assign` 503 failures, despite the CLI help text stating *"Use the Colab Public API (colaboratory.googleapis.com) instead of the legacy tunnel API."*
- **Suggested fix:** Implement runtime creation/deletion on `colaboratory.googleapis.com` when `--public-api` is enabled, or clarify in `--help` which commands actually use it.

### 3. Missing `attach` / `adopt` command for browser-created (`[?]`) sessions
- **Observed behavior:**
  - After connecting to L4 in the browser, `colab sessions` immediately detected it:
    `[?] gpu-l4-s-ass1a1-2jkn9hvwolwoo | Hardware: L4 | Shape: Standard | Variant: GPU`
  - Running `colab exec -s gpu-l4-s-ass1a1-2jkn9hvwolwoo ...` failed with `Session 'gpu-l4-s-ass1a1-2jkn9hvwolwoo' not found.`
- **Root cause:** `list_assignments()` already returns the full `runtime_proxy_info` (`url`, `token`, `endpoint`), and `common.py` refreshes proxy info for known local sessions, but there is no CLI subcommand to adopt an untracked `[?]` assignment into `sessions.json`.
- **Workaround used:** Register the endpoint under a local session alias (`v53`) in `sessions.json` (or a scratch `--config` file; note PowerShell 5.1's `Set-Content -Encoding UTF8` writes a UTF-8 BOM that breaks `json.load`).
- **Suggested fix:** Add `colab attach <endpoint> -s <name>` (or `colab sessions --adopt <endpoint> -s <name>`), and tolerate `utf-8-sig` when reading `sessions.json` on Windows.

### 4. `colab exec` hangs indefinitely after `RuntimeError: Connection was lost.`
- **Observed behavior:**
  - Using a custom `--config` file pointing to the browser L4 runtime, the first `colab exec -f probe_gpu.py` succeeded cleanly (creating a new kernel and saving its `kernel_id`).
  - Two subsequent `colab exec` invocations (one with piped stdin, one with `-f setup_env.py`) raised `RuntimeError: Connection was lost.` in `jupyter_kernel_client` and **never exited** (stayed alive as hung processes for 60–90s+ until manually killed).
- **Impact:** Blocks automated agent pipelines and requires external timeout/kill handling.
- **Suggested fix:**
  1. Ensure `colab exec` exits promptly with a non-zero exit code when the websocket drops (check non-daemon client threads on teardown).
  2. Automatically fall back to creating a fresh kernel (or retrying once after clearing the cached `kernel_id`) when reconnecting to a cached `kernel_id` fails.

### 5. No detached/background job execution or log-streaming primitive
- **Observed behavior:** `colab exec` executes synchronously over a Jupyter kernel websocket. For a 30–60+ minute training job (`train_qwen35.py`), holding a single websocket open is fragile (any transient drop breaks visibility and risks leaving state ambiguous).
- **Workaround used:** Launch training via a small Python wrapper using `subprocess.Popen(..., start_new_session=True)` writing to `/content/work/train.log` + `/content/work/train.pid`, and poll with a separate `check_train.py` script via `colab exec -f`.
- **Suggested fix:** Add a `--detach` / `colab jobs` or `colab exec --background --log <path>` helper (or reliable non-interactive `colab ssh -- <cmd>` fallback without requiring pre-existing SSH keys).

### 6. No read-only accelerator availability / entitlement check
- **Observed behavior:** `colab usage` only prints compute unit balance, burn rate, and active assignment count. Checking whether `A100` / `L4` / `H100` is entitled or available requires attempting a billable `colab new` / `colab run`.
- **Suggested fix:** Add a `colab accelerators` / `colab quotas` command (or expose entitlement/tier info in `colab usage`).

### 7. Single-file `colab upload` / `download` with no directory or archive helper
- **Observed behavior:** `colab upload` only transfers one file per call. Uploading `train.jsonl` (8.3 MB) + `val.jsonl` (3.5 MB) uncompressed is slow and requires pre-creating remote directories via `colab exec`.
- **Workaround used:** `tar -czf` locally (11.8 MB → 658 KB, ~18× smaller), upload one archive, and extract remotely in Python.
- **Suggested fix:** Support `-r` / directory upload & download (with automatic gzip/tar streaming) and auto-create parent directories on upload.

### 8. Minor CLI ergonomics
- **Command name:** Package is `google-colab-cli` / often referred to as `colab-cli`, while the installed binary is `colab` (`colab.exe`).
- **Inline execution:** `colab exec` supports `-f <file>` and stdin, but not `-c "<python>"`, making quick one-liners awkward in PowerShell.

---

## Ongoing Session Notes (Training & Artifact Download)

- **21:14 (+07:00) — Intermittent `RuntimeError: Connection was lost.` hang on default `v53` session:** Confirmed issue #4 is not limited to custom `--config` files — a routine `colab exec -s v53 -f check_train.py` check-in also hit `RuntimeError: Connection was lost.` and hung until killed, then succeeded in ~2s on immediate retry. Running training detached (`start_new_session=True`) prevented any disruption to the training process.
  - **Resolved:** `colab.log` shows this connection took 36 s (21:14:21 to 21:14:57), over the old 10 s limit. The patch was applied at 21:15:31 and waits up to 60 s. If it happens again, check that `training/patch_colab_cli.py` prints `already patched`, then log the connection time here.
