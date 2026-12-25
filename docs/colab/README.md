# Using Colab GPUs from the CLI

For agents and humans driving Colab with the `colab` command. Run everything from the repo root in PowerShell.

## 1. Get a runtime

1. Run `colab sessions`. If a named session is listed, use it. If the name is `[?]`, the runtime was started in the
   browser: go to step 4. Don't request a second GPU; the account limit returns HTTP 412.
2. If nothing is listed, create one through Google's public API. This needs the [one-time setup](#one-time-setup):

```powershell
& "$(uv tool dir)\google-colab-cli\Scripts\python.exe" training/colab_new.py -s <name> --gpu L4
```

   Leave out `-s` and `--gpu` to list the GPUs this account may request (allowed, not necessarily available). That
   creates nothing. After it says `Attached`, use normal `colab` commands.
3. If the setup isn't done, try `colab new -s <name> --gpu L4` **once**. It retries for a few minutes by itself. Omit
   `--high-mem`: it does nothing for L4, which comes with about 52 GB RAM anyway. A **503** comes from Google's old
   endpoint, not our auth, network or config ([#282](https://github.com/googlecolab/google-colab-cli/issues/282)), so
   don't keep retrying.
4. If neither works, connect the GPU at https://colab.research.google.com (agents: ask the user to) and keep the tab
   open. Then attach it:

```powershell
& "$(uv tool dir)\google-colab-cli\Scripts\python.exe" training/colab_attach.py -s <name>
```

Use the CLI's own Python as shown; the repo's `.venv` doesn't have `colab_cli`. If several runtimes are active, add
`--endpoint <id>` from `colab sessions`.

Avoid `colab run --gpu L4` while 503s last: it always requests a new runtime through the old endpoint.

### One-time setup

The public API needs a Google Cloud "quota project". It's free, and upstream says no billing account is needed. Only the
account owner can do this, signed in with the **same Google account as Colab**:

1. Create a project at https://console.cloud.google.com/projectcreate and note its **project ID**.
2. With that project selected, open https://console.cloud.google.com/apis/library/colaboratory.googleapis.com and click
   **Enable**.
3. Save the ID for future terminals, then open a new one (restart running agents too): `setx COLAB_QUOTA_PROJECT <project-id>`
4. Check it by running `training/colab_new.py` as above without `-s` or `--gpu`. It should list GPUs. If you just enabled
   the API, a 403 can last a few minutes.

Don't commit the project ID; this repo is public.

**Status (2026-12-25):** Google accepts our login on this API, but we haven't created a runtime with it yet, so we don't
know if it avoids the 503s. Update this note after the first real attempt. The old endpoint is due to be shut down
([#289](https://github.com/googlecolab/google-colab-cli/issues/289)). `google-colab-cli` 1.0 should support the public API
itself; once our CLI does, `colab_new.py` can go.

## 2. Use it

```powershell
colab upload -s <name> local.tar.gz /content/local.tar.gz
colab exec -s <name> -f script.py
colab download -s <name> /content/out.log out.log
```

`colab exec` runs Python and fails after 30 s without output (`--timeout 0` removes the limit). Start training as a
detached process so it doesn't depend on the CLI connection, then poll the log with short `exec` calls:

```python
import subprocess
subprocess.Popen("python train.py > /content/train.log 2>&1", shell=True, start_new_session=True)
```

- **One-liners:** pipe code in, as there is no `-c` flag: `'print(1)' | colab exec -s <name>`
- **Folders:** `upload` and `download` take one file. Use `tar -czf data.tar.gz <folder>`, upload it, then extract it with
  `tarfile` through `colab exec`. Create remote folders first.
- **`Connection was lost.`, or `exec` never exits:** the CLI gave up on a slow connection; the runtime is usually fine, so
  don't stop it. Kill the hung `exec` and retry. Apply our fix, and reapply it after every CLI upgrade or reinstall:

```powershell
& "$(uv tool dir)\google-colab-cli\Scripts\python.exe" training/patch_colab_cli.py
```

## 3. Finish

- `colab stop -s <name>` **shuts down the GPU and loses its files**, even for an attached browser runtime. Download the
  results first. Agents: ask before stopping a runtime the user started, and never use `colab stop --all`.
- A connected runtime uses compute units even when idle. Check with `colab usage`, and tell the user if you leave one on.
