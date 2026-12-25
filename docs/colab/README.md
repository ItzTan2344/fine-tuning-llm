# Using Colab GPUs from the CLI

For agents and humans driving Colab with the `colab` command. Run everything from the repo root in PowerShell.

## 1. Get a runtime

1. Run `colab sessions`. If a named session is listed, use it. If the name is `[?]`, the runtime was started in the
   browser: go to step 3. Don't request a second GPU; the account limit returns HTTP 412.
2. If nothing is listed, run `colab new -s <name> --gpu L4` **once**. It already retries for a few minutes.
   Omit `--high-mem`: it does nothing for L4, which comes with about 52 GB RAM anyway.
3. If that fails with **503**, stop retrying. This is Google's backend, not our auth, network or config
   ([#282](https://github.com/googlecolab/google-colab-cli/issues/282)). Agents: ask the user to connect the GPU at
   https://colab.research.google.com and keep the tab open. Then attach it:

```powershell
& "$(uv tool dir)\google-colab-cli\Scripts\python.exe" training/colab_attach.py -s <name>
```

Use the CLI's own Python as shown; the repo's `.venv` doesn't have `colab_cli`. If several runtimes are active, add
`--endpoint <id>` from `colab sessions`.

Avoid `colab run --gpu L4` while 503s last: it always requests a new runtime and can't use an attached one.

`colab usage` doesn't print which GPUs the account may request, but it logs them (allowed, not necessarily available):

```powershell
colab usage; Select-String '"eligibleGpus":[^\]]*' "$HOME\.config\colab-cli\colab.log" | Select-Object -Last 1 | ForEach-Object { $_.Matches.Value }
```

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
  don't stop it. Apply our fix, and reapply it after every CLI upgrade or reinstall:

```powershell
& "$(uv tool dir)\google-colab-cli\Scripts\python.exe" training/patch_colab_cli.py
```

## 3. Finish

- `colab stop -s <name>` **shuts down the GPU and loses its files**, even for an attached browser runtime. Download the
  results first. Agents: ask before stopping a runtime the user started, and never use `colab stop --all`.
- A connected runtime uses compute units even when idle. Check with `colab usage`, and tell the user if you leave one on.
