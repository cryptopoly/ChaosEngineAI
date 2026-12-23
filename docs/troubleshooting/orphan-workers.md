# Orphan workers

Each engine runs as a program of its own: the MLX worker, `llama-server`, MTPLX, TensorFold, Splash and vLLM. When the
app stops, they stop too. After a crash one can stay behind and hold memory.

The app looks for such leftovers by itself, ends them, and says so: **Server > Overview** then shows **Orphaned backend
workers were cleaned up**. You do not have to do anything. After a crash of the whole app, the next start clears what
is left.

## Look yourself

```bash
./scripts/chaosengine-cli runtime | jq '.recentOrphanedWorkers'
```

Each entry has:

- `pid`: the number of the process.
- `kind` and `label`: which engine, for example `mlx_worker`, `llama_server` or `mtplx`.
- `action`: `terminated` or `killed` means it is gone. `kill_failed` means it is still there.
- `detectedAt`: when the app found it.

An entry goes away by itself after a while.

## End one by hand

Only for `kill_failed`, or for a leftover while the app is closed:

```bash
# macOS / Linux
ps aux | grep -E "llama-server|mlx_worker|mtplx"
kill <pid>        # wait a few seconds
kill -9 <pid>     # only if it is still there

# Windows
taskkill /F /PID <pid>
```

## Report it

If leftovers keep coming back, open an issue with the entries above, the text from **Settings > Diagnostics > Copy
diagnostics**, and what you did before: which model you loaded and unloaded.

## See also

- [FAQ](faq.md)
- [E2E testing](../testing/e2e-testing.md)
