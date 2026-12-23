# Automation

`chaosengine-cli` works in shell pipelines, with `jq` and in CI. This page has
the patterns that work.

## Exit code contract

| Exit | Meaning |
|---|---|
| **0** | Success. |
| **non-zero** | Backend error (4xx / 5xx), network failure, or invalid arguments. The body of the error response is written to stderr; stdout is empty. |

Specifically for the E2E suite (`scripts/e2e_test_suite.py`):

| Exit | Meaning |
|---|---|
| **0** | Every phase passed or was correctly skipped. |
| **1** | At least one phase had a `fail` check (regression). |
| **2** | Backend was not reachable; suite could not run. |

## Output formats

By default the CLI writes structured JSON to stdout. Specific subcommands
add helpful surfacing:

- **`prompt`** prints the text of the reply. `--stream` prints it as it
  comes, `--metrics` adds a JSON object with the speed and token counts, and
  `--quiet` leaves the text out.
- **`image-progress` / `video-progress`** print one snapshot; use `watch`
  to follow a run.
- **`server-logs`** and **`server-events`** print one JSON object per line
  until you press Ctrl+C.

```bash
./scripts/chaosengine-cli status | jq '.runtime | {state, engine, loadedModel}'
```

## Headless backend

For CI, run the backend without the app. Start it with the Python of its
[install](../getting-started/headless-install.md): the backend runs with the Python
that starts it.

```bash
nohup .venv/bin/python scripts/chaosengine-cli serve > /var/log/chaosengine.log 2>&1 &
echo $! > /var/run/chaosengine.pid

# Wait for readiness
for _ in $(seq 1 60); do
    ./scripts/chaosengine-cli health 2>/dev/null && break
    sleep 1
done
```

On Linux, a systemd unit is cleaner. Set a fixed API key there, or other
programs need the new one after each start:

```ini
# /etc/systemd/system/chaosengine.service
[Unit]
Description=ChaosEngineAI backend
After=network.target

[Service]
Type=simple
User=chaosengine
WorkingDirectory=/opt/ChaosEngineAI
ExecStart=/opt/ChaosEngineAI/.venv/bin/python /opt/ChaosEngineAI/scripts/chaosengine-cli serve
Restart=on-failure
Environment=CHAOSENGINE_HOST=127.0.0.1
Environment=CHAOSENGINE_PORT=8876
# holds one line: CHAOSENGINE_API_TOKEN=...
EnvironmentFile=/etc/chaosengine.env

[Install]
WantedBy=multi-user.target
```

## CI gate (GitHub Actions example)

```yaml
- name: Install
  run: |
      python3 -m venv .venv
      .venv/bin/pip install -e ".[desktop]"

- name: Start backend
  run: |
      nohup .venv/bin/python scripts/chaosengine-cli serve > backend.log 2>&1 &
      for _ in $(seq 1 60); do
          ./scripts/chaosengine-cli health 2>/dev/null && break
          sleep 1
      done

- name: E2E smoke
  run: ./scripts/e2e_test_suite.py --smoke

- name: Shutdown
  if: always()
  run: ./scripts/chaosengine-cli server-shutdown || true

- name: Upload backend log
  if: always()
  uses: actions/upload-artifact@v4
  with:
      name: backend-log
      path: backend.log
```

The pre-build check (`scripts/pre-build-check.sh`) already runs the E2E
smoke as its last step.

## Retry + back-off

The CLI sends each call once. To try again after a failure, use a loop:

```bash
for try in 1 2 3; do
    if ./scripts/chaosengine-cli load "$MODEL" --spec; then
        break
    fi
    echo "Load attempt $try failed, retrying..." >&2
    sleep $((try * 5))
done
```

## Long installs

`mtplx-install`, `tensorfold-install`, `mflux-install`, `ltx2-install`,
`wan-install` and `gpu-bundle-install` run in the background. Without options
they return at once with the state of the job. With `--wait` they print each step
to stderr and end when the install does, with exit code 1 if it failed:

```bash
./scripts/chaosengine-cli mtplx-install --wait || echo "install failed"
```

To look at the job yourself, ask for its status until `done` is true:

```bash
./scripts/chaosengine-cli call GET /api/setup/install-mtplx/status \
    | jq '{phase, percent, done, error}'
```

`cuda-torch-install` always waits.

## Leftover engines

The backend ends engines that a crash left behind, and lists them for a while:

```bash
./scripts/chaosengine-cli runtime \
    | jq '[.recentOrphanedWorkers[] | select(.action == "kill_failed")] | length'
```

Anything but 0 needs a look: see
[Orphan workers](../troubleshooting/orphan-workers.md).

## See also

- [Pre-build check](../testing/pre-build-check.md) — the canonical CI gate.
- [E2E testing](../testing/e2e-testing.md) — the suite this CLI drives.
