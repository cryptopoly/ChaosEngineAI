# Code quality: performance, modularisation, refactoring

The security rules have the same scope and stay in [CLAUDE.md](../../CLAUDE.md#security).

These rules came out of the v0.7.6 → v0.8.0 refactor + audit. Apply them
to every PR that touches a backend module > 500 LOC, a hook > 400 LOC,
or any file that mutates worker subprocess / file-system / network
state. Skip on trivial typo fixes, doc-only edits, and one-line bug
patches.

## Performance

- **Lazy-import heavy deps.** `torch`, `diffusers`, `mlx`, `mlx_lm`,
  `mlx_vlm`, `transformers`, `nunchaku`, `bitsandbytes`, `huggingface_hub`,
  `gguf` are all multi-second imports. Put them inside the function that
  needs them, not at module top, unless the file is *only* loaded when
  inference is about to run. Backend startup target: `python -X importtime
  backend_service.app` < 2 s.
- **Process isolation for memory hogs.** Models > 1 GB stay in subprocess
  workers (MLX worker, sd-cli). Never load them in the
  FastAPI parent — a stuck pipeline takes the whole backend down with it.
- **Always release before reload.** Before swapping models, call the
  engine's `unload_model()` (or equivalent) so the OS reclaims the RAM
  before the next snapshot is mapped in. Two 47 GB workers = a 96 GB RAM
  exhaustion bug, not a feature.
- **No re-render thunder in React.** New object literals in `useMemo` /
  `useState` initialisers without a stable dep array are silent
  performance killers. Run the React Profiler on any tab > 200 LOC of
  state before shipping.
- **Profile before optimizing.** Don't rewrite a hot path on intuition —
  capture a number first (`scripts/perf-baseline.py`, the React Profiler,
  `python -X importtime`), then measure again after the
  change on the same computer.

### Budgets

What the app may cost is held by counts and sizes, not by times, so a busy computer cannot fail them. When one fails,
look for what came back before you raise the limit; raise it only for something the user gets in return, and say so in
the commit.

| What | Now | Limit | Where |
|------|-----|-------|-------|
| `/api/workspace` with 200 chats, first answer | 329 KB | 500 KB | `tests/test_budgets.py` |
| The same, each later poll of the window | 20 KB | 40 KB | `tests/test_budgets.py` |
| Programs started, threads started, files read per later poll | 2, 0, 13 (macOS) | 2 on macOS and 0 elsewhere, 0, 40 | `tests/test_budgets.py` |
| Pictures list and clips list, per entry of 100 | 950 and 990 bytes | 1,500 bytes | `tests/test_budgets.py` |
| Components rendered per key press, 200 messages and 200 chats | 8 | 14 | `e2e/tests/82-budgets.spec.ts` |
| Components rendered per new word of a reply, same chat | 61 | 100 | `e2e/tests/82-budgets.spec.ts` |
| Requests of a hidden window, on every tab and film step | 0, three named exceptions | 0 | `e2e/tests/82-budgets.spec.ts` |
| Clips playing out of view; clips held in memory (300 clips) | 0; 24 at most | 0; 24 | `e2e/tests/78-large-galleries.spec.ts` |
| First script and stylesheet of the built page | 4.05 MB, 416 KB | 4.3 MB, 470 KB | `scripts/check-page-size.mjs`, in the desktop build |

The Playwright specs do not run in CI: run them when you touch the chat page or a poll.

## Modularisation

- **File-size soft caps.** Backend modules > 600 LOC, hooks > 400 LOC,
  components > 500 LOC, Rust modules > 800 LOC are a refactor signal —
  not an automatic block, but a prompt for the next change to extract
  before adding. The v0.8.0 pattern is: pull a coherent subset into a
  sibling module taking dependencies as kwargs, leave thin wrappers in
  the original site, re-export so test mock paths and existing imports
  don't break.
- **Single-purpose modules.** A file's docstring should fit in one
  paragraph. If you can't summarise what it does without "and also …",
  split it. Bundle by *responsibility*, not by *type* (don't dump every
  helper into `helpers.py`).
- **Re-exports preserve call sites.** When extracting from a module that
  has external callers, re-export the moved symbol from the original
  module path. Tests that patch `module._private` keep patching, imports
  in other packages keep working, and the diff stays surgical.
- **No premature abstraction.** Three similar lines is fine. Don't create
  a `BaseEngine` / `Strategy` / `Plugin` interface for two callers — wait
  until there are five. Half-finished abstractions cost more than copies.
- **Cross-platform from the first line.** `pathlib.Path` (Python),
  `PathBuf` (Rust), `path.posix` vs `path.win32` (Node). Never hardcode
  `/tmp`, `~/.cache`, or `\\` — use the platform-aware primitive.

## When to refactor vs ship

- Bug fix → ship the surgical patch, leave the surrounding module alone.
- Feature add → if the target file is already over the soft cap, do an
  extract pass before adding. Otherwise add inline.
- Refactor pass → bundle multiple extracts in a single PR with a clear
  phase number.
