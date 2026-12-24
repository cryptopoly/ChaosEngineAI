# Release checklist

Run all of it before a release: a version tag or a build that goes to users. Automated via
`./scripts/pre-build-check.sh`. Signing and notarising steps are in [RELEASE.md](../../RELEASE.md).

It is not for every edit, commit or PR. Outside a release, run only the part your change touches:

| You changed | Run |
|---|---|
| Inference routing, engine implementations, cache strategies or setup install endpoints | the full `./scripts/e2e_test_suite.py` in section 1 |
| A catalog row | `audit-catalog-repos.py` in section 1 |
| A user-visible feature, engine wiring, model family, install endpoint, or cache/spec-dec strategy | the new feature gate in section 1 |
| A dependency or a pin | sections 2 and 3 |
| `cache_compression/`, or the DFlash draft model registry | section 4 |
| Staging, the runtime archive or the release build | section 5 |
| Text people read, or a locale file | section 6 |

Everything else follows the everyday test rule in [CLAUDE.md](../../CLAUDE.md#tests).

## 1. Tests
- [ ] `.venv/bin/python -m pytest tests/ -q` — all Python tests pass
- [ ] `npm test` — all TypeScript tests pass
- [ ] `npx tsc --noEmit` — no type errors
- [ ] `./scripts/e2e_test_suite.py --smoke` — fast smoke (≤60s) confirms backend + CLI surface intact
- [ ] `cargo test --manifest-path src-tauri/Cargo.toml` — Tauri shell tests (sidecar lifecycle, port wait)
- [ ] `.venv/bin/python scripts/audit-catalog-repos.py` — every Hub repo and pinned file in the catalogs exists (needs network; run when a catalog row changes and before a release)
- [ ] `.venv/bin/python scripts/measure-download-sizes.py` — the download size of every picture and clip model still matches the Hub; `--write` corrects the table (needs network; run when a catalog row changes)
- [ ] `./scripts/e2e_test_suite.py` (full) — every phase passes (or correctly skips). **Required for release builds and any PR touching inference routing, engine implementations, cache strategies, or setup install endpoints.** See [docs/E2E_TESTING.md](../../docs/E2E_TESTING.md).
- [ ] **New feature gate**: any user-visible feature, new engine wiring, new model family in catalog, new install endpoint, or new cache/spec-dec strategy MUST land alongside an E2E check in the relevant phase of `scripts/e2e_test_suite.py`. PRs that add a feature but no E2E check are incomplete. See *Adding new checks* in `docs/E2E_TESTING.md`.

## 2. Licences
- [ ] `THIRD_PARTY_NOTICES.md` is up to date — all bundled/vendored deps listed with correct licence types
- [ ] No new dependencies added without checking licence compatibility (must be MIT, Apache 2.0, BSD, or similar permissive)
- [ ] Shipped binaries (llama-server, llama-server-turbo) include MIT licence notice

## 3. Upstream Dependencies

Check every row, then run the freshness report and the security audit: [upstream-pins.md](upstream-pins.md).
Its two audit check boxes are part of this checklist.

## 4. Cache Strategy Health
- [ ] Native strategy `llama_cpp_cache_flags()` only emits standard types: `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`
- [ ] TurboQuant strategy returns `required_llama_binary() == "turbo"`
- [ ] Legacy `chaosengine` + `rotorquant` ids coerce to `turboquant` via `registry.resolve_legacy_id`
- [ ] DFlash `_COMMUNITY_PREFIXES` includes all common model repo prefixes
- [ ] New model families added to `DRAFT_MODEL_MAP` if draft checkpoints exist

## 5. Desktop Packaging
- [ ] `scripts/stage-runtime.mjs` stages both `llama-server` and `llama-server-turbo` if available
- [ ] Manifest includes `llamaServerTurbo` field
- [ ] The release bundle's `runtime-*.manifest.json` has `llamaServer` set and an empty `warnings` list (a null `llamaServer` means the prebuilt download failed; FU-107)
- [ ] The runtime archive stages the Setup installers: `tar -tzf src-tauri/resources/embedded/runtime-*.tar.gz | grep backend/scripts` lists `install-mflux.sh`, `install-ltx2-mlx.sh`, `install-mtplx.sh`, `install-tensorfold.sh` and the turbo server builders `build-llama-turbo.sh` / `build-llama-turbo.ps1` (FU-104, B1345)
- [ ] `src-tauri/src/backend.rs` sets `CHAOSENGINE_LLAMA_SERVER_TURBO` env var
- [ ] The runtime archive carries `licenses/` with `THIRD_PARTY_NOTICES.md` and the licence text of each staged binary (`llama.cpp.txt`, `llama-cpp-turboquant.txt`, `stable-diffusion.cpp.txt`)
- [ ] `release-constraints.txt` matches the tested environment: after any dependency upgrade, rerun `.venv/bin/python scripts/freeze-release-constraints.py` and commit the file (release builds install with `-c release-constraints.txt`; without it v0.9.8 shipped huggingface_hub 2.2 / mlx 0.32 / transformers 5.20 against a 1.33 / 0.31 / 5.5 test environment)
- [ ] In the packaged app, on each system: with nothing running the close button closes at once; while a reply or render runs it asks, Cancel keeps the app open and a second press closes. On macOS also Cmd+Q and the app menu's Quit (after a Tauri bump the Quit item that asks could be missing without a word). No test covers this wiring.

## 6. Localization (i18n)
- [ ] `npm run i18n:validate` passes — every locale parity check + ICU syntax compile + orphan key scan
- [ ] No hardcoded user-facing strings introduced in this release (`npm run i18n:extract` adds no key to its "used but NOT in en catalog" list; it reads each file's `useTranslation` namespace, and the only keys listed there by design are those of local `t` wrappers that add a prefix, as in `VoiceSetupCard.tsx`)
- [ ] All 10 shipping locales (`en`, `zh-CN`, `zh-TW`, `ja`, `de`, `ru`, `ko`, `fr`, `es`, `pt-BR`) reach ≥95 % coverage; missing keys auto-fall back to `en` at runtime
- [ ] `backend_service/locales/*/LC_MESSAGES/messages.mo` compiled via `pybabel compile`
- [ ] `src-tauri/locales/*.yml` updated for any new menu / tray strings
- [ ] Pseudo-locale `en-XA` smoke-tested for layout clipping on Setup + Diagnostics tabs (widest text surface)
- [ ] CJK font fallback stack present in `src/styles/01-tokens.css` (Apple Silicon + Windows + Linux paths)
- [ ] Per-feature translation workflow followed: new en-only strings ship with `null` placeholders in other locales (runtime falls back to `en`); follow-up PR fills translations (see FU-042+ tracker rows for cadence)
