#!/usr/bin/env node
/**
 * Pre-build quality gate for ChaosEngineAI.
 *
 * Python tests, TS tests, tsc, NOTICES grep, cache-strategy probe,
 * pins and versions, dependency audit, binaries and locales, on macOS,
 * Linux and Windows by leaning on Node's stdlib + spawn().
 * pre-build-check.sh runs this file, then adds the upstream freshness
 * report, the draft-mtp probe and the E2E smoke.
 *
 * Usage:
 *   node scripts/pre-build-check.mjs
 *   npm run pre-build-check
 *
 * Exit code 0 = all gates passed, 1 = at least one failure.
 *
 * Behaviour:
 *  - PASS / FAIL / WARN per check, summary at the end
 *  - FAIL is blocking; WARN is informational (e.g. turbo binary
 *    missing)
 *  - Output streams live so CI logs show progress without buffering
 */

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, statSync } from "node:fs";
import { homedir, platform } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

const results = [];
let passCount = 0;
let failCount = 0;
let warnCount = 0;

function pass(label) {
  passCount += 1;
  results.push(["PASS", label]);
}
function fail(label) {
  failCount += 1;
  results.push(["FAIL", label]);
}
function warn(label) {
  warnCount += 1;
  results.push(["WARN", label]);
}

/**
 * Run a command, stream stdout/stderr to the parent, return exit code.
 * `cmd` is the executable, `args` is an array. Cross-platform — Node's
 * child_process.spawnSync handles the .exe lookup on Windows when
 * `shell: true` is set, but we explicitly resolve venv Python below to
 * avoid PATH ambiguity.
 */
function run(cmd, args, options = {}) {
  const result = spawnSync(cmd, args, {
    stdio: "inherit",
    cwd: options.cwd ?? REPO_ROOT,
    env: { ...process.env, ...(options.env ?? {}) },
    shell: false,
  });
  if (result.error) {
    return { ok: false, code: -1, error: result.error };
  }
  return { ok: result.status === 0, code: result.status ?? -1 };
}

/**
 * Capture-mode invocation — used by the cache-strategy probe + upstream
 * commit checks where we need to inspect the output. Returns
 * { ok, stdout, stderr, code }.
 */
function capture(cmd, args, options = {}) {
  const result = spawnSync(cmd, args, {
    cwd: options.cwd ?? REPO_ROOT,
    env: { ...process.env, ...(options.env ?? {}) },
    encoding: "utf8",
    timeout: options.timeout ?? 30_000,
  });
  return {
    ok: !result.error && result.status === 0,
    code: result.status ?? -1,
    stdout: result.stdout ?? "",
    stderr: result.stderr ?? "",
  };
}

/** Locate the Python interpreter — venv first, then PATH. */
function venvPython() {
  const isWin = platform() === "win32";
  const candidates = isWin
    ? [
        path.join(REPO_ROOT, ".venv", "Scripts", "python.exe"),
        path.join(REPO_ROOT, ".venv", "bin", "python.exe"),
      ]
    : [
        path.join(REPO_ROOT, ".venv", "bin", "python"),
        path.join(REPO_ROOT, ".venv", "bin", "python3"),
      ];
  return candidates.find((p) => existsSync(p)) ?? (isWin ? "python" : "python3");
}

/**
 * A tool of node_modules, run with this Node. Not through npm.cmd or
 * npx.cmd: Node refuses to start a .cmd file without a shell on Windows
 * (EINVAL), so both checks failed there.
 */
function runNodeTool(file, args) {
  return run(process.execPath, [path.join(REPO_ROOT, "node_modules", ...file), ...args]);
}

console.log("=== ChaosEngineAI Pre-Build Checks ===\n");

// ------------------------------------------------------------------
// 1. Python tests
// ------------------------------------------------------------------
console.log("[1/9] Python tests...");
{
  const py = venvPython();
  const result = run(py, ["-m", "pytest", "tests/", "-q", "--tb=line"]);
  if (result.ok) pass("Python tests");
  else fail("Python tests — see output above");
}
console.log();

// ------------------------------------------------------------------
// 2. TypeScript tests
// ------------------------------------------------------------------
console.log("[2/9] TypeScript tests...");
{
  const result = runNodeTool(["vitest", "vitest.mjs"], ["run"]);  // what `npm test` runs
  if (result.ok) pass("TypeScript tests");
  else fail("TypeScript tests — see output above");
}
console.log();

// ------------------------------------------------------------------
// 3. TypeScript type checking
// ------------------------------------------------------------------
console.log("[3/9] TypeScript type checking...");
{
  const result = runNodeTool(["typescript", "bin", "tsc"], ["--noEmit"]);
  if (result.ok) pass("TypeScript types");
  else fail("TypeScript type errors — see output above");
}
console.log();

// ------------------------------------------------------------------
// 4. Licence notices
// ------------------------------------------------------------------
console.log("[4/9] Licence notices...");
{
  const noticesPath = path.join(REPO_ROOT, "THIRD_PARTY_NOTICES.md");
  if (!existsSync(noticesPath) || statSync(noticesPath).size === 0) {
    fail("THIRD_PARTY_NOTICES.md missing or empty");
  } else {
    const content = readFileSync(noticesPath, "utf8").toLowerCase();
    const required = [
      "llama.cpp",
      "llama-cpp-turboquant",
      "dflash-mlx",
      "turboquant",
      "mtplx",
      "mlx-video",
      "imageio-ffmpeg",
      "ACE-Step-1.5",
      "pytorch-wavelets",
    ];
    const missing = required.filter((dep) => !content.includes(dep.toLowerCase()));
    if (missing.length === 0) {
      pass("THIRD_PARTY_NOTICES.md — all key deps listed");
    } else {
      warn(`THIRD_PARTY_NOTICES.md — missing: ${missing.join(", ")}`);
    }
  }
}
console.log();

// ------------------------------------------------------------------
// 5. Cache strategy + FU-056 accelerator catalog validation
// ------------------------------------------------------------------
console.log("[5/9] Cache strategy + accelerator catalog validation...");
{
  const probe = `
from cache_compression import registry
registry.discover()
valid = {'f32','f16','bf16','q8_0','q4_0','q4_1','iq4_nl','q5_0','q5_1'}
nat = registry.get('native')
for bits in (0,):
    flags = nat.llama_cpp_cache_flags(bits)
    for i, f in enumerate(flags):
        if f.startswith('--cache-type-') and i+1 < len(flags):
            if flags[i+1] not in valid:
                print(f'INVALID: Native emits {flags[i+1]}')
tq = registry.get('turboquant')
if tq.required_llama_binary() != 'turbo':
    print('INVALID: TurboQuant not routing to turbo')
# FU-030 (2026-05-10): rotorquant + chaosengine were dropped. Their ids
# must coerce to turboquant via the legacy alias map; assert that here so
# regressions surface in CI rather than at runtime.
for legacy_id in ('rotorquant', 'chaosengine'):
    coerced = registry.resolve_legacy_id(legacy_id)
    if coerced != 'turboquant':
        print(f'INVALID: legacy id {legacy_id} did not coerce to turboquant (got {coerced})')
    if registry.get(legacy_id) is None:
        print(f'INVALID: legacy id {legacy_id} did not resolve via registry.get')
print('OK')
`.trim();
  const result = capture(venvPython(), ["-c", probe]);
  const out = `${result.stdout}\n${result.stderr}`;
  if (out.includes("INVALID")) {
    fail(`Cache strategy validation: ${out.trim()}`);
  } else if (!result.ok) {
    fail(`Cache strategy probe crashed (exit ${result.code}): ${out.trim()}`);
  } else {
    pass("Cache strategy validation");
  }
}
// FU-056 Phase 9: catalog ↔ backend invariant. Every accelerator the
// frontend catalog promises must have (a) a matching entry in the
// backend's _INSTALLABLE_PIP_PACKAGES allow-list — or in
// _MANUAL_INSTALL_MESSAGES for packages with no usable PyPI release
// (nunchaku, sageattention; FU-086), where the Install button shows
// build instructions — and (b) a capability flag on BackendCapabilities
// so the UI can render "Installed ✓" state. Probe walks the frontend TS
// source for the catalog rows and cross-checks both surfaces from the
// backend side.
{
  const catalogPath = path.join(
    REPO_ROOT,
    "src",
    "components",
    "acceleratorCatalog.ts",
  );
  if (!existsSync(catalogPath)) {
    fail(`acceleratorCatalog.ts missing at ${catalogPath}`);
  } else {
    const catalog = readFileSync(catalogPath, "utf8");
    // Pull every (pipPackage, capabilityField) pair out of the catalog
    // entries. The shape is "    pipPackage: \"X\"," — the TS parser
    // is dependency-free here on purpose; the catalog file shape is
    // stable and a regex catches drift just as well.
    const pipMatches = [...catalog.matchAll(/pipPackage:\s*"([^"]+)"/g)].map(
      (m) => m[1],
    );
    const capMatches = [...catalog.matchAll(/capabilityField:\s*"([^"]+)"/g)].map(
      (m) => m[1],
    );

    const probe = `
import sys
from backend_service.routes.setup import _INSTALLABLE_PIP_PACKAGES, _MANUAL_INSTALL_MESSAGES
from backend_service.inference.base import BackendCapabilities

# Frontend catalog rows the pre-build script extracted from TS.
PIP_PKGS = ${JSON.stringify(pipMatches)}
CAP_FIELDS = ${JSON.stringify(capMatches)}

missing_pip = [
    p for p in PIP_PKGS
    if p not in _INSTALLABLE_PIP_PACKAGES and p not in _MANUAL_INSTALL_MESSAGES
]
caps_fields = set(BackendCapabilities.__dataclass_fields__.keys())
missing_cap = [c for c in CAP_FIELDS if c not in caps_fields]

if missing_pip:
    print(f"INVALID: catalog pipPackage(s) missing from _INSTALLABLE_PIP_PACKAGES / _MANUAL_INSTALL_MESSAGES: {missing_pip}")
if missing_cap:
    print(f"INVALID: catalog capabilityField(s) missing from BackendCapabilities: {missing_cap}")
if not (missing_pip or missing_cap):
    print(f"OK: {len(PIP_PKGS)} accelerator(s), all wired")
`.trim();
    const result = capture(venvPython(), ["-c", probe]);
    const out = `${result.stdout}\n${result.stderr}`;
    if (out.includes("INVALID")) {
      fail(`Accelerator catalog invariant: ${out.trim()}`);
    } else if (!result.ok) {
      fail(`Accelerator catalog probe crashed (exit ${result.code}): ${out.trim()}`);
    } else {
      pass(`Accelerator catalog ↔ backend (${pipMatches.length} entries)`);
    }
  }
}
console.log();

// ------------------------------------------------------------------
// 6. Upstream dependency update check
// ------------------------------------------------------------------
console.log("[6/9] Upstream dependency check...");
{
  // Turbo fork: read version file (commit | branch | build_date) +
  // compare to live HEAD via git ls-remote. Mirrors the .sh exactly,
  // including the johndpope fork URL it tracks.
  const turboVersionFile = path.join(homedir(), ".chaosengine", "bin", "llama-server-turbo.version");
  if (existsSync(turboVersionFile)) {
    const localCommit = readFileSync(turboVersionFile, "utf8").split(/\r?\n/)[0]?.trim() ?? "";
    const lsRemote = capture("git", [
      "ls-remote",
      "https://github.com/TheTom/llama-cpp-turboquant.git",
      "refs/heads/feature/turboquant-kv-cache",
    ]);
    const remoteCommit = lsRemote.stdout.split(/\s+/)[0]?.trim() ?? "";
    if (remoteCommit && localCommit !== remoteCommit) {
      warn(`llama-server-turbo update available (local: ${localCommit.slice(0, 12)}, remote: ${remoteCommit.slice(0, 12)})`);
    } else if (remoteCommit) {
      pass("llama-server-turbo — up to date");
    } else {
      warn("llama-server-turbo — could not reach upstream");
    }
  } else {
    const buildScript = platform() === "win32" ? "scripts\\build-llama-turbo.ps1" : "scripts/build-llama-turbo.sh";
    warn(`llama-server-turbo — not installed (run ${buildScript})`);
  }

  // FU-030 dropped vendor/ChaosEngine; the staleness probe that lived
  // here used to walk ``vendor/ChaosEngine/.git`` and warn on commits
  // behind upstream. Removed alongside the vendored package.

  // FU-033: dflash-mlx pin sync. The ``[dflash-mlx]`` extra in
  // pyproject.toml and the ``stageOptionalRuntimePackages`` entry in
  // scripts/stage-runtime.mjs both pin to a specific git commit. They
  // drifted in May 2026 — pyproject was at v0.1.5.1 (8d8545d) while
  // stage-runtime still bundled v0.1.4.1 (f825ffb), shipping an old
  // binary in release builds even when the dev .venv ran new. Catch
  // future drift here rather than at first ``npm run stage:runtime``.
  const pinRe = /dflash-mlx\.git@([a-f0-9]+)/;
  const pyprojectPath = path.join(REPO_ROOT, "pyproject.toml");
  const stageRuntimePath = path.join(REPO_ROOT, "scripts", "stage-runtime.mjs");
  // The Setup tab's in-app installer (routes/setup allowlist) is a third
  // copy — it lagged on f825ffb until 2026-09 and silently disabled DFlash.
  const setupPath = path.join(REPO_ROOT, "backend_service", "routes", "setup", "__init__.py");
  const pyprojectMatch = readFileSync(pyprojectPath, "utf8").match(pinRe);
  const stageMatch = readFileSync(stageRuntimePath, "utf8").match(pinRe);
  const setupMatch = readFileSync(setupPath, "utf8").match(pinRe);
  if (!pyprojectMatch || !stageMatch || !setupMatch) {
    warn("dflash-mlx pin sync — could not extract commit hashes from all three files");
  } else if (pyprojectMatch[1] !== stageMatch[1] || pyprojectMatch[1] !== setupMatch[1]) {
    fail(
      `dflash-mlx pin drift — pyproject.toml=${pyprojectMatch[1].slice(0, 12)} ` +
        `stage-runtime.mjs=${stageMatch[1].slice(0, 12)} ` +
        `routes/setup=${setupMatch[1].slice(0, 12)}. ` +
        `Sync all three to the same commit to avoid release-build regressions.`,
    );
  } else {
    pass(`dflash-mlx pin sync (${pyprojectMatch[1].slice(0, 12)})`);
  }

  // TriAttention pin sync. The ``[triattention]``
  // extra and the Setup tab's in-app installer allowlist each carry the
  // upstream commit; a stale copy would install different code depending on
  // which path the user took.
  const triRe = /WeianMao\/triattention\.git@([a-f0-9]+)/g;
  const triPins = new Set();
  for (const file of [pyprojectPath, setupPath]) {
    for (const match of readFileSync(file, "utf8").matchAll(triRe)) triPins.add(match[1]);
  }
  if (triPins.size === 0) {
    warn("triattention pin sync — no pinned commit found in pyproject.toml / routes/setup");
  } else if (triPins.size > 1) {
    fail(
      `triattention pin drift — found ${[...triPins].map((pin) => pin.slice(0, 12)).join(", ")} ` +
        `across pyproject.toml and routes/setup. Sync them to one commit.`,
    );
  } else {
    pass(`triattention pin sync (${[...triPins][0].slice(0, 12)})`);
  }

  // App version sync across the 4 manifests. The v0.9.0 release shipped
  // with pyproject.toml at 0.8.0 because nothing enforced cross-file
  // sync — users saw "Latest release · v0.9.0" on the site but the
  // bundled backend reported appVersion 0.8.0. Pre-build gate now
  // pins all four sources to the same string.
  const versionSources = [
    {
      label: "package.json",
      path: path.join(REPO_ROOT, "package.json"),
      re: /"version"\s*:\s*"([^"]+)"/,
    },
    {
      label: "pyproject.toml",
      path: path.join(REPO_ROOT, "pyproject.toml"),
      re: /^\s*version\s*=\s*"([^"]+)"/m,
    },
    {
      label: "src-tauri/Cargo.toml",
      path: path.join(REPO_ROOT, "src-tauri", "Cargo.toml"),
      re: /^\s*version\s*=\s*"([^"]+)"/m,
    },
    {
      label: "src-tauri/tauri.conf.json",
      path: path.join(REPO_ROOT, "src-tauri", "tauri.conf.json"),
      re: /"version"\s*:\s*"([^"]+)"/,
    },
  ];
  const versions = versionSources.map((s) => {
    const text = readFileSync(s.path, "utf8");
    const m = text.match(s.re);
    return { label: s.label, version: m ? m[1] : null };
  });
  const distinct = [...new Set(versions.map((v) => v.version))];
  if (versions.some((v) => v.version === null)) {
    warn("app version sync — could not extract version from one or more manifests");
  } else if (distinct.length > 1) {
    const detail = versions.map((v) => `${v.label}=${v.version}`).join(" ");
    fail(`app version drift across manifests — ${detail}. Bump all four to the same string.`);
  } else {
    pass(`app version sync (${distinct[0]})`);
  }
  // Lock files too (package-lock.json, Cargo.lock).
  const lockCheck = spawnSync(process.execPath, [path.join(REPO_ROOT, "scripts", "check-version-sync.mjs")], { encoding: "utf8" });
  if (lockCheck.status === 0) {
    pass("app version sync incl. lock files");
  } else {
    fail((lockCheck.stderr || lockCheck.stdout || "version check failed").trim());
  }
}
console.log();

// ------------------------------------------------------------------
// 7. Dependency audit (known vulnerabilities + out-of-date packages)
// ------------------------------------------------------------------
// Checks every pinned Python package, Rust crate and npm package against
// osv.dev. A high or critical advisory blocks; accept one on purpose in
// scripts/dependency-audit-ignore.json (reason + expiry). Packages behind the
// newest release are listed but never block. Needs network access.
console.log("[7/9] Dependency audit (osv.dev)...");
{
  const result = run(venvPython(), ["scripts/audit-dependencies.py"]);
  if (result.ok) pass("dependency audit — no blocking advisories");
  else if (result.code === 2) warn("dependency audit could not run (no network?) — re-run when online; the release workflow runs it too");
  else fail("dependency audit — a shipped package has a high or critical advisory (see above); upgrade it or accept it in scripts/dependency-audit-ignore.json");
}
console.log();

// ------------------------------------------------------------------
// 7. Binary availability
// ------------------------------------------------------------------
console.log("[8/9] Binary availability...");
{
  const isWin = platform() === "win32";
  const exeSuffix = isWin ? ".exe" : "";
  const standardCandidates = isWin
    ? [path.join(homedir(), ".chaosengine", "bin", `llama-server${exeSuffix}`)]
    : [
        "/opt/homebrew/bin/llama-server",
        "/usr/local/bin/llama-server",
        path.join(homedir(), ".chaosengine", "bin", "llama-server"),
      ];

  // PATH lookup as the fallback so brew/apt installs are still picked up.
  const onPath = capture(isWin ? "where" : "which", ["llama-server"]);
  const standardFound =
    onPath.ok || standardCandidates.some((p) => existsSync(p));
  if (standardFound) pass("llama-server (standard) — found");
  else warn("llama-server (standard) — not found");

  const turboPath = path.join(homedir(), ".chaosengine", "bin", `llama-server-turbo${exeSuffix}`);
  if (existsSync(turboPath)) {
    pass("llama-server-turbo — found");
  } else {
    warn("llama-server-turbo — not found (RotorQuant/TurboQuant GGUF will fall back to f16)");
  }
}
console.log();

// ------------------------------------------------------------------
// 8. i18n locale validation (FU-042)
// ------------------------------------------------------------------
// Warn-only by default; --strict upgrades to fail-on-coverage <95 %.
console.log("[9/9] i18n locale validation...");
{
  const result = run("node", ["scripts/i18n-validate.mjs"]);
  if (result.ok) pass("i18n locale catalogs");
  else fail("i18n locale catalogs — see output above");
}
console.log();

// ------------------------------------------------------------------
// Summary
// ------------------------------------------------------------------
console.log("=== Summary ===");
for (const [tag, label] of results) {
  console.log(`  ${tag.padEnd(4)}  ${label}`);
}
console.log();
console.log(`  ${passCount} passed, ${failCount} failed, ${warnCount} warnings`);
console.log();

if (failCount > 0) {
  console.log("BUILD BLOCKED — fix failures above before shipping.");
  process.exit(1);
} else {
  console.log("All gates passed.");
  process.exit(0);
}
