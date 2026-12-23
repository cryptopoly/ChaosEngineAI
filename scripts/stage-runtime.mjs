#!/usr/bin/env node

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadEnvFiles } from "./load-env.mjs";

const modeArg = process.argv.find((value) => value.startsWith("--mode="));
const mode = modeArg ? modeArg.split("=", 2)[1] : "development";
const strict = mode === "release";

const scriptRoot = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(scriptRoot, "..");
const workspaceRoot = projectRoot;
const releaseConstraintsPath = path.join(workspaceRoot, "release-constraints.txt");
const tauriRoot = path.join(projectRoot, "src-tauri");
const resourcesRoot = path.join(tauriRoot, "resources");
const embeddedResourcesRoot = path.join(resourcesRoot, "embedded");
const stagingRoot = path.join(projectRoot, ".runtime-stage");

loadEnvFiles([
  path.join(projectRoot, ".env"),
  path.join(projectRoot, ".env.local"),
]);
const signingIdentity = process.env.CHAOSENGINE_APPLE_SIGNING_IDENTITY || process.env.APPLE_SIGNING_IDENTITY || "";

const platformTag = resolvePlatformTag();
const stageRoot = path.join(stagingRoot, platformTag);
const pythonStageRoot = path.join(stageRoot, "python");
const pythonHomeDest = path.join(pythonStageRoot, "home");
const sitePackagesDest = path.join(pythonStageRoot, "site-packages");
const backendDest = path.join(stageRoot, "backend");
const binDest = path.join(stageRoot, "bin");
const manifestDest = path.join(embeddedResourcesRoot, `runtime-${platformTag}.manifest.json`);
const archiveDest = path.join(embeddedResourcesRoot, `runtime-${platformTag}.tar.gz`);

// Installers the app's Install buttons run as ``bash <backend>/scripts/<name>``. Each route
// under backend_service/routes/setup resolves its script next to
// ``backend_service`` (``parents[3]``), so a packaged build must stage them
// there; without them every one of those Install buttons failed in a release
// build with "No such file". tests/test_stage_runtime_scripts.py keeps this
// list in step with the routes.
const BUNDLED_INSTALL_SCRIPTS = [
  "install-mflux.sh",
  "install-ltx2-mlx.sh",
  "install-mtplx.sh",
  "install-tensorfold.sh",
  "build-llama-turbo.sh",
  "build-llama-turbo.ps1",
  "lib/cuda-toolkit.sh",
  "lib/windows-msvc-cuda.ps1",
];

// The agent bridge's stdio relay (``chaosengine-cli mcp``), staged beside the installers so the
// Agent access card can show a command that works in a packaged app. Python standard library only.
const BUNDLED_CLI_SCRIPTS = ["chaosengine-cli"];

// The agent guide, staged at the backend root (next to ``backend_service``) where
// backend_service/mcp_bridge/guide.py finds it for GET /api/agent/guide and the chaosengine://guide resource.
const BUNDLED_ROOT_DOCS = ["AGENTS.md"];

// The sample film the Projects list offers on a new install (S12): project.json and its media, copied with
// ``backend_service``. Staging fails if any file the sample's project.json names did not make it into the
// bundle (tests/test_stage_runtime_scripts.py checks no ignore rule would drop one).
const BUNDLED_SAMPLE_FILM = "backend_service/storyboard/sample/film";

// The llama.cpp release whose prebuilt binaries are bundled. Pinned (not
// "latest") and kept equal to LLAMA_CPP_REF in scripts/update-llama-cpp.sh, which
// tests/test_stage_runtime_scripts.py checks. The v0.9.8 build asked GitHub for
// the repository's "latest" release, which had become a `v0.7.0` entry holding
// only nightly-tag.txt, so no platform's release bundle got a llama-server.
// Override with CHAOSENGINE_LLAMA_CPP_TAG.
const LLAMA_CPP_TAG = process.env.CHAOSENGINE_LLAMA_CPP_TAG || "b13549";

const NSIS_ARCHIVE_LIMIT_BYTES = 1.9 * 1024 ** 3;

// Licence texts staged into the runtime's licenses/ folder (MIT asks that the notice ships with the
// binary). Each bundled native binary maps to the texts kept in the repo's licenses/ folder: its own,
// then the libraries compiled into it (llama-server carries cpp-httplib and nlohmann/json); the
// llama.cpp prebuilt's own LICENSE-* files (e.g. LLVM OpenMP for libomp) are copied beside them, and
// THIRD_PARTY_NOTICES.md plus the app's LICENSE always go in.
const LICENSES_SOURCE_DIR = "licenses";
const BUNDLED_BINARY_LICENSES = {
  "llama-server": ["llama.cpp.txt", "cpp-httplib.txt", "nlohmann-json.txt"],
  "llama-server-turbo": ["llama-cpp-turboquant.txt", "cpp-httplib.txt", "nlohmann-json.txt"],
  sd: ["stable-diffusion.cpp.txt"],
};
const BUNDLED_NOTICE_FILES = ["THIRD_PARTY_NOTICES.md", "LICENSE"];
const CUDA_EULA_FILE = "NVIDIA-CUDA-EULA.txt";

main();

// NSIS cannot map an archive larger than 2 GB ("failed creating mmap"), so a
// Windows runtime archive past 1.9 GB means the installer cannot be built.
// Fail here, before the long Tauri bundle step, and say why.

function assertArchiveFitsInstaller(archivePath) {
  if (process.platform !== "win32" || process.env.CHAOSENGINE_SKIP_ARCHIVE_SIZE_CHECK === "1") {
    return;
  }
  const size = fs.statSync(archivePath).size;
  if (size <= NSIS_ARCHIVE_LIMIT_BYTES) {
    return;
  }
  throw new Error(
    `runtime archive is ${(size / 1024 ** 3).toFixed(2)} GB, over the 1.9 GB limit of the NSIS installer. ` +
      `A dev venv (torch, diffusers, bitsandbytes) or the GPU bundle (CHAOSENGINE_BUNDLE_GPU=1) was staged. ` +
      `Build with ./build.sh, which uses the clean .venv-release, and leave CHAOSENGINE_BUNDLE_GPU unset.`,
  );
}

function main() {
  ensureDir(embeddedResourcesRoot);
  cleanupStaleTauriResources();
  safeRmSync(path.join(resourcesRoot, "runtime"));
  safeRmSync(stageRoot);
  cleanupStagedRuntimeArtifacts();
  ensureDir(stageRoot);

  const pythonInfo = inspectPython();
  validateBundledPythonPackages(pythonInfo.executable);
  const pythonHomeSource = resolveExistingPath(
    process.env.CHAOSENGINE_EMBED_PYTHON_HOME || pythonInfo.basePrefix,
    "embedded Python home",
  );
  const sitePackagesSource = resolveExistingPath(
    process.env.CHAOSENGINE_EMBED_SITE_PACKAGES || pythonInfo.sitePackages,
    "embedded site-packages",
  );

  copyTree(pythonHomeSource, pythonHomeDest);
  // CPython's own test suite (about 30 MB): nothing in the app imports it.
  prunePythonTestSuite(pythonHomeDest, pythonInfo.versionTag);
  copyTree(sitePackagesSource, sitePackagesDest);
  pruneBundledProjectArtifacts();

  ensureDir(backendDest);
  // ``dflash`` is the in-repo DFlash integration package (drafter map +
  // availability probes). It was missing from this list since the initial
  // release, so packaged builds hit an ImportError on every
  // ``from dflash import ...`` and silently never engaged DFlash / DDTree.
  for (const relativePath of ["backend_service", "cache_compression", "dflash", "turboquant_mlx"]) {
    copyTree(path.join(workspaceRoot, relativePath), path.join(backendDest, relativePath));
  }
  verifyBundledSampleFilm();
  for (const relativeFile of ["README.md", "pyproject.toml", ...BUNDLED_ROOT_DOCS]) {
    copyFile(path.join(workspaceRoot, relativeFile), path.join(backendDest, relativeFile));
  }
  for (const script of [...BUNDLED_INSTALL_SCRIPTS, ...BUNDLED_CLI_SCRIPTS]) {
    copyFile(path.join(workspaceRoot, "scripts", script), path.join(backendDest, "scripts", script));
  }

  const bundledOptionalPackages = stageOptionalRuntimePackages(pythonInfo.executable);
  validateBundledProjectImports(pythonInfo.executable);
  const llamaWarnings = stageLlamaBinaries();
  stageLicenseNotices();
  relocateDarwinPythonReferences(stageRoot);
  maybeSignEmbeddedRuntime();
  const pythonBinaryRelative = resolveEmbeddedPythonBinary(pythonInfo.versionTag);
  const embeddedRuntime = {
    platformTag,
    mode,
    buildStamp: new Date().toISOString(),
    backendRoot: "backend",
    pythonBinary: path.join("python", "home", pythonBinaryRelative).split(path.sep).join("/"),
    pythonHome: path.join("python", "home").split(path.sep).join("/"),
    pythonPath: ["backend", "python/site-packages"],
    libraryPathEntries: ["bin", "python/home/lib"],
    pathEntries: ["python/home/bin", "bin"],
    llamaServer: fs.existsSync(path.join(binDest, binaryName("llama-server"))) ? `bin/${binaryName("llama-server")}` : null,
    llamaServerTurbo: fs.existsSync(path.join(binDest, binaryName("llama-server-turbo"))) ? `bin/${binaryName("llama-server-turbo")}` : null,
    llamaCli: fs.existsSync(path.join(binDest, binaryName("llama-cli"))) ? `bin/${binaryName("llama-cli")}` : null,
    // sd.cpp produces a CLI binary called `sd` (or `sd.exe` on Windows). The
    // staging hook below copies it from CHAOSENGINE_SDCPP_BIN_DIR or
    // ~/.chaosengine/bin if available; if absent we leave the field null so
    // the backend probe reports the engine as unavailable. See FU-008.
    sdCpp: fs.existsSync(path.join(binDest, binaryName("sd"))) ? `bin/${binaryName("sd")}` : null,
    pythonVersion: pythonInfo.versionTag,
    bundledCacheStrategies: [],
    bundledOptionalPackages: bundledOptionalPackages,
    warnings: llamaWarnings,
  };

  fs.writeFileSync(path.join(stageRoot, "manifest.json"), JSON.stringify(embeddedRuntime, null, 2));
  fs.copyFileSync(path.join(stageRoot, "manifest.json"), manifestDest);

  // In development mode the Tauri shell prefers the live source workspace
  // (see src-tauri/src/lib.rs::resolve_embedded_runtime → "development embedded
  // runtime detected; preferring source workspace"). Archiving the staging
  // tree would add several minutes per dev iteration on Windows for output
  // that is immediately discarded. Release builds still need the archive.
  if (strict) {
    console.log(`[stage-runtime] archiving runtime — this can take a few minutes on Windows...`);
    // The archive name is given relative to cwd: GNU tar (first on PATH in Git Bash on Windows) reads
    // "C:\..." in -f as a remote "host:path" and fails with "Cannot connect to C: resolve failed".
    execFileSync("tar", ["-czf", path.relative(workspaceRoot, archiveDest), "-C", stageRoot, "."], {
      cwd: workspaceRoot,
      env: { ...process.env, COPYFILE_DISABLE: "1" },
      stdio: "inherit",
    });
    console.log(`[stage-runtime] archive -> ${archiveDest}`);
    assertArchiveFitsInstaller(archiveDest);
  } else {
    // Clear any stale archive so the Rust shell doesn't surface an old one.
    if (fs.existsSync(archiveDest)) {
      safeRmSync(archiveDest);
    }
    console.log(`[stage-runtime] dev mode: skipping tar.gz archive (live workspace is used instead)`);
  }

  safeRmSync(stageRoot);

  console.log(`[stage-runtime] mode=${mode}`);
  console.log(`[stage-runtime] platform=${platformTag}`);
  console.log(`[stage-runtime] manifest -> ${manifestDest}`);
  if (llamaWarnings.length) {
    for (const warning of llamaWarnings) {
      console.warn(`[stage-runtime] warning: ${warning}`);
    }
  }
}

function resolvePlatformTag() {
  const platform = process.env.TAURI_ENV_PLATFORM || process.platform;
  const arch = normalizeArch(process.env.TAURI_ENV_ARCH || process.arch);
  const normalizedPlatform =
    platform === "macos" || platform === "darwin"
      ? "darwin"
      : platform === "win32"
        ? "windows"
        : platform;
  return `${normalizedPlatform}-${arch}`;
}

function normalizeArch(arch) {
  if (arch === "arm64") {
    return "aarch64";
  }
  if (arch === "x64") {
    return "x86_64";
  }
  return arch;
}

function inspectPython() {
  const pythonBinary =
    process.env.CHAOSENGINE_EMBED_PYTHON_BIN ||
    (process.platform === "win32"
      ? path.join(workspaceRoot, ".venv", "Scripts", "python.exe")
      : path.join(workspaceRoot, ".venv", "bin", "python3"));
  assertPathExists(pythonBinary, "Python executable");
  const script = [
    "import json, sys, sysconfig",
    "payload = {",
    "  'executable': sys.executable,",
    "  'prefix': sys.prefix,",
    "  'basePrefix': sys.base_prefix,",
    "  'sitePackages': sysconfig.get_paths().get('purelib') or sysconfig.get_paths().get('platlib'),",
    "  'versionTag': f\"{sys.version_info.major}.{sys.version_info.minor}\",",
    "}",
    "print(json.dumps(payload))",
  ].join("\n");

  const payload = execFileSync(pythonBinary, ["-c", script], {
    cwd: workspaceRoot,
    encoding: "utf8",
  }).trim();
  const parsed = JSON.parse(payload);
  if (!parsed.basePrefix || !parsed.sitePackages || !parsed.versionTag) {
    throw new Error("Could not inspect the embedded Python layout.");
  }
  return parsed;
}

function validateBundledPythonPackages(pythonBinary) {
  const script = [
    "import importlib.util, json",
    "requirements = {",
    "  'desktop': [('fastapi', 'fastapi'), ('huggingface_hub', 'huggingface_hub'), ('psutil', 'psutil'), ('pypdf', 'pypdf'), ('uvicorn', 'uvicorn'), ('babel', 'babel'), ('PIL', 'pillow'), ('numpy', 'numpy')],",
    "  'images': [('accelerate', 'accelerate'), ('diffusers', 'diffusers'), ('huggingface_hub', 'huggingface_hub'), ('PIL', 'pillow'), ('safetensors', 'safetensors'), ('torch', 'torch')],",
    "  'inference': [('dflash_mlx', 'dflash-mlx'), ('turboquant', 'turboquant'), ('turboquant_mlx', 'turboquant-mlx-full')],",
    "}",
    "missing = {",
    "  group: [label for module, label in modules if importlib.util.find_spec(module) is None]",
    "  for group, modules in requirements.items()",
    "}",
    "print(json.dumps(missing))",
  ].join("\n");

  const payload = execFileSync(pythonBinary, ["-c", script], {
    cwd: workspaceRoot,
    encoding: "utf8",
  }).trim();
  const missing = JSON.parse(payload);

  // ``images`` is now optional at build time — users install CUDA torch +
  // diffusers on first Image/Video Studio visit via /api/setup/install-gpu-bundle,
  // which writes to a persistent ~/.chaosengine/extras/ dir outside the
  // ephemeral embedded runtime. Keeping [images] here would re-bloat the
  // installer by ~1.3 GB (CUDA DLLs). ``inference`` (dflash, turboquant)
  // stays optional for the same reason. Only ``desktop`` (chat + core
  // API deps) is strictly required.
  const optionalGroups = new Set(["inference", "images"]);
  const requiredMissing = Object.entries(missing)
    .filter(([group]) => !optionalGroups.has(group))
    .flatMap(([group, values]) => values.length ? values.map((value) => `${group}:${value}`) : []);
  const optionalMissing = Object.entries(missing)
    .filter(([group]) => optionalGroups.has(group))
    .flatMap(([group, values]) => values.length ? values.map((value) => `${group}:${value}`) : []);

  if (optionalMissing.length) {
    console.log(
      `[stage-runtime] info: optional packages not bundled (${optionalMissing.join(", ")}). ` +
      `These install on demand in the app (Image Studio, Video Studio, Settings > Accelerators).`,
    );
  }
  if (requiredMissing.length === 0) {
    return;
  }

  const message =
    `Embedded Python is missing required runtime packages (${requiredMissing.join(", ")}). ` +
    `Install them into the build venv with: ${pythonBinary} -m pip install -e ".[desktop]"`;
  if (strict) {
    throw new Error(message);
  }
  console.warn(`[stage-runtime] warning: ${message}`);
}

function validateBundledProjectImports(pythonBinary) {
  const script = [
    "import json",
    "from cache_compression import registry",
    // Fails loudly if the ``dflash`` package wasn't staged (see above).
    "from dflash import DRAFT_MODEL_MAP, get_draft_model",
    "print(json.dumps([entry['id'] for entry in registry.available()]))",
  ].join("\n");

  const env = {
    ...process.env,
    PYTHONPATH: [backendDest, sitePackagesDest].join(path.delimiter),
  };

  // cwd = backendDest, not workspaceRoot: ``python -c`` puts the cwd first
  // on sys.path, so running from the repo let the source tree mask any
  // package missing from the staged backend.
  const payload = execFileSync(pythonBinary, ["-c", script], {
    cwd: backendDest,
    encoding: "utf8",
    env,
  }).trim();
  const ids = JSON.parse(payload);
  const expected = ["native", "triattention", "turboquant"];
  const missing = expected.filter((id) => !ids.includes(id));
  if (missing.length === 0) {
    return;
  }

  const message =
    `Bundled runtime is missing expected cache strategies (${missing.join(", ")}). ` +
    `This usually means an import failure or path-shadowing issue in the staged backend.`;
  if (strict) {
    throw new Error(message);
  }
  console.warn(`[stage-runtime] warning: ${message}`);
}

function stageOptionalRuntimePackages(pythonBinary) {
  // Pre-install optional runtime packages into the staged site-packages
  // so that DFlash and TurboQuant work out of the box for new users
  // without a manual pip install.
  //
  // Each entry: { pipName, importName, platforms? }
  // - pipName: passed verbatim to ``pip install`` (may be a PyPI name or
  //   a PEP 508 URL like ``pkg @ git+https://…@tag``)
  // - importName: module name used to verify availability in the build venv
  // - platforms: restricts bundling to the listed ``process.platform`` values
  //   (e.g. ``["darwin"]`` for MLX packages which have no Linux/Windows
  //   wheels). Omit to bundle everywhere. Without this gate the Windows
  //   build fails at ``turboquant-mlx-full`` → ``mlx>=0.20.0`` → no
  //   matching distribution.
  const optionalPackages = [
    {
      pipName: "dflash-mlx @ git+https://github.com/bstnxbt/dflash-mlx.git@9ca002898b48e14c9727dec17299f497e8467870",
      importName: "dflash_mlx",
      platforms: ["darwin"],
    },
    // Mac only, like the release venvs: the Windows and Linux venvs never install it, and nothing in the app
    // imports it there (TurboQuant on GGUF is the llama-server-turbo binary); it would bring torch along.
    { pipName: "turboquant", importName: "turboquant", platforms: ["darwin"] },
    { pipName: "turboquant-mlx-full", importName: "turboquant_mlx", platforms: ["darwin"] },
  ];

  const installed = [];
  const skipped = [];

  for (const entry of optionalPackages) {
    const { pipName, importName, platforms } = entry;

    if (platforms && !platforms.includes(process.platform)) {
      console.log(
        `[stage-runtime] info: skipping ${pipName} (platform-gated to ${platforms.join("/")}, currently ${process.platform})`,
      );
      skipped.push(pipName);
      continue;
    }

    // Check if already available in the build venv
    const checkScript = `import importlib.util; exit(0 if importlib.util.find_spec("${importName}") else 1)`;
    let available = false;
    try {
      execFileSync(pythonBinary, ["-c", checkScript], {
        cwd: workspaceRoot,
        stdio: "ignore",
      });
      available = true;
    } catch {
      available = false;
    }

    if (!available) {
      const message = `Optional package "${pipName}" not found in build venv — skipping bundle`;
      if (strict) {
        console.warn(`[stage-runtime] warning: ${message}. Install with: ${pythonBinary} -m pip install ${pipName}`);
      }
      skipped.push(pipName);
      continue;
    }

    try {
      console.log(`[stage-runtime] bundling optional package: ${pipName}`);
      execFileSync(
        pythonBinary,
        [
          "-m", "pip", "install",
          "--disable-pip-version-check",
          "--no-deps",
          "--no-compile",
          "--upgrade",
          "--target", sitePackagesDest,
          // Same versions the app is tested with (scripts/freeze-release-constraints.py).
          ...(fs.existsSync(releaseConstraintsPath) ? ["-c", releaseConstraintsPath] : []),
          pipName,
        ],
        {
          cwd: workspaceRoot,
          stdio: "inherit",
        },
      );
      installed.push(pipName);
    } catch (err) {
      const message = `Failed to bundle optional package "${pipName}": ${err.message}`;
      if (strict) {
        throw new Error(message);
      }
      console.warn(`[stage-runtime] warning: ${message}`);
      skipped.push(pipName);
    }
  }

  if (installed.length) {
    console.log(`[stage-runtime] bundled optional packages: ${installed.join(", ")}`);
  }
  if (skipped.length) {
    console.log(`[stage-runtime] skipped optional packages (not in build venv): ${skipped.join(", ")}`);
  }
  return installed;
}

function stageLlamaBinaries() {
  const warnings = [];
  const userSuppliedBinDir = process.env.CHAOSENGINE_LLAMA_BIN_DIR;
  const sourceDir = userSuppliedBinDir || defaultLlamaBinDir();
  // Allow a release build to ship without llama.cpp when the operator has
  // explicitly opted in (e.g. building a Windows installer for diffusers-only
  // testing on a machine that hasn't compiled llama.cpp from source). The
  // installer still bundles the Python runtime and frontend; users can
  // install the CUDA build under Settings > Accelerators, or llama.cpp themselves.
  const allowMissingLlama = process.env.CHAOSENGINE_RELEASE_ALLOW_NO_LLAMA === "1";
  // Opt out of network download (air-gapped builds, CI without internet).
  const disableAutoDownload = process.env.CHAOSENGINE_LLAMA_NO_AUTO_DOWNLOAD === "1";

  let effectiveSourceDir = sourceDir;
  if (!fs.existsSync(effectiveSourceDir)) {
    // Auto-download a pre-built release from ggml-org/llama.cpp. This is
    // how we keep "works out of the box" true: the user doesn't need to
    // clone + cmake + VS Build Tools before running build.ps1. A
    // user-supplied CHAOSENGINE_LLAMA_BIN_DIR takes precedence — we only
    // auto-download when no local build exists AND no override is set.
    if (!userSuppliedBinDir && !disableAutoDownload) {
      const download = attemptPrebuiltLlamaDownload();
      if (download.ok) {
        console.log(`[stage-runtime] using prebuilt llama.cpp (${download.source})`);
        effectiveSourceDir = download.binDir;
      } else {
        warnings.push(
          `Could not auto-download llama.cpp prebuilt binaries (${download.reason}). ` +
          `Falling back to the build-without-inference path.`,
        );
      }
    }
  }

  if (!fs.existsSync(effectiveSourceDir)) {
    const message = `llama.cpp binary directory not found at ${sourceDir}.`;
    if (strict && !allowMissingLlama) {
      throw new Error(
        `${message} Build llama.cpp at ../llama.cpp/build/bin/, set CHAOSENGINE_LLAMA_BIN_DIR ` +
        `to your build directory, or set CHAOSENGINE_RELEASE_ALLOW_NO_LLAMA=1 to ship without it.`,
      );
    }
    warnings.push(
      `${message} Installer will ship without llama-server; GGUF models need the user's own (on a Mac: brew install llama.cpp) or the CUDA build under Settings > Accelerators.`,
    );
    return warnings;
  }

  ensureDir(binDest);
  const entries = fs.readdirSync(effectiveSourceDir);
  const selected = entries.filter((entry) => shouldCopyLlamaEntry(entry));

  if (!selected.includes(binaryName("llama-server"))) {
    const message = `Missing ${binaryName("llama-server")} in the configured llama.cpp binary directory`;
    if (strict && !allowMissingLlama) {
      throw new Error(message);
    }
    warnings.push(message);
  }

  for (const entry of selected) {
    const sourcePath = path.join(effectiveSourceDir, entry);
    const destinationPath = path.join(binDest, entry);
    copyPath(sourcePath, destinationPath);
  }
  // Licences of libraries the llama.cpp build ships beside its binaries (the Windows prebuilt
  // carries LICENSE-LLVM-OpenMP for libomp). shouldCopyLlamaEntry drops them, so stage them here.
  for (const entry of entries.filter((name) => /^LICENSE/i.test(name))) {
    copyFile(path.join(effectiveSourceDir, entry), path.join(stageRoot, "licenses", `llama.cpp-${entry}`));
  }

  // Also pick up llama-server-turbo from ~/.chaosengine/bin/ if it was
  // not already included from the primary llama.cpp build directory.
  const turboName = binaryName("llama-server-turbo");
  if (!fs.existsSync(path.join(binDest, turboName))) {
    const chaosEngineBinDir = path.join(os.homedir(), ".chaosengine", "bin");
    const turboCandidatePath = path.join(chaosEngineBinDir, turboName);
    if (fs.existsSync(turboCandidatePath)) {
      copyPath(turboCandidatePath, path.join(binDest, turboName));
    }
  }

  // sd.cpp's `sd` binary — optional cross-platform diffusion engine. We
  // mirror the llama-server-turbo pattern: prefer an explicit env-var dir
  // (CHAOSENGINE_SDCPP_BIN_DIR), then ~/.chaosengine/bin/, then a sibling
  // `../stable-diffusion.cpp/build/bin` checkout. Missing is non-fatal —
  // the staging just records `sdCpp: null` in the manifest and the
  // backend probe reports the engine as unavailable.
  const sdName = binaryName("sd");
  if (!fs.existsSync(path.join(binDest, sdName))) {
    const sdcppCandidates = [];
    if (process.env.CHAOSENGINE_SDCPP_BIN_DIR) {
      sdcppCandidates.push(path.join(process.env.CHAOSENGINE_SDCPP_BIN_DIR, sdName));
    }
    sdcppCandidates.push(path.join(os.homedir(), ".chaosengine", "bin", sdName));
    sdcppCandidates.push(path.resolve(workspaceRoot, "..", "stable-diffusion.cpp", "build", "bin", sdName));
    for (const candidate of sdcppCandidates) {
      if (fs.existsSync(candidate)) {
        copyPath(candidate, path.join(binDest, sdName));
        // A Windows CUDA build (scripts/build-sdcpp.ps1) loads the CUDA runtime DLLs from its own
        // folder: cudart64_*, cublas64_*, cublasLt64_* (about 790 MB for CUDA 12.8, redistributable
        // under NVIDIA's CUDA EULA). Copy whichever sit beside the binary; a CPU build has none.
        if (process.platform === "win32") {
          const sdCudaDll = /^(cudart64|cublas64|cublasLt64)_\d+\.dll$/i;
          const staged = [];
          for (const entry of fs.readdirSync(path.dirname(candidate))) {
            if (sdCudaDll.test(entry) && !fs.existsSync(path.join(binDest, entry))) {
              copyPath(path.join(path.dirname(candidate), entry), path.join(binDest, entry));
              staged.push(entry);
            }
          }
          console.log(
            `[stage-runtime] sd.exe staged from ${candidate}` +
              (staged.length ? ` with CUDA runtime ${staged.join(", ")}` : " (no CUDA runtime DLLs beside it: CPU build)"),
          );
          // NVIDIA's EULA lets the DLLs ship only with its text kept beside them (FU-513): build-sdcpp.ps1
          // copies it from the CUDA toolkit as NVIDIA-CUDA-EULA.txt next to sd.exe.
          if (staged.length) {
            const eula = path.join(path.dirname(candidate), CUDA_EULA_FILE);
            if (fs.existsSync(eula)) {
              copyFile(eula, path.join(stageRoot, "licenses", CUDA_EULA_FILE));
            } else {
              warnings.push(`CUDA runtime DLLs staged beside sd.exe without ${CUDA_EULA_FILE}; rebuild with scripts/build-sdcpp.ps1`);
            }
          }
        }
        break;
      }
    }
    if (!fs.existsSync(path.join(binDest, sdName))) {
      // Release CI does not build sd, so CI bundles carry sdCpp: null. A local build is picked up from
      // CHAOSENGINE_SDCPP_BIN_DIR, ~/.chaosengine/bin or ../stable-diffusion.cpp/build/bin.
      console.log(`[stage-runtime] no ${sdName} found; sdCpp stays null (build it with scripts/build-sdcpp.${process.platform === "win32" ? "ps1" : "sh"})`);
    }
  }

  return warnings;
}

// Put the licence notices into <runtime>/licenses: the app's own LICENSE, THIRD_PARTY_NOTICES.md, and the
// licence text of each native binary that was staged into bin/.
function stageLicenseNotices() {
  const licensesDest = path.join(stageRoot, "licenses");
  ensureDir(licensesDest);
  for (const file of BUNDLED_NOTICE_FILES) {
    copyFile(path.join(workspaceRoot, file), path.join(licensesDest, file));
  }
  for (const [binary, texts] of Object.entries(BUNDLED_BINARY_LICENSES)) {
    if (fs.existsSync(path.join(binDest, binaryName(binary)))) {
      for (const text of texts) {
        copyFile(path.join(workspaceRoot, LICENSES_SOURCE_DIR, text), path.join(licensesDest, text));
      }
    }
  }
  console.log(`[stage-runtime] licences -> ${fs.readdirSync(licensesDest).join(", ")}`);
}

// Download pre-built llama.cpp binaries from ggml-org/llama.cpp GitHub
// releases when the caller has no local build. Cached under
// ~/.chaosengine/prebuilt-llama/<platform>/<release-tag>/bin so repeated
// builds don't re-download.
//
// Preference order is Vulkan > CPU/AVX2 rather than CUDA/cuBLAS because:
//  1. Vulkan works on every modern GPU (NVIDIA, AMD, Intel) without a
//     bundled cuDNN runtime, so ChaosEngineAI doesn't have to ship
//     cudart DLLs it can't legally redistribute.
//  2. On an RTX 4090 the Vulkan backend is within ~10% of cuBLAS for
//     llama.cpp token-gen workloads — good enough that "works out of the
//     box" beats "fastest possible after a manual driver install".
function attemptPrebuiltLlamaDownload() {
  const platformKey = llamaPlatformKey();
  if (!platformKey) {
    return { ok: false, reason: `no prebuilt wheel pattern defined for ${process.platform}/${process.arch}` };
  }
  if (!commandAvailable("curl")) {
    return { ok: false, reason: "curl not available on PATH — install curl or build llama.cpp from source" };
  }

  let release;
  try {
    release = fetchLlamaRelease(LLAMA_CPP_TAG);
  } catch (err) {
    return { ok: false, reason: `github api fetch failed: ${shortError(err)}` };
  }

  const tag = release?.tag_name;
  const assets = Array.isArray(release?.assets) ? release.assets : [];
  if (!tag || assets.length === 0) {
    return { ok: false, reason: "release payload missing tag or assets" };
  }

  const cacheRoot = path.join(os.homedir(), ".chaosengine", "prebuilt-llama", platformKey, tag);
  const cacheBinDir = path.join(cacheRoot, "bin");
  const serverName = binaryName("llama-server");
  if (fs.existsSync(path.join(cacheBinDir, serverName))) {
    return { ok: true, binDir: cacheBinDir, source: `cached ${tag}` };
  }

  const asset = pickLlamaAsset(assets, platformKey);
  if (!asset) {
    const names = assets.map((a) => a.name).slice(0, 8).join(", ");
    return { ok: false, reason: `no asset matched platform=${platformKey} in ${tag}. first assets: ${names}` };
  }

  // Preserve the real extension so the extractor dispatches correctly
  // (.zip on Windows/Linux, .tar.gz on macOS prebuilts).
  const assetExt = /\.tar\.gz$/i.test(asset.name) ? ".tar.gz" : ".zip";
  const tmpArchive = path.join(os.tmpdir(), `llama-${tag}-${platformKey}${assetExt}`);
  const tmpExtract = path.join(os.tmpdir(), `llama-${tag}-${platformKey}-extract`);
  safeRmSync(tmpArchive);
  safeRmSync(tmpExtract);

  console.log(`[stage-runtime] downloading prebuilt llama.cpp ${tag} (${asset.name})...`);
  try {
    execFileSync(
      "curl",
      ["-fsSL", "-o", tmpArchive, "-H", "User-Agent: ChaosEngineAI-build", asset.browser_download_url],
      { stdio: "inherit" },
    );
  } catch (err) {
    safeRmSync(tmpArchive);
    return { ok: false, reason: `download failed: ${shortError(err)}` };
  }

  ensureDir(tmpExtract);
  try {
    extractArchive(tmpArchive, tmpExtract);
  } catch (err) {
    safeRmSync(tmpArchive);
    safeRmSync(tmpExtract);
    return { ok: false, reason: `extract failed: ${shortError(err)}` };
  }

  const sourceBin = findLlamaBinWithin(tmpExtract);
  if (!sourceBin) {
    safeRmSync(tmpArchive);
    safeRmSync(tmpExtract);
    return { ok: false, reason: `no ${serverName} inside ${asset.name}` };
  }

  ensureDir(cacheBinDir);
  for (const entry of fs.readdirSync(sourceBin)) {
    copyPath(path.join(sourceBin, entry), path.join(cacheBinDir, entry));
  }

  safeRmSync(tmpArchive);
  safeRmSync(tmpExtract);

  if (!fs.existsSync(path.join(cacheBinDir, serverName))) {
    return { ok: false, reason: `copy completed but ${serverName} not present in cache` };
  }
  return { ok: true, binDir: cacheBinDir, source: `downloaded ${tag}` };
}

function fetchLlamaRelease(tag) {
  // GitHub allows few anonymous API calls per address, and CI machines share addresses: the first
  // v0.10.0 Mac bundle got a 403 here and came out without llama-server. CI passes its token. It goes
  // to curl on stdin, never as an argument, because a failed command's text ends up in the manifest.
  const token = (process.env.GITHUB_TOKEN || "").trim();
  const payload = execFileSync(
    "curl",
    [
      "-fsSL",
      "--retry",
      "3",
      "--config",
      "-",
      "-H",
      "User-Agent: ChaosEngineAI-build",
      "-H",
      "Accept: application/vnd.github+json",
      `https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/${encodeURIComponent(tag)}`,
    ],
    { encoding: "utf8", input: token ? `header = "Authorization: Bearer ${token}"\n` : "" },
  );
  // Some curl versions exit 0 on an HTTP error when --retry is set, and then print nothing.
  if (!payload.trim()) throw new Error("GitHub sent no release data (see the curl error above)");
  return JSON.parse(payload);
}

function llamaPlatformKey() {
  const plat = process.platform;
  const arch = process.arch;
  if (plat === "win32" && arch === "x64") return "win-x64";
  if (plat === "darwin" && arch === "arm64") return "macos-arm64";
  // No darwin/x64: llama.cpp stopped publishing a macos-x64 prebuilt (gone by b13413), so an Intel Mac
  // builds llama.cpp from source (scripts/update-llama-cpp.sh).
  if (plat === "linux" && arch === "x64") return "linux-x64";
  if (plat === "linux" && arch === "arm64") return "linux-arm64";
  return null;
}

// Asset-name regex patterns in preference order. llama.cpp release naming
// is of the form ``llama-b<build>-bin-<os>-<backend>-<arch>.zip`` with the
// backend segment optional on macOS. We prefer Vulkan for portability; see
// the comment on ``attemptPrebuiltLlamaDownload``.
function pickLlamaAsset(assets, platformKey) {
  const preferencePatterns = {
    "win-x64": [
      /^llama-.*-bin-win-vulkan-x64\.zip$/i,
      /^llama-.*-bin-win-avx2-x64\.zip$/i,
      /^llama-.*-bin-win-cpu-x64\.zip$/i,
      /^llama-.*-bin-win-noavx-x64\.zip$/i,
    ],
    // macOS assets ship as ``.tar.gz`` and carry a backend suffix
    // (e.g. ``-kleidiai`` for the ARM CPU-optimised build, ``-metal``
    // historically). Upstream has never shipped a bare
    // ``bin-macos-arm64.zip``, so the earlier regex never matched and
    // macOS fell through to "no asset" on every build. Accept both
    // extensions and any optional trailing backend tag.
    "macos-arm64": [
      /^llama-.*-bin-macos-arm64(?:-[\w]+)?\.(?:zip|tar\.gz)$/i,
    ],
    // Linux assets moved from .zip to .tar.gz upstream; accept both.
    "linux-x64": [
      /^llama-.*-bin-ubuntu-vulkan-x64\.(?:zip|tar\.gz)$/i,
      /^llama-.*-bin-ubuntu-x64\.(?:zip|tar\.gz)$/i,
      /^llama-.*-bin-linux-x64\.(?:zip|tar\.gz)$/i,
    ],
    // Upstream also ships ``ubuntu-cuda-13.5-arm64`` (plus a separate cudart
    // archive) for DGX Spark class machines. The bundle stages the CPU build
    // because the CUDA one fails to start on an ARM host without a CUDA 13
    // driver; GPU use on ARM needs ``update-llama-cpp.sh`` (builds with CUDA
    // when nvcc exists) and CHAOSENGINE_LLAMA_SERVER.
    "linux-arm64": [
      /^llama-.*-bin-ubuntu-arm64\.(?:zip|tar\.gz)$/i,
    ],
  };
  for (const pattern of preferencePatterns[platformKey] || []) {
    const match = assets.find((asset) => pattern.test(asset.name || ""));
    if (match) return match;
  }
  return null;
}

function extractArchive(archivePath, destDir) {
  // macOS llama.cpp prebuilts ship as tar.gz (never .zip). Delegate to
  // the platform's tar; BSD tar on macOS and GNU tar on Linux both
  // auto-detect gzip via ``-xf``.
  if (/\.tar\.gz$/i.test(archivePath)) {
    if (!commandAvailable("tar")) {
      throw new Error("no extractor available — 'tar' is required for .tar.gz prebuilts");
    }
    execFileSync("tar", ["-xzf", archivePath, "-C", destDir], { stdio: "inherit" });
    return;
  }
  extractZip(archivePath, destDir);
}

function extractZip(zipPath, destDir) {
  if (process.platform === "win32") {
    // PowerShell ships with Windows 10+; -NoProfile avoids slow profile
    // loading that otherwise adds 1-2s per invocation.
    execFileSync(
      "powershell",
      [
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `Expand-Archive -LiteralPath '${zipPath}' -DestinationPath '${destDir}' -Force`,
      ],
      { stdio: "inherit" },
    );
    return;
  }
  if (commandAvailable("unzip")) {
    execFileSync("unzip", ["-q", "-o", zipPath, "-d", destDir], { stdio: "inherit" });
    return;
  }
  throw new Error("no extractor available — install 'unzip' (apt/brew) or use a different prebuilt source");
}

function findLlamaBinWithin(rootDir) {
  const serverName = binaryName("llama-server");
  // GitHub release zips sometimes extract flat into the dest dir, sometimes
  // as a single top-level folder (e.g. ``build/bin/``), and occasionally
  // nest a ``bin/`` under a platform-tagged directory. Probe each layer.
  const candidates = [rootDir];
  const stack = [rootDir];
  const maxDepth = 4;
  let depth = 0;
  while (stack.length && depth < maxDepth) {
    const next = stack.shift();
    let entries;
    try {
      entries = fs.readdirSync(next, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      const subdir = path.join(next, entry.name);
      candidates.push(subdir);
      stack.push(subdir);
    }
    depth++;
  }
  for (const candidate of candidates) {
    if (fs.existsSync(path.join(candidate, serverName))) {
      return candidate;
    }
  }
  return null;
}

function commandAvailable(name) {
  const probe = process.platform === "win32" ? "where" : "which";
  try {
    execFileSync(probe, [name], { stdio: "ignore" });
    return true;
  } catch {
    return false;
  }
}

function shortError(err) {
  const raw = typeof err === "string" ? err : err?.message || String(err);
  return raw.split("\n")[0].slice(0, 200);
}

function defaultLlamaBinDir() {
  return path.resolve(workspaceRoot, "..", "llama.cpp", "build", "bin");
}

function shouldCopyLlamaEntry(entry) {
  if (entry.startsWith("llama-server") || entry.startsWith("llama-cli")) {
    return true;
  }
  if (process.platform === "darwin" && entry.endsWith(".dylib")) {
    return true;
  }
  if (process.platform === "linux" && entry.includes(".so")) {
    return true;
  }
  if (process.platform === "win32" && entry.endsWith(".dll")) {
    return true;
  }
  return false;
}

function binaryName(base) {
  return process.platform === "win32" ? `${base}.exe` : base;
}

function resolveEmbeddedPythonBinary(versionTag) {
  if (process.platform === "win32") {
    return "python.exe";
  }
  const candidates = [
    path.join("bin", "python3"),
    path.join("bin", `python${versionTag}`),
    path.join("bin", "python"),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(path.join(pythonHomeDest, candidate))) {
      return candidate;
    }
  }
  throw new Error(`No embedded Python binary was staged for version ${versionTag}.`);
}

function resolveExistingPath(targetPath, label) {
  if (!targetPath || !fs.existsSync(targetPath)) {
    throw new Error(`Missing ${label}: ${targetPath || "(empty)"}`);
  }
  return fs.realpathSync(targetPath);
}

function assertPathExists(targetPath, label) {
  if (!targetPath || !fs.existsSync(targetPath)) {
    throw new Error(`Missing ${label}: ${targetPath || "(empty)"}`);
  }
}

/**
 * Windows-robust replacement for fs.rmSync(..., { recursive: true, force: true }).
 *
 * On Windows, `force: true` doesn't actually chmod read-only files writable, and
 * files touched by antivirus, Explorer thumbnails, or recent pip installs often
 * return EPERM for a few hundred milliseconds after they become idle. Instead of
 * failing the whole staging run on transient locks we:
 *  - clear the read-only bit on every entry before unlinking (covers pip-installed
 *    package metadata which ships with read-only attrs on some registries)
 *  - retry with exponential backoff on EPERM / EBUSY / ENOTEMPTY
 *
 * Non-Windows platforms use the fast path unchanged.
 */
function safeRmSync(targetPath) {
  if (!fs.existsSync(targetPath)) return;

  if (process.platform !== "win32") {
    fs.rmSync(targetPath, { recursive: true, force: true });
    return;
  }

  const clearReadOnlyRecursive = (entry) => {
    try {
      const stat = fs.lstatSync(entry);
      // Clear read-only bit (0o200 = owner-write).
      try { fs.chmodSync(entry, stat.mode | 0o200); } catch { /* ignore */ }
      if (stat.isDirectory()) {
        for (const child of fs.readdirSync(entry)) {
          clearReadOnlyRecursive(path.join(entry, child));
        }
      }
    } catch { /* ignore — rm will surface the real error below */ }
  };

  const attempts = [0, 100, 300, 800, 2000];
  let lastError = null;
  for (const delay of attempts) {
    if (delay > 0) {
      const deadline = Date.now() + delay;
      while (Date.now() < deadline) { /* spin — avoids async refactor */ }
    }
    try {
      clearReadOnlyRecursive(targetPath);
      fs.rmSync(targetPath, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
      return;
    } catch (error) {
      lastError = error;
      if (!["EPERM", "EBUSY", "ENOTEMPTY", "EACCES"].includes(error.code)) {
        throw error;
      }
    }
  }
  throw new Error(
    `Could not remove ${targetPath} after ${attempts.length} attempts — last error: ${lastError?.code ?? lastError?.message}. ` +
    `On Windows this is usually caused by Windows Defender or another process holding a file handle. ` +
    `Try closing ChaosEngineAI.exe, add the repo to Defender exclusions, then retry.`,
  );
}

function cleanupStaleTauriResources() {
  const targetRoot = path.join(tauriRoot, "target");
  const staleRoots = [
    path.join(targetRoot, "debug", "python"),
    path.join(targetRoot, "debug", "runtime"),
    path.join(targetRoot, "release", "python"),
    path.join(targetRoot, "release", "runtime"),
  ];

  for (const staleRoot of staleRoots) {
    safeRmSync(staleRoot);
  }
}

function cleanupStagedRuntimeArtifacts() {
  if (!fs.existsSync(embeddedResourcesRoot)) {
    return;
  }

  for (const entry of fs.readdirSync(embeddedResourcesRoot)) {
    if (!entry.startsWith("runtime-")) {
      continue;
    }
    safeRmSync(path.join(embeddedResourcesRoot, entry));
  }
}

function maybeSignEmbeddedRuntime() {
  // Sign whenever we're on macOS and have a signing identity available.
  // We deliberately do NOT gate this on `strict` (release) mode, because
  // the release workflow currently uses dev-mode staging to skip the
  // llama.cpp binary requirement — but still needs the embedded Python
  // runtime signed for notarization to pass.
  if (process.platform !== "darwin" || !signingIdentity) {
    return;
  }

  const entitlements = path.join(tauriRoot, "macos", "ChaosEngineAI.entitlements");
  const hasEntitlements = fs.existsSync(entitlements);

  const signTargets = collectSignTargets(stageRoot).sort((left, right) => {
    const depthDelta = pathDepth(right) - pathDepth(left);
    if (depthDelta !== 0) {
      return depthDelta;
    }
    return left.localeCompare(right);
  });

  console.log(`[stage-runtime] codesigning ${signTargets.length} embedded Mach-O targets with identity "${signingIdentity}"`);

  for (const target of signTargets) {
    const args = [
      "--force",
      "--sign",
      signingIdentity,
      "--timestamp",
      "--options",
      "runtime",
    ];
    if (hasEntitlements) {
      args.push("--entitlements", entitlements);
    }
    args.push(target);
    execFileSync("codesign", args, {
      cwd: workspaceRoot,
      stdio: "inherit",
    });
  }
}

function collectSignTargets(rootPath) {
  const targets = [];
  if (!fs.existsSync(rootPath)) {
    return targets;
  }

  walk(rootPath, (entryPath, stat) => {
    if (stat.isSymbolicLink()) {
      return false;
    }
    if (stat.isDirectory()) {
      if (looksLikeBundle(entryPath)) {
        targets.push(entryPath);
        return false;
      }
      return true;
    }
    if (isRuntimeBinary(entryPath, stat)) {
      targets.push(entryPath);
    }
    return false;
  });
  return targets;
}

function walk(currentPath, visitor) {
  const stat = fs.lstatSync(currentPath);
  const descend = visitor(currentPath, stat);
  if (!descend || !stat.isDirectory()) {
    return;
  }

  for (const entry of fs.readdirSync(currentPath)) {
    walk(path.join(currentPath, entry), visitor);
  }
}

function looksLikeBundle(targetPath) {
  return [".app", ".framework", ".appex", ".xpc"].includes(path.extname(targetPath));
}

function isRuntimeBinary(targetPath, stat) {
  const extension = path.extname(targetPath).toLowerCase();
  if ([".dylib", ".so", ".node"].includes(extension)) {
    return true;
  }

  if ((stat.mode & 0o111) !== 0) {
    return true;
  }

  return path.basename(targetPath) === "Python";
}

// The python.org framework's main dylib ships with an absolute install_name
// (`/Library/Frameworks/Python.framework/Versions/X.Y/Python`) baked into
// every linked Mach-O. End-user machines don't have that framework at that
// path, so dyld fails to launch the bundled python3 binary. Rewrite every
// reference to use @loader_path so the runtime is relocatable after tar
// extraction, then re-point the dylib's own id for completeness.
function relocateDarwinPythonReferences(rootPath) {
  if (process.platform !== "darwin") return;

  const pythonDylibPath = path.join(pythonHomeDest, "Python");
  if (!fs.existsSync(pythonDylibPath)) {
    console.warn(
      `[stage-runtime] warning: expected Python dylib at ${pythonDylibPath} — framework may be packaged differently; skipping relocation`,
    );
    return;
  }

  // python.org / actions/setup-python ship the framework pre-signed with
  // hardened-runtime flags and read-only permission bits. install_name_tool
  // refuses to modify a sealed binary, and codesign --remove-signature can
  // silently fail while the LC_CODE_SIGNATURE blob remains. To make every
  // Mach-O writeable for editing we (1) chmod u+w, (2) strip extended
  // attributes (clears com.apple.cs.CodeDirectory), then (3) remove the
  // signature. Re-signing happens at the end of relocation.
  function unsealForRewrite(filePath) {
    try { execFileSync("chmod", ["u+w", filePath], { stdio: "ignore" }); } catch {}
    try { execFileSync("xattr", ["-cr", filePath], { stdio: "ignore" }); } catch {}
    try { execFileSync("codesign", ["--remove-signature", filePath], { stdio: "ignore" }); } catch {}
  }

  // Run install_name_tool / similar and surface the real stderr in any
  // failure. Without this, Node's execFileSync swallows stderr behind a
  // generic "Command failed: ..." message and we can't see why dyld
  // editing was rejected.
  function runCapturingStderr(cmd, args) {
    try {
      execFileSync(cmd, args, { stdio: ["ignore", "ignore", "pipe"] });
      return null;
    } catch (err) {
      const stderr = err.stderr ? err.stderr.toString().trim() : "";
      return stderr || err.message.split("\n")[0];
    }
  }

  unsealForRewrite(pythonDylibPath);
  const idErr = runCapturingStderr("install_name_tool", ["-id", "@rpath/Python", pythonDylibPath]);
  if (idErr) {
    console.warn(`[stage-runtime] warning: could not set install id on ${pythonDylibPath}: ${idErr}`);
  }

  // Match any absolute reference into the python.org framework. The
  // suffix after Versions/X.Y/ maps 1:1 into our staged python/home/ tree.
  const frameworkRefPattern = /\/Library\/Frameworks\/Python\.framework\/Versions\/[\d.]+\/([^\s()]*)/g;
  const machoTargets = [];
  walk(rootPath, (entryPath, stat) => {
    if (stat.isSymbolicLink()) return false;
    if (stat.isDirectory()) return true;
    if (isMachOFile(entryPath)) machoTargets.push(entryPath);
    return false;
  });

  let rewrites = 0;
  let touchedFiles = 0;
  let filesWithMatches = 0;
  let firstFailureLogged = false;
  for (const target of machoTargets) {
    let deps;
    try {
      deps = execFileSync("otool", ["-L", target], { encoding: "utf8" });
    } catch {
      continue;
    }
    const matches = Array.from(deps.matchAll(frameworkRefPattern));
    if (matches.length === 0) continue;
    filesWithMatches++;

    // Dedupe on the full reference so we only run install_name_tool once
    // per unique path per Mach-O.
    const uniqueRefs = new Map();
    for (const match of matches) {
      const fullRef = match[0];
      const suffix = match[1] || "";
      if (!uniqueRefs.has(fullRef)) {
        uniqueRefs.set(fullRef, suffix);
      }
    }

    unsealForRewrite(target);

    let touchedThis = false;
    for (const [fullRef, suffix] of uniqueRefs) {
      const stagedPath = path.join(pythonHomeDest, suffix);
      const newRef = loaderPathReference(target, stagedPath);
      const err = runCapturingStderr("install_name_tool", ["-change", fullRef, newRef, target]);
      if (err) {
        // Avoid spamming hundreds of identical warnings; the first failure
        // typically points at a systemic cause (signature, headerpad,
        // permissions). Subsequent ones are usually the same root cause.
        if (!firstFailureLogged) {
          console.warn(
            `[stage-runtime] warning: install_name_tool -change failed on ${target} for ${fullRef}: ${err}`,
          );
          firstFailureLogged = true;
        }
      } else {
        rewrites++;
        touchedThis = true;
      }
    }
    if (touchedThis) {
      touchedFiles++;
      // arm64 binaries must be signed (even ad-hoc) to execute. If a
      // release signing identity is configured, maybeSignEmbeddedRuntime
      // will re-sign with it afterwards.
      try {
        execFileSync("codesign", ["--force", "--sign", "-", target], { stdio: "ignore" });
      } catch (err) {
        console.warn(`[stage-runtime] warning: ad-hoc re-sign failed on ${target}: ${err.message}`);
      }
    }
  }

  // Also ad-hoc re-sign the dylib itself since we edited its id.
  try {
    execFileSync("codesign", ["--force", "--sign", "-", pythonDylibPath], { stdio: "ignore" });
  } catch (err) {
    console.warn(`[stage-runtime] warning: ad-hoc re-sign failed on ${pythonDylibPath}: ${err.message}`);
  }

  if (filesWithMatches === 0) {
    console.log(
      `[stage-runtime] no Python framework relocation needed across ${machoTargets.length} Mach-O files (already portable — likely python-build-standalone)`,
    );
    return;
  }

  console.log(
    `[stage-runtime] relocated Python framework references (${rewrites} rewrites across ${touchedFiles}/${filesWithMatches} affected Mach-O files; ${machoTargets.length} scanned)`,
  );

  if (strict && touchedFiles < filesWithMatches) {
    throw new Error(
      `Python framework relocation rewrote only ${touchedFiles}/${filesWithMatches} affected Mach-O files. ` +
      `The bundle will crash on user machines without /Library/Frameworks/Python.framework installed. ` +
      `Check the install_name_tool warning above for the underlying error.`,
    );
  }
}

function loaderPathReference(consumer, target) {
  const relative = path.relative(path.dirname(consumer), target);
  // `path.relative` can produce "" when consumer and target share the same
  // directory — @loader_path/Python is the right reference in that case.
  if (!relative || relative === ".") {
    return "@loader_path/Python";
  }
  return `@loader_path/${relative}`.split(path.sep).join("/");
}

function isMachOFile(targetPath) {
  let fd;
  try {
    fd = fs.openSync(targetPath, "r");
  } catch {
    return false;
  }
  try {
    const buf = Buffer.alloc(4);
    const read = fs.readSync(fd, buf, 0, 4, 0);
    if (read < 4) return false;
    const magic = buf.readUInt32BE(0);
    // Mach-O (thin + fat) magic numbers, either byte order.
    return (
      magic === 0xfeedface || // MH_MAGIC
      magic === 0xfeedfacf || // MH_MAGIC_64
      magic === 0xcefaedfe || // MH_CIGAM
      magic === 0xcffaedfe || // MH_CIGAM_64
      magic === 0xcafebabe || // FAT_MAGIC
      magic === 0xbebafeca || // FAT_CIGAM
      magic === 0xcafebabf || // FAT_MAGIC_64
      magic === 0xbfbafeca    // FAT_CIGAM_64
    );
  } catch {
    return false;
  } finally {
    try { fs.closeSync(fd); } catch { /* ignore */ }
  }
}

function verifyBundledSampleFilm() {
  const staged = path.join(backendDest, BUNDLED_SAMPLE_FILM);
  const projectFile = path.join(staged, "project.json");
  if (!fs.existsSync(projectFile)) {
    throw new Error(`The sample film was not staged: ${projectFile} is missing.`);
  }
  const project = JSON.parse(fs.readFileSync(projectFile, "utf8"));
  const wanted = new Set();
  for (const shot of project.shots ?? []) {
    for (const take of shot.takes ?? []) {
      if (take.still) wanted.add(take.still);
      if (take.clip) wanted.add(take.clip);
    }
  }
  const missing = [...wanted].filter((rel) => !fs.existsSync(path.join(staged, rel)));
  if (missing.length > 0) {
    throw new Error(`The sample film is missing staged files: ${missing.join(", ")}`);
  }
}

function pathDepth(targetPath) {
  return targetPath.split(path.sep).length;
}

function copyTree(source, destination) {
  ensureDir(path.dirname(destination));
  // Windows: the runner's Python install holds python3.exe as a symlink to an
  // absolute CI path (C:/hostedtoolcache/...). Kept verbatim it cannot be
  // unpacked on a user's machine (no symlink privilege, dangling target), so
  // the app never started. Copy what it points at instead.
  const onWindows = process.platform === "win32";
  fs.cpSync(source, destination, {
    recursive: true,
    force: true,
    dereference: onWindows,
    verbatimSymlinks: !onWindows,
    filter: (currentPath) => !shouldIgnorePath(currentPath),
  });
}

function copyFile(source, destination) {
  ensureDir(path.dirname(destination));
  fs.copyFileSync(source, destination);
}

function copyPath(source, destination) {
  const stat = fs.lstatSync(source);
  if (stat.isDirectory()) {
    copyTree(source, destination);
    return;
  }
  ensureDir(path.dirname(destination));
  if (stat.isSymbolicLink()) {
    const target = fs.readlinkSync(source);
    safeUnlink(destination);
    fs.symlinkSync(target, destination);
    return;
  }
  fs.copyFileSync(source, destination);
}

function safeUnlink(targetPath) {
  try {
    fs.unlinkSync(targetPath);
  } catch {
    // Ignore existing path cleanup failures.
  }
}

function shouldIgnorePath(currentPath) {
  const base = path.basename(currentPath);
  // Skip the CPython build-artifact directory (Makefile, config.c,
  // python.o) — only used when rebuilding Python from source, and it
  // contains unsigned object files that trip macOS notarization.
  if (base.startsWith("config-") && base.includes("-darwin")) {
    return true;
  }
  return (
    base === "__pycache__" ||
    base === ".DS_Store" ||
    base.startsWith("._") ||
    base === "_CodeSignature" ||
    base === "Headers" ||
    base === "share" ||
    base === "pkgconfig" ||
    base === "Documentation" ||
    base.endsWith(".pyc") ||
    base.endsWith(".o") ||
    base.endsWith(".a")
  );
}

function prunePythonTestSuite(home, versionTag) {
  for (const stdlib of [path.join("lib", `python${versionTag}`), "Lib"]) {
    safeRmSync(path.join(home, stdlib, "test"));
  }
}

function pruneBundledProjectArtifacts() {
  if (!fs.existsSync(sitePackagesDest)) {
    return;
  }

  for (const entry of fs.readdirSync(sitePackagesDest)) {
    const fullPath = path.join(sitePackagesDest, entry);

    if (
      entry.startsWith("__editable__") ||
      entry.endsWith(".egg-link") ||
      /^chaosengine_ai-.*\.(dist-info|egg-info)$/.test(entry)
    ) {
      safeRmSync(fullPath);
      continue;
    }

    if (!entry.endsWith(".pth")) {
      continue;
    }

    const original = fs.readFileSync(fullPath, "utf8");
    const filtered = original
      .split(/\r?\n/)
      .filter((line) => {
        const trimmed = line.trim();
        if (!trimmed) return false;
        if (trimmed.includes(workspaceRoot)) return false;
        if (trimmed.includes("__editable__")) return false;
        if (trimmed.includes("chaosengine_ai")) return false;
        return true;
      })
      .join("\n");

    if (filtered.trim()) {
      fs.writeFileSync(fullPath, `${filtered}\n`);
    } else {
      safeRmSync(fullPath);
    }
  }
}

function ensureDir(targetPath) {
  fs.mkdirSync(targetPath, { recursive: true });
}
