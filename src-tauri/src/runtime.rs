//! Embedded Python runtime extraction + env-setup helpers.
//!
//! Owns the EmbeddedRuntimeManifest + EmbeddedRuntime structs that
//! describe the bundled Python sidecar, plus all the helpers that
//! locate the bundled tar, extract it on first launch, namespace the
//! persistent user-local extras dir by Python ABI tag, and apply the
//! resulting library/path/PYTHONPATH env vars to the spawned Command.
//!
//! Extracted from `src-tauri/src/lib.rs` as part of the v0.8.0
//! Phase 3-3 refactor.

use serde::Deserialize;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use tauri::{AppHandle, Manager};
use tar::Archive;

use crate::binaries::{find_in_path, resolve_candidate};
use crate::env_setup::{apply_library_path, join_paths, prepend_env_paths};


#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddedRuntimeManifest {
    pub mode: Option<String>,
    pub backend_root: String,
    pub python_binary: String,
    pub python_home: String,
    pub python_path: Vec<String>,
    pub library_path_entries: Vec<String>,
    pub path_entries: Vec<String>,
    pub llama_server: Option<String>,
    pub llama_server_turbo: Option<String>,
    pub llama_cli: Option<String>,
    pub sd_cpp: Option<String>,
    // ``"3.12"`` etc. — used to namespace the persistent extras dir so
    // wheels compiled for Python X.Y don't get loaded by a different X.Z.
    pub python_version: Option<String>,
}

#[derive(Clone)]
pub struct EmbeddedRuntime {
    pub backend_root: PathBuf,
    pub python_binary: PathBuf,
    pub python_home: PathBuf,
    pub python_path: Vec<PathBuf>,
    pub library_path_entries: Vec<PathBuf>,
    pub path_entries: Vec<PathBuf>,
    pub llama_server: Option<PathBuf>,
    pub llama_server_turbo: Option<PathBuf>,
    pub llama_cli: Option<PathBuf>,
    pub sd_cpp: Option<PathBuf>,
    pub python_version: Option<String>,
}

pub fn apply_embedded_runtime_env(command: &mut Command, runtime: &EmbeddedRuntime) {
    command
        .env("PYTHONHOME", runtime.python_home.as_os_str())
        .env("PYTHONNOUSERSITE", "1")
        .env("CHAOSENGINE_EMBEDDED_RUNTIME", "1");

    // Insert the user-local extras dir after the app backend but before
    // bundled site-packages. Runtime-installed packages (CUDA torch,
    // diffusers, etc.) still shadow bundled third-party wheels, while
    // app-owned adapter modules in backend/ keep priority over same-named
    // upstream packages installed into extras.
    //
    // The extras dir lives outside the ephemeral %TEMP% runtime extraction
    // so it survives app updates — the installer re-extracts the bundled
    // runtime from scratch on each launch, but never touches the extras tree.
    // (CHAOSENGINE_EXTRAS_SITE_PACKAGES is already set by the caller so
    // the backend can target it for pip --target installs.)
    let extras_dir = chaosengine_extras_site_packages_for_python(
        &runtime.python_binary,
        runtime.python_version.as_deref(),
    )
    .filter(|path| path.is_dir());
    let mut python_path_entries: Vec<PathBuf> = Vec::with_capacity(runtime.python_path.len() + 1);
    if let Some(first) = runtime.python_path.first() {
        python_path_entries.push(first.clone());
    }
    if let Some(extras) = extras_dir.as_ref() {
        python_path_entries.push(extras.clone());
    }
    python_path_entries.extend(runtime.python_path.iter().skip(1).cloned());
    if let Some(python_path) = join_paths(&python_path_entries) {
        command.env("PYTHONPATH", python_path);
    }
    if let Some(path_value) = prepend_env_paths("PATH", &runtime.path_entries) {
        command.env("PATH", path_value);
    }

    apply_library_path(command, "DYLD_LIBRARY_PATH", &runtime.library_path_entries);
    apply_library_path(
        command,
        "DYLD_FALLBACK_LIBRARY_PATH",
        &runtime.library_path_entries,
    );
    apply_library_path(command, "LD_LIBRARY_PATH", &runtime.library_path_entries);

    if let Some(cert_bundle) = resolve_cert_bundle(runtime) {
        command.env("SSL_CERT_FILE", cert_bundle.as_os_str());
    }
}

/// Persistent user-local site-packages directory. Survives app updates,
/// so CUDA torch / diffusers installed once stays installed forever.
///
/// Path is namespaced by Python ``major.minor`` (``cp312``, ``cp311``)
/// because compiled C-extensions are ABI-incompatible across Python
/// versions. A pydantic_core wheel built for cp311 will fail to import
/// on cp312 and stall app launch — see the rc.4 boot crash that drove
/// this scheme.
///
/// - Windows: ``%LOCALAPPDATA%\ChaosEngineAI\extras\cp{tag}\site-packages``
/// - macOS:   ``~/Library/Application Support/ChaosEngineAI/extras/cp{tag}/site-packages``
/// - Linux:   ``$XDG_DATA_HOME/ChaosEngineAI/extras/cp{tag}/site-packages``
///            (fallback ``~/.local/share/...``)
///
/// Returns ``None`` if we can't resolve a home directory at all (headless
/// environments). Callers treat that as "no extras available".
pub fn chaosengine_extras_root() -> Option<PathBuf> {
    // The extras tree lives OUTSIDE the Tauri install directory so it
    // survives uninstall + reinstall cycles — re-downloading the 2.5 GB
    // GPU bundle on every desktop upgrade is unacceptable. The Windows
    // NSIS installer is told to leave this path alone via the empty
    // hooks in ``src-tauri/installer.nsh``; if anyone changes either
    // side the other MUST be kept in sync.
    let base = if cfg!(windows) {
        env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .or_else(|| env::var_os("APPDATA").map(PathBuf::from))
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME")
            .map(|home| PathBuf::from(home).join("Library").join("Application Support"))
    } else {
        env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".local").join("share")))
    }?;
    Some(base.join("ChaosEngineAI").join("extras"))
}

pub fn python_version_tag(raw: &str) -> Option<String> {
    // Accept "3.12", "3.12.7", "cpython-3.12.7+...", etc. Extract major.minor.
    let mut parts = raw.split(|c: char| !c.is_ascii_digit() && c != '.');
    let candidate = parts.find(|chunk| chunk.contains('.'))?;
    let mut iter = candidate.split('.');
    let major = iter.next()?.parse::<u32>().ok()?;
    let minor = iter.next()?.parse::<u32>().ok()?;
    Some(format!("cp{major}{minor}"))
}

pub fn detect_python_version_tag(python: &Path) -> Option<String> {
    let output = Command::new(python)
        .args([
            "-c",
            "import sys;print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    python_version_tag(raw.trim())
}

pub fn chaosengine_extras_site_packages_for(tag: &str) -> Option<PathBuf> {
    Some(chaosengine_extras_root()?.join(tag).join("site-packages"))
}

pub fn chaosengine_extras_site_packages_for_python(python: &Path, hint: Option<&str>) -> Option<PathBuf> {
    let tag = hint
        .and_then(python_version_tag)
        .or_else(|| detect_python_version_tag(python))?;
    chaosengine_extras_site_packages_for(&tag)
}

pub fn ensure_extras_site_packages_for_python(python: &Path, hint: Option<&str>) -> Option<PathBuf> {
    let path = chaosengine_extras_site_packages_for_python(python, hint)?;
    match fs::create_dir_all(&path) {
        Ok(_) => Some(path),
        Err(error) => {
            debug_embedded(format!(
                "failed to create extras dir {}: {error}",
                path.display(),
            ));
            None
        }
    }
}

pub fn resolve_cert_bundle(runtime: &EmbeddedRuntime) -> Option<PathBuf> {
    runtime
        .python_path
        .iter()
        .map(|base| base.join("certifi").join("cacert.pem"))
        .find(|path| path.exists())
}

pub fn source_workspace_root() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    root.canonicalize().unwrap_or(root)
}

pub fn current_platform_tag() -> String {
    let platform = match env::consts::OS {
        "macos" => "darwin",
        other => other,
    };
    format!("{platform}-{}", env::consts::ARCH)
}

/// Short fingerprint of the manifest content used as an extraction-dir
/// suffix. DefaultHasher is not cryptographic and not stable across Rust
/// versions, but we only need within-process stability: same input →
/// same dir name for this running binary.
pub fn manifest_fingerprint(manifest_payload: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    manifest_payload.hash(&mut hasher);
    // 8 hex chars is ~4B values — plenty for the handful of manifest
    // revisions a single install ever sees, and short enough to keep
    // MAX_PATH headroom on Windows for deep torch/lib paths.
    format!("{:08x}", hasher.finish() as u32)
}

/// Best-effort cleanup of the pre-0.6.2 unsuffixed extraction path
/// (``chaosengine-embedded-runtime/<platform>/``). The new layout uses a
/// manifest-hash suffix, so the old path is unambiguously stale after
/// a 0.6.2+ install. Ignoring rmtree failures is fine — TEMP gets
/// cleaned by the OS periodically, and leaving a dead directory in
/// place doesn't affect correctness.
pub fn cleanup_legacy_extraction_root() {
    let legacy = env::temp_dir()
        .join("chaosengine-embedded-runtime")
        .join(current_platform_tag());
    if legacy.exists() {
        let _ = fs::remove_dir_all(&legacy);
    }
}

/// Files whose being locked shows that a runtime folder belongs to a running app: its interpreter or llama-server.
const RUNTIME_PROBE_FILES: [&str; 5] = [
    "python/home/python.exe",
    "python/home/bin/python3",
    "python/bin/python3",
    "bin/llama-server.exe",
    "bin/llama-server",
];

/// True when a program from this extraction folder is running (or the files cannot be opened for writing, which is
/// treated the same, so nothing in doubt is deleted). Windows refuses a write handle on a running exe, Unix answers
/// ETXTBSY.
fn extraction_in_use(dir: &Path) -> bool {
    RUNTIME_PROBE_FILES.iter().any(|relative| {
        let file = dir.join(relative);
        file.is_file() && fs::OpenOptions::new().write(true).open(&file).is_err()
    })
}

/// Delete the extraction folders of earlier builds next to ``current`` (each build unpacks into its own
/// ``<platform>-<hash>`` folder and nothing removed the old ones: 4 GB across ten folders on one PC). Folders that
/// are in use stay, and so does anything that cannot be removed. Returns what was removed.
pub fn prune_stale_extractions(current: &Path) -> Vec<PathBuf> {
    let mut removed = Vec::new();
    let Some(parent) = current.parent() else {
        return removed;
    };
    let prefix = format!("{}-", current_platform_tag());
    let Ok(entries) = fs::read_dir(parent) else {
        return removed;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path == current || !path.is_dir() || !name.starts_with(&prefix) {
            continue;
        }
        if name.contains(".partial-") && partial_may_be_in_progress(&path) {
            continue;
        }
        if extraction_in_use(&path) {
            debug_embedded(format!("keeping {} (in use)", path.display()));
            continue;
        }
        if fs::remove_dir_all(&path).is_ok() {
            removed.push(path);
        }
    }
    removed
}

/// A ``.partial-<pid>`` folder touched in the last hour may belong to another copy of the app that is unpacking
/// right now; older ones are leftovers of an interrupted first launch and are removed.
fn partial_may_be_in_progress(dir: &Path) -> bool {
    fs::metadata(dir)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .map_or(true, |age| age < std::time::Duration::from_secs(3600))
}

/// ``prune_stale_extractions`` off the startup path: deleting a few hundred MB per old build takes seconds.
fn prune_stale_extractions_in_background(current: &Path) {
    let current = current.to_path_buf();
    std::thread::spawn(move || {
        let removed = prune_stale_extractions(&current);
        if !removed.is_empty() {
            debug_embedded(format!("removed {} old runtime folder(s)", removed.len()));
        }
    });
}

pub fn embedded_debug_enabled() -> bool {
    env::var_os("CHAOSENGINE_DEBUG_EMBEDDED").is_some()
}

pub fn debug_embedded(message: impl AsRef<str>) {
    if embedded_debug_enabled() {
        eprintln!("[embedded-runtime] {}", message.as_ref());
    }
}

pub fn embedded_resource_roots(app: &AppHandle) -> Vec<PathBuf> {
    let mut roots = Vec::new();

    if let Ok(resource_dir) = app.path().resource_dir() {
        roots.push(resource_dir.join("embedded"));
    }

    let dev_resources = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("embedded");
    if !roots.iter().any(|candidate| candidate == &dev_resources) {
        roots.push(dev_resources);
    }

    roots
}

pub fn resolve_embedded_runtime(app: &AppHandle) -> Option<EmbeddedRuntime> {
    let tag = current_platform_tag();
    let candidates = embedded_resource_roots(app);
    for candidate in &candidates {
        debug_embedded(format!("checking resource root {}", candidate.display()));
    }
    let (manifest_path, archive_path) = candidates
        .into_iter()
        .map(|root| {
            (
                root.join(format!("runtime-{tag}.manifest.json")),
                root.join(format!("runtime-{tag}.tar.gz")),
            )
        })
        .find(|(manifest_path, archive_path)| manifest_path.exists() && archive_path.exists())?;
    debug_embedded(format!(
        "using manifest {} and archive {}",
        manifest_path.display(),
        archive_path.display()
    ));

    let manifest_payload = match fs::read_to_string(&manifest_path) {
        Ok(payload) => payload,
        Err(error) => {
            debug_embedded(format!(
                "failed to read manifest {}: {error}",
                manifest_path.display()
            ));
            return None;
        }
    };
    let manifest: EmbeddedRuntimeManifest = match serde_json::from_str(&manifest_payload) {
        Ok(parsed) => parsed,
        Err(error) => {
            debug_embedded(format!(
                "failed to parse manifest {}: {error}",
                manifest_path.display()
            ));
            return None;
        }
    };
    if manifest.mode.as_deref() == Some("development") {
        let source_root = source_workspace_root();
        if source_root.join("backend_service").join("app.py").exists() {
            debug_embedded(format!(
                "development embedded runtime detected; preferring source workspace {}",
                source_root.display()
            ));
            return None;
        }
    }
    let extracted_root = match ensure_embedded_runtime_extracted(app, &archive_path, &manifest_path) {
        Ok(path) => path,
        Err(error) => {
            debug_embedded(error);
            return None;
        }
    };
    debug_embedded(format!("extracted runtime to {}", extracted_root.display()));

    let runtime = EmbeddedRuntime {
        backend_root: extracted_root.join(&manifest.backend_root),
        python_binary: extracted_root.join(&manifest.python_binary),
        python_home: extracted_root.join(&manifest.python_home),
        python_path: manifest
            .python_path
            .iter()
            .map(|entry| extracted_root.join(entry))
            .collect(),
        library_path_entries: manifest
            .library_path_entries
            .iter()
            .map(|entry| extracted_root.join(entry))
            .collect(),
        path_entries: manifest
            .path_entries
            .iter()
            .map(|entry| extracted_root.join(entry))
            .collect(),
        llama_server: manifest
            .llama_server
            .as_ref()
            .map(|entry| extracted_root.join(entry)),
        llama_server_turbo: manifest
            .llama_server_turbo
            .as_ref()
            .map(|entry| extracted_root.join(entry)),
        llama_cli: manifest.llama_cli.as_ref().map(|entry| extracted_root.join(entry)),
        sd_cpp: manifest.sd_cpp.as_ref().map(|entry| extracted_root.join(entry)),
        python_version: manifest.python_version.clone(),
    };

    if runtime.backend_root.exists() && runtime.python_binary.exists() && runtime.python_home.exists() {
        debug_embedded("embedded runtime passed file existence checks");
        Some(runtime)
    } else {
        debug_embedded("embedded runtime failed file existence checks");
        None
    }
}

pub fn ensure_embedded_runtime_extracted(
    _app: &AppHandle,
    archive_path: &Path,
    manifest_path: &Path,
) -> Result<PathBuf, String> {
    let manifest_payload = fs::read_to_string(manifest_path)
        .map_err(|error| format!("failed to read manifest {}: {error}", manifest_path.display()))?;

    // Key the extraction directory by a hash of the manifest content.
    // Why: the old code used a fixed path per platform and rmtree'd it
    // on manifest change, which was silently failing on Windows when
    // torch/lib/*.dll or llama-server.exe was still held open by a
    // prior session (or Windows Defender's lingering scan lock). The
    // rmtree swallowed the error, unpack then wrote into a dirty dir,
    // and users ended up with an empty backend/ + a fresh manifest.json
    // claiming the extraction was current. Observed on the user's box:
    // backend/ directory present but empty, backend_service missing.
    //
    // By hashing the manifest, each unique build lands in its own
    // directory. No path is ever overwritten — fresh extraction is
    // always to a fresh dir. Old directories become orphans in %TEMP%
    // but Windows / macOS clean TEMP periodically, and the legacy
    // cleanup below handles the unsuffixed dir from earlier versions.
    //
    // Hash is u64 via DefaultHasher, first 8 hex chars. That's 4B
    // possible values — collision chance for the handful of manifest
    // versions a user accumulates is negligible. Short keeps Windows
    // MAX_PATH headroom for deep ``site-packages`` paths.
    let fingerprint = manifest_fingerprint(&manifest_payload);
    let extraction_root = env::temp_dir()
        .join("chaosengine-embedded-runtime")
        .join(format!("{}-{}", current_platform_tag(), fingerprint));
    extract_runtime_archive(archive_path, &extraction_root, &manifest_payload)?;
    prune_stale_extractions_in_background(&extraction_root);
    Ok(extraction_root)
}

/// Written into the extraction folder only after the whole archive unpacked. The archive itself carries a
/// ``manifest.json`` near its start, so that file alone cannot tell a finished unpack from an interrupted one.
const EXTRACTION_COMPLETE_MARKER: &str = ".extraction-complete";

fn extraction_is_complete(dir: &Path, manifest_payload: &str) -> bool {
    fs::read_to_string(dir.join(EXTRACTION_COMPLETE_MARKER)).ok().as_deref() == Some(manifest_payload)
}

/// Rename with a few retries: on Windows a folder of freshly written files is often briefly held by an
/// antivirus scan or the search indexer, which makes ``MoveFileEx`` fail with access denied.
fn rename_with_retries(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut attempt = 0;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(error) if attempt < 10 && !to.exists() => {
                attempt += 1;
                debug_embedded(format!("rename {} failed ({error}), retrying", from.display()));
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(error) => return Err(error),
        }
    }
}

/// Unpack ``archive_path`` into ``extraction_root`` atomically: the archive goes into a sibling
/// ``<name>.partial-<pid>`` folder, which is marked complete and renamed into place only after the unpack
/// succeeded. An interrupted first launch therefore leaves no folder that looks finished. A folder at
/// ``extraction_root`` without the completion marker (left by an older build's in-place unpack) is replaced.
fn extract_runtime_archive(archive_path: &Path, extraction_root: &Path, manifest_payload: &str) -> Result<(), String> {
    if extraction_is_complete(extraction_root, manifest_payload) {
        return Ok(());
    }

    let name = extraction_root
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .ok_or_else(|| format!("invalid extraction root {}", extraction_root.display()))?;
    // Per-process name, so two copies of the app started together on first launch do not unpack into
    // (or delete) the same folder.
    let partial = extraction_root.with_file_name(format!("{name}.partial-{}", std::process::id()));
    if partial.exists() {
        fs::remove_dir_all(&partial).map_err(|error| {
            format!("failed to clear leftover partial extraction {}: {error}", partial.display())
        })?;
    }
    fs::create_dir_all(&partial).map_err(|error| {
        format!("failed to create extraction folder {}: {error}", partial.display())
    })?;

    let unpacked = (|| -> Result<(), String> {
        let archive_file = fs::File::open(archive_path)
            .map_err(|error| format!("failed to open archive {}: {error}", archive_path.display()))?;
        let mut archive = Archive::new(flate2::read::GzDecoder::new(archive_file));
        archive.set_unpack_xattrs(false);
        archive.set_preserve_permissions(false);
        archive.set_preserve_ownerships(false);
        archive.set_preserve_mtime(false);
        archive.unpack(&partial).map_err(|error| {
            format!(
                "failed to unpack archive {} into {}: {error}",
                archive_path.display(),
                partial.display()
            )
        })?;
        let manifest = partial.join("manifest.json");
        if !manifest.exists() {
            fs::write(&manifest, manifest_payload)
                .map_err(|error| format!("failed to write extracted manifest {}: {error}", manifest.display()))?;
        }
        fs::write(partial.join(EXTRACTION_COMPLETE_MARKER), manifest_payload)
            .map_err(|error| format!("failed to mark extraction complete in {}: {error}", partial.display()))
    })();
    if let Err(error) = unpacked {
        let _ = fs::remove_dir_all(&partial);
        return Err(error);
    }

    // Another copy of the app may have finished first; use its folder.
    if extraction_is_complete(extraction_root, manifest_payload) {
        let _ = fs::remove_dir_all(&partial);
        return Ok(());
    }
    // An unmarked folder here is an interrupted unpack from an older build.
    if extraction_root.exists() {
        if let Err(error) = fs::remove_dir_all(extraction_root) {
            let _ = fs::remove_dir_all(&partial);
            return Err(format!(
                "failed to clear partial extraction {}: {error}. \
                 Close ChaosEngineAI fully and try again, or delete \
                 the directory manually.",
                extraction_root.display(),
            ));
        }
    }
    if let Err(error) = rename_with_retries(&partial, extraction_root) {
        let finished_elsewhere = extraction_is_complete(extraction_root, manifest_payload);
        let _ = fs::remove_dir_all(&partial);
        if finished_elsewhere {
            return Ok(());
        }
        return Err(format!(
            "failed to move {} to {}: {error}",
            partial.display(),
            extraction_root.display()
        ));
    }
    Ok(())
}

pub fn legacy_resource_python_root(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .resource_dir()
        .ok()
        .map(|path| path.join("python"))
        .filter(|path| path.join("backend_service").join("app.py").exists())
}

pub fn resolve_workspace_root(app: &AppHandle) -> Option<PathBuf> {
    if let Some(value) = env::var_os("CHAOSENGINE_BACKEND_ROOT") {
        let path = PathBuf::from(value);
        if path.join("backend_service").join("app.py").exists() {
            return Some(path.canonicalize().unwrap_or(path));
        }
    }

    if let Some(resource_path) = legacy_resource_python_root(app) {
        return Some(resource_path);
    }

    let source_root = source_workspace_root();
    if source_root.join("backend_service").join("app.py").exists() {
        return Some(source_root);
    }

    None
}

pub fn resolve_python_executable(workspace_root: &Path) -> Option<PathBuf> {
    if let Some(value) = env::var_os("CHAOSENGINE_MLX_PYTHON") {
        if let Some(path) = resolve_candidate(value) {
            return Some(path);
        }
    }

    let candidates = vec![
        // Windows
        workspace_root.join(".venv").join("Scripts").join("python.exe"),
        workspace_root.join("Scripts").join("python.exe"),
        // Unix
        workspace_root.join(".venv").join("bin").join("python"),
        workspace_root.join(".venv").join("bin").join("python3"),
        workspace_root.join("bin").join("python3"),
        workspace_root.join("bin").join("python"),
    ];

    for candidate in candidates {
        if candidate.exists() {
            return Some(candidate);
        }
    }

    find_in_path(&["python3", "python"])
}

#[cfg(test)]
mod prune_tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = env::temp_dir().join(format!("chaosengine-prune-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn fake_runtime(root: &Path, suffix: &str) -> PathBuf {
        let dir = root.join(format!("{}-{suffix}", current_platform_tag()));
        fs::create_dir_all(dir.join("python/home")).unwrap();
        fs::write(dir.join("manifest.json"), "{}").unwrap();
        fs::write(dir.join("python/home/python.exe"), "x").unwrap();
        dir
    }

    #[test]
    fn old_builds_are_removed_and_the_current_one_stays() {
        let root = scratch("old");
        let current = fake_runtime(&root, "cccccccc");
        let old_a = fake_runtime(&root, "aaaaaaaa");
        let old_b = fake_runtime(&root, "bbbbbbbb");
        let removed = prune_stale_extractions(&current);
        assert_eq!(removed.len(), 2);
        assert!(current.join("manifest.json").exists());
        assert!(!old_a.exists() && !old_b.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn other_platforms_and_unrelated_folders_stay() {
        let root = scratch("other");
        let current = fake_runtime(&root, "cccccccc");
        let other = root.join("someos-arch-aaaaaaaa");
        let unrelated = root.join("notes");
        fs::create_dir_all(&other).unwrap();
        fs::create_dir_all(&unrelated).unwrap();
        assert!(prune_stale_extractions(&current).is_empty());
        assert!(other.exists() && unrelated.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_folder_whose_interpreter_cannot_be_opened_for_writing_is_kept() {
        let root = scratch("busy");
        let current = fake_runtime(&root, "cccccccc");
        let busy = fake_runtime(&root, "dddddddd");
        let python = busy.join("python/home/python.exe");
        let mut permissions = fs::metadata(&python).unwrap().permissions();
        permissions.set_readonly(true); // stands in for the sharing violation of a running exe
        fs::set_permissions(&python, permissions).unwrap();
        assert!(extraction_in_use(&busy));
        assert!(prune_stale_extractions(&current).is_empty());
        assert!(busy.exists());
        let mut permissions = fs::metadata(&python).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&python, permissions).unwrap();
        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod extraction_tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = env::temp_dir().join(format!("chaosengine-extract-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    /// A gzip tar with ``manifest.json`` first and ``backend/app.py`` after it, the order stage-runtime.mjs produces.
    fn write_archive(path: &Path, manifest: &str) {
        let file = fs::File::create(path).unwrap();
        let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
        let mut builder = tar::Builder::new(encoder);
        for (name, body) in [("manifest.json", manifest.as_bytes()), ("backend/app.py", b"print(1)\n".as_slice())] {
            let mut header = tar::Header::new_gnu();
            header.set_size(body.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append_data(&mut header, name, body).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap();
    }

    #[test]
    fn unpack_lands_complete_and_leaves_no_partial_folder() {
        let root = scratch("ok");
        let archive = root.join("runtime.tar.gz");
        write_archive(&archive, "{\"v\":1}");
        let target = root.join("plat-aaaaaaaa");
        extract_runtime_archive(&archive, &target, "{\"v\":1}").unwrap();
        assert!(target.join("backend/app.py").is_file());
        assert!(extraction_is_complete(&target, "{\"v\":1}"));
        let leftovers: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .filter(|entry| entry.file_name().to_string_lossy().contains(".partial"))
            .collect();
        assert!(leftovers.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_interrupted_unpack_with_only_the_manifest_is_redone() {
        let root = scratch("interrupted");
        let archive = root.join("runtime.tar.gz");
        write_archive(&archive, "{\"v\":1}");
        let target = root.join("plat-aaaaaaaa");
        // What an interrupted in-place unpack used to leave: the manifest, nothing else.
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("manifest.json"), "{\"v\":1}").unwrap();
        assert!(!extraction_is_complete(&target, "{\"v\":1}"));
        extract_runtime_archive(&archive, &target, "{\"v\":1}").unwrap();
        assert!(target.join("backend/app.py").is_file());
        assert!(extraction_is_complete(&target, "{\"v\":1}"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_failed_unpack_leaves_neither_the_target_nor_a_partial_folder() {
        let root = scratch("broken");
        let archive = root.join("runtime.tar.gz");
        fs::write(&archive, b"not a gzip archive").unwrap();
        let target = root.join("plat-aaaaaaaa");
        assert!(extract_runtime_archive(&archive, &target, "{}").is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1); // only the archive
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_leftover_partial_folder_from_this_process_id_is_cleared() {
        let root = scratch("leftover");
        let archive = root.join("runtime.tar.gz");
        write_archive(&archive, "{}");
        let target = root.join("plat-aaaaaaaa");
        let partial = root.join(format!("plat-aaaaaaaa.partial-{}", std::process::id()));
        fs::create_dir_all(partial.join("junk")).unwrap();
        extract_runtime_archive(&archive, &target, "{}").unwrap();
        assert!(!partial.exists());
        assert!(!target.join("junk").exists());
        let _ = fs::remove_dir_all(&root);
    }
}
