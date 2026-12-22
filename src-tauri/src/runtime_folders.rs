//! Where the builds' Python runtimes are unpacked, and the removal of the ones no longer needed.
//!
//! Each build unpacks into its own ``<platform>-<hash>`` folder (see `runtime.rs`) in the app's data folder. Up to
//! 0.10 that was the temp folder, where macOS deletes what was not read for three days, and many Linux systems too:
//! the app then missed modules although its unpack was marked complete (BC-06).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Command;

use crate::runtime::{app_data_root, current_platform_tag, debug_embedded};

/// The orphan sweep, Diagnostics and the voice setup know an unpacked runtime by this name.
const RUNTIME_FOLDER: &str = "chaosengine-embedded-runtime";

/// The folders that can hold unpacked runtimes, best first: the app's data folder, then the temp folder for a data
/// folder that cannot be written.
pub fn runtime_parents() -> Vec<PathBuf> {
    let temp = Some(env::temp_dir().join(RUNTIME_FOLDER)).filter(|folder| is_ours(folder));
    app_data_root().map(|data| data.join(RUNTIME_FOLDER)).into_iter().chain(temp).collect()
}

/// False when another user made this folder. Linux users share one temp folder, so a runtime found there could be
/// anybody's program.
#[cfg(unix)]
fn is_ours(folder: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match fs::symlink_metadata(folder) {
        Ok(meta) => meta.is_dir() && meta.uid() == unsafe { libc::geteuid() },
        Err(_) => true, // not there yet
    }
}

#[cfg(not(unix))]
fn is_ours(_folder: &Path) -> bool {
    true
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
/// treated the same, so nothing in doubt is deleted). Windows refuses a write handle on a running exe and Linux
/// answers ETXTBSY; macOS opens it, so there the list of running programs decides (BC-25).
fn extraction_in_use(dir: &Path) -> bool {
    RUNTIME_PROBE_FILES.iter().any(|relative| {
        let file = dir.join(relative);
        file.is_file() && fs::OpenOptions::new().write(true).open(&file).is_err()
    }) || named_by_a_running_program(dir)
}

/// Whether a running program's command line names a file in ``dir``, by its last two folders: the temp folder has
/// two spellings on macOS (``/var`` and ``/private/var``). True when the list cannot be read.
#[cfg(unix)]
fn named_by_a_running_program(dir: &Path) -> bool {
    let (Some(name), Some(parent)) = (dir.file_name(), dir.parent().and_then(Path::file_name)) else {
        return true;
    };
    let needle = format!("{}/{}/", parent.to_string_lossy(), name.to_string_lossy());
    Command::new("ps")
        .args(["-axo", "command="])
        .output()
        .map_or(true, |output| String::from_utf8_lossy(&output.stdout).contains(&needle))
}

#[cfg(not(unix))]
fn named_by_a_running_program(_dir: &Path) -> bool {
    false
}

/// Delete the extraction folders of other builds in ``parents`` (nothing removed the old ones once: 4 GB across ten
/// folders on one PC), also the one without a hash that versions before 0.6.2 used. Folders that are in use stay,
/// and so does anything that cannot be removed. Returns what was removed.
fn prune_stale_extractions(parents: &[PathBuf], current: &Path) -> Vec<PathBuf> {
    let mut removed = Vec::new();
    let tag = current_platform_tag();
    let prefix = format!("{tag}-");
    for parent in parents {
        let Ok(entries) = fs::read_dir(parent) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if path == current || !path.is_dir() || !(name == tag || name.starts_with(&prefix)) {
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
        let _ = fs::remove_dir(parent); // the temp one, once it is empty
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
pub fn prune_stale_extractions_in_background(parents: Vec<PathBuf>, current: &Path) {
    let current = current.to_path_buf();
    std::thread::spawn(move || {
        let removed = prune_stale_extractions(&parents, &current);
        if !removed.is_empty() {
            debug_embedded(format!("removed {} old runtime folder(s)", removed.len()));
        }
    });
}

#[cfg(test)]
mod tests {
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

    fn prune(root: &Path, current: &Path) -> Vec<PathBuf> {
        prune_stale_extractions(&[root.to_path_buf()], current)
    }

    #[test]
    fn runtimes_go_to_the_apps_data_folder_and_to_temp_only_after_it() {
        let parents = runtime_parents();
        assert!(parents[0].ends_with(Path::new("ChaosEngineAI").join(RUNTIME_FOLDER)), "{:?}", parents[0]);
        assert_eq!(parents[1..], [env::temp_dir().join(RUNTIME_FOLDER)]);
    }

    #[test]
    fn old_builds_are_removed_and_the_current_one_stays() {
        let root = scratch("old");
        let current = fake_runtime(&root, "cccccccc");
        let old_a = fake_runtime(&root, "aaaaaaaa");
        let old_b = fake_runtime(&root, "bbbbbbbb");
        assert_eq!(prune(&root, &current).len(), 2);
        assert!(current.join("manifest.json").exists());
        assert!(!old_a.exists() && !old_b.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_old_temp_place_is_emptied_and_removed() {
        let root = scratch("moved");
        let (data, temp) = (root.join("data"), root.join("temp"));
        let current = fake_runtime(&data, "cccccccc");
        fake_runtime(&temp, "aaaaaaaa");
        fs::create_dir_all(temp.join(current_platform_tag())).unwrap(); // before 0.6.2
        assert_eq!(prune_stale_extractions(&[data, temp.clone()], &current).len(), 2);
        assert!(current.exists() && !temp.exists());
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
        assert!(prune(&root, &current).is_empty());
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
        assert!(prune(&root, &current).is_empty());
        assert!(busy.exists());
        let mut permissions = fs::metadata(&python).unwrap().permissions();
        permissions.set_readonly(false);
        fs::set_permissions(&python, permissions).unwrap();
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_with_a_running_program_is_kept_until_it_ends() {
        use std::os::unix::process::CommandExt;
        let root = scratch("running");
        let current = fake_runtime(&root, "cccccccc");
        let busy = fake_runtime(&root, "eeeeeeee");
        let mut program =
            Command::new("sleep").arg0(busy.join("python/home/bin/python3")).arg("30").spawn().unwrap();
        let kept = prune(&root, &current);
        program.kill().unwrap();
        program.wait().unwrap();
        assert!(kept.is_empty());
        assert_eq!(prune(&root, &current), [busy]);
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_in_the_shared_temp_folder_is_not_ours() {
        let root = scratch("link");
        std::os::unix::fs::symlink(&root, root.join("link")).unwrap();
        assert!(is_ours(&root) && is_ours(&root.join("missing")));
        assert!(!is_ours(&root.join("link")));
        assert!(!is_ours(Path::new("/usr")) || unsafe { libc::geteuid() } == 0);
        let _ = fs::remove_dir_all(&root);
    }
}
