//! Orphan-process cleanup at app launch.
//!
//! Sweeps any leftover ChaosEngineAI subprocess (Python sidecar +
//! llama.cpp children) whose parent died without tearing down its
//! subprocess tree — a 28 GB llama-server orphan otherwise stays
//! wedged until the user manually kills it.
//!
//! Three platform variants:
//! - **Unix** (Linux + macOS): walk `ps -axo pid,ppid,command` and
//!   kill anything with `ppid == 1` whose command line matches one of
//!   our markers (`backend_service.app`, `llama-server*`, `llama-cli`).
//! - **Windows**: `Get-CimInstance Win32_Process` queries (Windows
//!   PowerShell) filter by command-line
//!   substring or image name, then `tasklist` checks parent liveness
//!   before `taskkill /F /T` removes the orphan tree.
//! - **Other** (BSDs, illumos, etc.): no-op.
//!
//! Extracted from `lib.rs` as part of the v0.8.0 refactor.

#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::process::Command;
#[cfg(unix)]
use std::{thread, time::Duration};

#[cfg(unix)]
pub fn terminate_process_group(pid: i32) {
    unsafe {
        libc::killpg(pid, libc::SIGTERM);
    }
    thread::sleep(Duration::from_millis(300));
    unsafe {
        libc::killpg(pid, libc::SIGKILL);
    }
}

// Substrings / image names that identify a process as a ChaosEngineAI
// subprocess. Ordered turbo-first because substring matching on Unix
// uses `.contains()` — if `llama-server` matched first, it would
// swallow `llama-server-turbo` which has different kill semantics
// down the road (e.g. we might want to preserve turbo logs).
#[cfg(unix)]
const ORPHAN_COMMAND_MARKERS: &[&str] = &[
    "backend_service.app",
    "llama-server-turbo",
    "llama-server",
    "llama-cli",
];

#[cfg(unix)]
pub fn cleanup_orphaned_backends() {
    // Sweep processes re-parented to init (ppid==1) whose command line
    // matches a ChaosEngineAI marker. Covers both the Python sidecar
    // AND its llama.cpp children — when the sidecar crashes before
    // tearing down its subprocess tree, the llama-server processes
    // (which can be 3-30 GB each for large models) otherwise stay
    // wedged until the user manually task-kills them.
    let output = match Command::new("ps")
        .args(["-axo", "pid=,ppid=,command="])
        .output()
    {
        Ok(output) => output,
        Err(_) => return,
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(pid_raw) = parts.next() else {
            continue;
        };
        let Some(ppid_raw) = parts.next() else {
            continue;
        };
        let command = parts.collect::<Vec<_>>().join(" ");
        let Ok(pid) = pid_raw.parse::<i32>() else {
            continue;
        };
        let Ok(ppid) = ppid_raw.parse::<i32>() else {
            continue;
        };
        if ppid != 1 {
            continue;
        }
        if !ORPHAN_COMMAND_MARKERS.iter().any(|marker| command.contains(marker)) {
            continue;
        }
        terminate_process_group(pid);
    }
}

#[cfg(windows)]
pub fn cleanup_orphaned_backends() {
    // Sweep orphaned ChaosEngineAI subprocesses whose parent is gone.
    // Unlike Unix, Windows keeps the orphan's original PPID around, so
    // we check parent liveness via tasklist rather than relying on a
    // re-parent-to-init signal.
    //
    // One WMI query, since each costs a PowerShell start on the launch path
    // before the backend can start (two used to run one after the other):
    // - Python sidecar orphans, matched by a command line containing
    //   `backend_service.app`;
    // - llama.cpp binary orphans, matched by image name: the standard
    //   `llama-server.exe`, the TurboQuant fork `llama-server-turbo.exe`
    //   and `llama-cli.exe`. These are the big memory hogs when they leak
    //   (the user reported two 28 GB processes surviving app close).
    sweep_orphans_by_wmi_filter(ORPHAN_WMI_FILTER);
}

#[cfg(windows)]
const ORPHAN_WMI_FILTER: &str = "CommandLine LIKE '%backend_service.app%' \
     OR Name='llama-server.exe' OR Name='llama-server-turbo.exe' OR Name='llama-cli.exe'";

/// Windows PowerShell from System32, so a `powershell.exe` earlier on PATH is never run.
#[cfg(windows)]
fn windows_powershell() -> std::path::PathBuf {
    std::env::var_os("SystemRoot")
        .map(|root| {
            std::path::PathBuf::from(root)
                .join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe")
        })
        .filter(|path| path.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("powershell.exe"))
}

/// `(parent pid, pid)` of every process matching the WQL `filter`, read through `Get-CimInstance Win32_Process`
/// (`wmic`, used before, is gone from current Windows 11). `None` when PowerShell could not be run.
#[cfg(windows)]
fn query_processes(filter: &str) -> Option<Vec<(u32, u32)>> {
    // The filter is one of our constants and holds only single quotes, so double quotes can wrap it.
    let script = format!(
        "Get-CimInstance -ClassName Win32_Process -Filter \"{filter}\" | \
         ForEach-Object {{ \"$($_.ParentProcessId),$($_.ProcessId)\" }}"
    );
    let output = Command::new(windows_powershell())
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .creation_flags(0x08000000) // CREATE_NO_WINDOW
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(parse_process_pairs(&String::from_utf8_lossy(&output.stdout)))
}

/// Parse `ppid,pid` lines; anything else is skipped.
#[cfg(windows)]
fn parse_process_pairs(stdout: &str) -> Vec<(u32, u32)> {
    stdout
        .lines()
        .filter_map(|line| {
            let (ppid, pid) = line.trim().split_once(',')?;
            Some((ppid.trim().parse().ok()?, pid.trim().parse().ok()?))
        })
        .collect()
}

#[cfg(windows)]
fn sweep_orphans_by_wmi_filter(filter: &str) {
    let Some(processes) = query_processes(filter) else {
        return;
    };
    for (ppid, pid) in processes {
        // Check if parent is still running. If tasklist itself fails
        // (Windows Defender hook, permissions, etc.) we conservatively
        // assume the parent IS alive so we don't kill a legitimate
        // child of a running backend.
        let parent_alive = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {ppid}"), "/NH"])
            .creation_flags(0x08000000)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains(&ppid.to_string()))
            .unwrap_or(true);
        if !parent_alive {
            let _ = Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .creation_flags(0x08000000)
                .output();
        }
    }
}

#[cfg(not(any(unix, windows)))]
pub fn cleanup_orphaned_backends() {}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn process_pairs_are_parsed_and_noise_is_skipped() {
        let parsed = parse_process_pairs("12,34\r\n\r\nWARNING: x\r\n 5 , 6 \r\n7,\r\n");
        assert_eq!(parsed, vec![(12, 34), (5, 6)]);
    }

    #[test]
    fn the_combined_orphan_filter_is_valid_wql() {
        // A malformed filter makes Get-CimInstance fail, which query_processes reports as None.
        assert!(query_processes(ORPHAN_WMI_FILTER).is_some());
    }

    #[test]
    fn the_wmi_query_finds_this_test_process() {
        let me = std::process::id();
        let found = query_processes(&format!("ProcessId={me}")).expect("PowerShell ran");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1, me);
    }

    #[test]
    fn a_command_line_like_filter_runs() {
        // The sidecar filter itself must be valid WQL (PowerShell exits non-zero on a bad filter).
        assert!(query_processes("CommandLine LIKE '%backend_service.app%'").is_some());
    }
}
