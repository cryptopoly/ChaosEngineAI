//! Orphan-process cleanup at app launch.
//!
//! Sweeps any leftover ChaosEngineAI subprocess (Python sidecar +
//! llama.cpp children) whose parent died without tearing down its
//! subprocess tree — a 28 GB llama-server orphan otherwise stays
//! wedged until the user manually kills it.
//!
//! Only the app's own programs are stopped: engines the last sidecar started
//! (its lease names it, and they share its process group), and those that run
//! from the app's own folders and have lost their parent. A `llama-server`,
//! vLLM or MLX program the user runs is neither (BC-14).
//!
//! Three platform variants:
//! - **Unix** (Linux + macOS): walk `ps -axo pid,ppid,pgid,command`.
//! - **Windows**: a `Get-CimInstance Win32_Process` query (Windows
//!   PowerShell) by command-line substring or image name, then the program's
//!   folder, then `tasklist` checks parent liveness before `taskkill /F /T`
//!   removes the orphan tree. The sidecar's Job Object ends everything it
//!   started, wherever it was installed, so no lease is needed here.
//! - **Other** (BSDs, illumos, etc.): no-op.
//!
//! Extracted from `lib.rs` as part of the v0.8.0 refactor.

#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::process::Command;
#[cfg(unix)]
use std::{env, path::PathBuf, thread, time::Duration};

#[cfg(unix)]
use crate::runtime_folders::runtime_parents;

/// Folders only this app puts programs in: its data folder (`bin`, the engines' own environments) and the unpacked
/// runtime, also at its old place in the temp folder.
#[cfg(any(windows, test))]
const APP_FOLDERS: [&str; 2] = ["/.chaosengine/", "/chaosengine-embedded-runtime/"];

#[cfg(any(windows, test))]
fn in_app_folder(program: &str) -> bool {
    let program = program.replace('\\', "/");
    APP_FOLDERS.iter().any(|folder| program.contains(folder))
}

/// The same folders as full paths ending in "/", also as the system spells them (macOS: `/var` is `/private/var`).
#[cfg(unix)]
fn own_folders() -> Vec<String> {
    let data = env::var_os("HOME").map(|home| PathBuf::from(home).join(".chaosengine"));
    data.into_iter()
        .chain(runtime_parents())
        .filter(|folder| folder.is_absolute())
        .flat_map(|folder| [folder.canonicalize().ok(), Some(folder)])
        .flatten()
        .map(|folder| format!("{}/", folder.display()))
        .collect()
}

/// Engines by the name of their program.
#[cfg(unix)]
const ENGINE_PROGRAMS: [&str; 6] =
    ["llama-server", "llama-server-turbo", "llama-cli", "sd", "sd-cli", "tensorfold-native"];

/// Engines that run from a folder of their own in the data folder, by any program or script in there. A picture, clip
/// or song the backend was making works on with its model in memory (up to 27 GB for a clip) after a crash.
#[cfg(unix)]
const ENGINE_FOLDERS: [&str; 8] = [
    // The Splash server (Mac): its engine, a child process, holds the model's memory (B1469).
    "splash/",
    "tensorfold-native/",
    "tensorfold-venv/",
    "mtplx-venv/",
    "ltx2-venv/",
    "mflux-venv/",
    "music-venv/",
    "ace-music/",
];

/// Engines that are a Python module, by how its name starts: the backend and its workers (MLX, lip sync, upscaling),
/// vLLM, mlx-video, Splash.
#[cfg(unix)]
const ENGINE_MODULES: [&str; 4] = ["backend_service.", "vllm.entrypoints.cli.main", "mlx_video.", "server.server"];

#[cfg(unix)]
struct Row<'a> {
    pid: i32,
    ppid: i32,
    group: i32,
    command: &'a str,
}

#[cfg(unix)]
impl Row<'_> {
    /// Whether this is the backend or an engine that runs from the ``own`` folders or, with ``left_by_us``, from
    /// any folder.
    ///
    /// Only the program itself counts, or the module or script its Python runs. Paths among the arguments do not: an
    /// editor open on a log in the app's folder is not the app's. `ps` quotes nothing, so where a program ends is
    /// known only below the own folders, whose own path can hold a space ("Application Support"). Elsewhere it
    /// ends at the first space, and a program in a folder with a space in its name is left alone.
    fn is_ours(&self, own: &[String], left_by_us: bool) -> bool {
        let inside = below_own_folder(self.command, own);
        let (program, arguments) = split_word(inside.unwrap_or(self.command));
        let known_place = inside.is_some() || left_by_us;
        if !is_python(program) {
            return (known_place && ENGINE_PROGRAMS.contains(&file_name(program)))
                || inside.is_some_and(is_in_engine_folder)
                || (left_by_us && program.starts_with("VLLM::")); // vLLM renames its worker processes
        }
        match python_runs(arguments) {
            PythonRuns::Module(name) => known_place && ENGINE_MODULES.iter().any(|known| name.starts_with(known)),
            PythonRuns::Script(path) => match below_own_folder(path, own) {
                Some(script) => is_in_engine_folder(script) || is_backend_script(script),
                None => known_place && is_backend_script(path),
            },
            PythonRuns::Other => false,
        }
    }

    fn is_backend(&self) -> bool {
        let (program, arguments) = split_word(self.command);
        is_python(program) && matches!(python_runs(arguments), PythonRuns::Module("backend_service.app"))
    }
}

#[cfg(unix)]
enum PythonRuns<'a> {
    Module(&'a str),
    /// The script's path and what follows it.
    Script(&'a str),
    Other,
}

/// What a Python runs, from the arguments it was given.
#[cfg(unix)]
fn python_runs(arguments: &str) -> PythonRuns<'_> {
    let mut left = arguments;
    loop {
        let (word, rest) = split_word(left);
        match word {
            "-m" => return PythonRuns::Module(split_word(rest).0),
            "" | "-c" => return PythonRuns::Other,
            _ if word.starts_with('-') => left = rest,
            _ => return PythonRuns::Script(left),
        }
    }
}

#[cfg(unix)]
fn split_word(text: &str) -> (&str, &str) {
    text.split_once(' ').unwrap_or((text, ""))
}

#[cfg(unix)]
fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// `python`, `python3`, `python3.12`, or macOS's `Python.app/Contents/MacOS/Python`.
#[cfg(unix)]
fn is_python(program: &str) -> bool {
    let name = file_name(program);
    name.strip_prefix("python")
        .or_else(|| name.strip_prefix("Python"))
        .is_some_and(|version| version.chars().all(|c| c.is_ascii_digit() || c == '.'))
}

/// The rest of ``text`` when it starts with one of the ``own`` folders.
#[cfg(unix)]
fn below_own_folder<'a>(text: &'a str, own: &[String]) -> Option<&'a str> {
    own.iter().find_map(|folder| text.strip_prefix(folder.as_str()))
}

#[cfg(unix)]
fn is_in_engine_folder(below: &str) -> bool {
    ENGINE_FOLDERS.iter().any(|folder| below.starts_with(folder))
}

/// The workers that run in an engine's own Python are files of the backend.
#[cfg(unix)]
fn is_backend_script(path: &str) -> bool {
    split_word(path).0.contains("/backend_service/")
}

/// The pids to stop, from `ps` rows of `pid ppid pgid command`, and what each of them started. The children are
/// named one by one because an orphan that is not its group's leader cannot be stopped as a group: its backend led
/// the group and is gone.
///
/// `last_sidecar` is the pid in the lease of the sidecar this app started last. It leads a process group of its own
/// (`setsid`), so once it is gone an engine left in that group is one it started, whatever folder it runs from. Other
/// programs in the group are left alone.
#[cfg(unix)]
fn orphaned_pids(ps_output: &str, own: &[String], last_sidecar: Option<i32>) -> Vec<i32> {
    let rows: Vec<Row> = ps_output
        .lines()
        .filter_map(|line| {
            let (pid, rest) = line.trim().split_once(char::is_whitespace)?;
            let (ppid, rest) = rest.trim_start().split_once(char::is_whitespace)?;
            let (group, command) = rest.trim_start().split_once(char::is_whitespace)?;
            Some(Row {
                pid: pid.parse().ok()?,
                ppid: ppid.parse().ok()?,
                group: group.parse().ok()?,
                command: command.trim_start(),
            })
        })
        .collect();
    let left_by = last_sidecar.filter(|sidecar| !rows.iter().any(|row| row.pid == *sidecar));
    let mut pids: Vec<i32> = rows
        .iter()
        .filter(|row| {
            let sidecar = Some(row.pid) == last_sidecar && row.is_backend();
            (row.ppid == 1 && (sidecar || row.is_ours(own, false)))
                || (Some(row.group) == left_by && row.is_ours(own, true))
        })
        .map(|row| row.pid)
        .collect();
    let mut next = 0;
    while next < pids.len() {
        let parent = pids[next];
        for child in rows.iter().filter(|row| row.ppid == parent) {
            if !pids.contains(&child.pid) {
                pids.push(child.pid);
            }
        }
        next += 1;
    }
    pids
}

#[cfg(unix)]
pub fn cleanup_orphaned_backends(last_sidecar: Option<u32>) {
    // Covers both the Python sidecar AND its llama.cpp children — when
    // the sidecar crashes before tearing down its subprocess tree, the
    // llama-server processes (which can be 3-30 GB each for large
    // models) otherwise stay wedged until the user manually task-kills
    // them.
    let output = match Command::new("ps")
        .args(["-axo", "pid=,ppid=,pgid=,command="])
        .output()
    {
        Ok(output) => output,
        Err(_) => return,
    };

    let last_sidecar = last_sidecar.and_then(|pid| i32::try_from(pid).ok());
    let pids = orphaned_pids(&String::from_utf8_lossy(&output.stdout), &own_folders(), last_sidecar);
    for signal in [libc::SIGTERM, libc::SIGKILL] {
        for pid in &pids {
            unsafe {
                libc::killpg(*pid, signal);
                libc::kill(*pid, signal);
            }
        }
        if !pids.is_empty() {
            thread::sleep(Duration::from_millis(300));
        }
    }
}

#[cfg(windows)]
pub fn cleanup_orphaned_backends(_last_sidecar: Option<u32>) {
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
    // Of those, only programs in the app's own folders are the app's.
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

/// `(parent pid, pid, program path)` of every process matching the WQL `filter`, read through
/// `Get-CimInstance Win32_Process` (`wmic`, used before, is gone from current Windows 11). `None` when PowerShell
/// could not be run. The path is empty for a process this user may not look into.
#[cfg(windows)]
fn query_processes(filter: &str) -> Option<Vec<(u32, u32, String)>> {
    // The filter is one of our constants and holds only single quotes, so double quotes can wrap it.
    let script = format!(
        "Get-CimInstance -ClassName Win32_Process -Filter \"{filter}\" | \
         ForEach-Object {{ \"$($_.ParentProcessId),$($_.ProcessId),$($_.ExecutablePath)\" }}"
    );
    let output = Command::new(windows_powershell())
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .creation_flags(0x08000000) // CREATE_NO_WINDOW
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(parse_processes(&String::from_utf8_lossy(&output.stdout)))
}

/// Parse `ppid,pid,path` lines; anything else is skipped.
#[cfg(any(windows, test))]
fn parse_processes(stdout: &str) -> Vec<(u32, u32, String)> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut parts = line.trim().splitn(3, ',');
            let ppid = parts.next()?.trim().parse().ok()?;
            let pid = parts.next()?.trim().parse().ok()?;
            Some((ppid, pid, parts.next()?.trim().to_string()))
        })
        .collect()
}

#[cfg(windows)]
fn sweep_orphans_by_wmi_filter(filter: &str) {
    let Some(processes) = query_processes(filter) else {
        return;
    };
    for (ppid, pid, _) in processes.into_iter().filter(|(_, _, program)| in_app_folder(program)) {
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
pub fn cleanup_orphaned_backends(_last_sidecar: Option<u32>) {}

#[cfg(test)]
mod shared_tests {
    use super::*;

    #[test]
    fn processes_are_parsed_and_noise_is_skipped() {
        let parsed = parse_processes("12,34,C:\\a, b\\x.exe\r\n\r\nWARNING: x\r\n 5 , 6 ,\r\n7,\r\n");
        assert_eq!(parsed, vec![(12, 34, "C:\\a, b\\x.exe".to_string()), (5, 6, String::new())]);
    }

    #[test]
    fn only_the_apps_own_folders_count_as_its_own() {
        for own in [
            r"C:\Users\me\.chaosengine\bin\llama-server-turbo.exe",
            r"C:\Users\me\AppData\Local\ChaosEngineAI\chaosengine-embedded-runtime\windows-x86_64-1a2b3c4d\bin\llama-server.exe",
            r"C:\Users\me\AppData\Local\Temp\chaosengine-embedded-runtime\windows-x86_64-1a2b3c4d\python\home\python.exe",
            "/home/me/.chaosengine/bin/llama-cuda/llama-server",
        ] {
            assert!(in_app_folder(own), "{own}");
        }
        for other in [
            r"C:\llama.cpp\llama-server.exe",
            r"D:\tools\chaosengine\llama-server.exe",
            "/opt/homebrew/bin/llama-server",
            "",
        ] {
            assert!(!in_app_folder(other), "{other}");
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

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
        assert!(found[0].2.to_lowercase().ends_with(".exe"), "{}", found[0].2);
    }

    #[test]
    fn a_command_line_like_filter_runs() {
        // The sidecar filter itself must be valid WQL (PowerShell exits non-zero on a bad filter).
        assert!(query_processes("CommandLine LIKE '%backend_service.app%'").is_some());
    }
}

#[cfg(all(test, unix))]
mod unix_tests {
    use super::*;

    const RUNTIMES: &str = "/Users/me/Library/Application Support/ChaosEngineAI/chaosengine-embedded-runtime";
    const OLD_RUNTIMES: &str = "/var/folders/ab/T/chaosengine-embedded-runtime";

    fn found(ps: &str, last_sidecar: Option<i32>) -> Vec<i32> {
        let own = ["/Users/me/.chaosengine", "/home/me/.chaosengine", RUNTIMES, OLD_RUNTIMES];
        orphaned_pids(ps, &own.map(|folder| format!("{folder}/")), last_sidecar)
    }

    #[test]
    fn a_left_over_splash_server_is_found_with_its_engine() {
        let ps = "  501     1   490 /Users/me/.chaosengine/splash/1.8.1/python/bin/python3 -m server.server\n\
                  \x20 502   501   490 /Users/me/.chaosengine/splash/1.8.1/engine/splash serve-native\n\
                  \x20 503     1   503 /usr/libexec/splashboardd\n\nnoise\n";
        assert_eq!(found(ps, None), vec![501, 502]);
    }

    #[test]
    fn a_clip_left_running_by_a_crash_is_found_and_a_working_one_is_not() {
        let ps = "  601     1   590 /opt/python/Python /Users/me/.chaosengine/ltx2-venv/bin/ltx-2-mlx generate --distilled\n\
                  \x20 602   400   400 /opt/python/Python /Users/me/.chaosengine/mflux-venv/bin/mflux-generate\n\
                  \x20 400     7   400 /Applications/App/python -m uvicorn\n";
        assert_eq!(found(ps, None), vec![601]);
    }

    #[test]
    fn the_users_own_llama_server_is_left_alone() {
        // BC-14: a service or a nohup run has lost its parent too. The lease names a sidecar that is gone.
        let ps = "  701     1   701 /opt/homebrew/bin/llama-server -m /Users/me/.chaosengine/models/a.gguf --port 8080\n\
                  \x20 702     1   702 llama-server --log-file /Users/me/chaosengine-embedded-runtime/llama-server\n\
                  \x20 703     1   650 /usr/local/bin/llama-cli -m model.gguf\n\
                  \x20 704     1   704 /home/me/llama.cpp/build/bin/llama-server-turbo\n\
                  \x20 705     1   705 /home/me/src/.venv/bin/python -m backend_service.app --port 9000\n\
                  \x20 706     1   706 /usr/bin/gedit /home/me/.chaosengine/logs/llama-server-8080.log\n";
        assert_eq!(found(ps, None), Vec::<i32>::new());
        assert_eq!(found(ps, Some(600)), Vec::<i32>::new());
        assert_eq!(found(ps, Some(701)), Vec::<i32>::new()); // the sidecar's pid, used again since
    }

    #[test]
    fn programs_of_the_apps_own_folders_are_found_once_their_app_is_gone() {
        let runtime = format!("{RUNTIMES}/darwin-aarch64-1a2b3c4d");
        let old_place = format!("{OLD_RUNTIMES}/darwin-aarch64-5e6f7a8b");
        let ps = format!(
            "801 1 801 {runtime}/python/home/bin/python3 -m backend_service.app\n\
             802 801 801 {runtime}/bin/llama-server --model m.gguf\n\
             803 1 790 {old_place}/bin/llama-server --model m.gguf\n\
             804 1 791 /Users/me/.chaosengine/bin/llama-server-turbo --model m.gguf\n\
             805 300 805 {runtime}/python/home/bin/python3 -m backend_service.app\n\
             806 805 805 {runtime}/bin/llama-server --model m.gguf\n"
        );
        assert_eq!(found(&ps, None), vec![801, 803, 804, 802]);
    }

    #[test]
    fn what_a_dead_sidecar_started_is_found_in_any_folder() {
        // Its group is 900 and 900 is gone. A Linux desktop hands orphans to the user's systemd (77), not to pid 1.
        let ps = "  901     1   900 /opt/homebrew/bin/llama-server --model m.gguf\n\
                  \x20 902    77   900 /usr/local/bin/llama-server --model m.gguf\n\
                  \x20 903     1   900 /usr/bin/gedit /home/me/llama-server-8080.log\n\
                  \x20 904     1   904 /opt/homebrew/bin/llama-server --model mine.gguf\n";
        assert_eq!(found(ps, Some(900)), vec![901, 902]);
        assert_eq!(found(ps, None), Vec::<i32>::new());
    }

    #[test]
    fn a_sidecar_that_outlived_its_app_is_found_and_one_with_its_app_is_not() {
        let backend = "/Users/me/src/.venv/bin/python -m backend_service.app";
        let engine = "/opt/homebrew/bin/llama-server --model m.gguf";
        assert_eq!(found(&format!("950 1 950 {backend}\n951 950 950 {engine}\n"), Some(950)), vec![950, 951]);
        assert_eq!(found(&format!("950 300 950 {backend}\n951 950 950 {engine}\n"), Some(950)), Vec::<i32>::new());
    }

    #[test]
    fn a_program_that_only_opens_the_apps_files_is_left_alone() {
        // BC-14: without a parent, and in the dead sidecar's group.
        for command in [
            "/usr/bin/less /Users/me/.chaosengine/splash/1.8.1/engine/splash",
            "less /Users/me/.chaosengine/mflux-venv/bin/mflux-generate",
            "/usr/bin/vim -m /Users/me/.chaosengine/tensorfold-venv/bin/tensorfold",
            "/Applications/My Editor.app/Contents/MacOS/editor /Users/me/.chaosengine/bin/llama-server",
            "/usr/bin/gedit /home/me/.chaosengine/ltx2-venv/bin/ltx-2-mlx",
            "/usr/bin/tail -f /home/me/.chaosengine/logs/llama-server",
            "/usr/bin/python3 /home/me/bin/lint.py /home/me/.chaosengine/mtplx-venv/bin/mtplx",
            "/usr/bin/python3 -m pdb /home/me/.chaosengine/mtplx-venv/bin/mtplx",
            "/usr/bin/grep -r -m backend_service.app /home/me/src",
            "/opt/tool/python3 -c import_this -m backend_service.app",
            "/usr/bin/less /opt/llama.cpp/llama-server",
            "/home/me/.chaosengine/bin/ffmpeg -i /home/me/.chaosengine/splash/a.mp4 b.mp4",
        ] {
            assert_eq!(found(&format!("961 1 961 {command}\n"), None), Vec::<i32>::new(), "{command}");
            assert_eq!(found(&format!("961 1 960 {command}\n"), Some(960)), Vec::<i32>::new(), "{command}");
        }
    }

    #[test]
    fn every_engine_that_runs_from_the_apps_folders_is_found_without_a_lease() {
        let backend = format!("{RUNTIMES}/darwin-aarch64-1a2b3c4d/backend/backend_service");
        for command in [
            "/home/me/.chaosengine/tensorfold-native/1.4.7-linux-x86_64/bin/tensorfold-native serve /m --port 1".to_string(),
            "/Users/me/.chaosengine/tensorfold-venv/bin/python3.12 /Users/me/.chaosengine/tensorfold-venv/bin/tensorfold serve".into(),
            "/Users/me/.chaosengine/mtplx-venv/bin/python3.11 /Users/me/.chaosengine/mtplx-venv/bin/mtplx quickstart".into(),
            "/Library/Frameworks/Python.app/Contents/MacOS/Python /Users/me/.chaosengine/mtplx-venv/bin/mtplx start".into(),
            "/home/me/.chaosengine/vllm-venv/bin/python -m vllm.entrypoints.cli.main serve /m --port 1".into(),
            "/Users/me/.chaosengine/splash/1.9.0/python/bin/python3 -I /Users/me/.chaosengine/splash/1.9.0/install/launcher.py serve".into(),
            "/home/me/.chaosengine/ace-music/program/ace-music serve --port 1".into(),
            "/home/me/.chaosengine/bin/sd -M img_gen -o /tmp/a.png".into(),
            format!("{RUNTIMES}/darwin-aarch64-1a2b3c4d/python/home/bin/python3 -m backend_service.mlx_worker serve"),
            format!("/Users/me/.chaosengine/mflux-venv/bin/python -u {backend}/mflux_worker.py"),
            format!("/opt/homebrew/Python.app/Contents/MacOS/Python -I {backend}/video_upscale/seedvr2_worker.py"),
            "/Users/me/.chaosengine/voice-venv/bin/python /Users/me/src/app/backend_service/voice_worker.py".into(),
        ] {
            assert_eq!(found(&format!("971 1 970 {command}\n"), None), vec![971], "{command}");
        }
    }

    #[test]
    fn the_users_own_engines_and_scripts_are_left_alone() {
        for command in [
            "/home/me/venv/bin/python -m vllm.entrypoints.cli.main serve /m",
            "/home/me/venv/bin/python3 /home/me/venv/bin/vllm serve /m",
            "/Users/me/mlx/bin/python -m mlx_lm.server --model /Users/me/.chaosengine/models/m",
            "/opt/homebrew/bin/mtplx quickstart --model m",
            "/usr/local/bin/tensorfold-native serve /m",
            "/Users/me/src/.venv/bin/python -m backend_service.mlx_worker serve",
            "/Users/me/src/.venv/bin/python /Users/me/src/backend_service/voice_worker.py",
            "/Users/other/.chaosengine/bin/llama-server --model m.gguf",
            // The app's Python, running something of the user's.
            "/Users/me/.chaosengine/mflux-venv/bin/python /Users/me/try.py",
            "/Users/me/.chaosengine/mtplx-venv/bin/python -m mlx_lm.server --model m",
            "/Users/me/.chaosengine/vllm-venv/bin/python -m http.server",
        ] {
            assert_eq!(found(&format!("981 1 981 {command}\n"), None), Vec::<i32>::new(), "{command}");
            assert_eq!(found(&format!("981 1 981 {command}\n"), Some(980)), Vec::<i32>::new(), "{command}");
        }
    }

    #[test]
    fn what_a_dead_sidecar_started_from_a_source_checkout_is_found_by_its_group() {
        // 991's own child 993 goes with it; 995 is the user's, in a group of its own.
        let ps = "991 1 990 /Users/me/src/.venv/bin/python -m backend_service.mlx_worker serve\n\
                  992 1 990 /home/me/builds/tensorfold-native serve /m\n\
                  993 991 990 /bin/sh -c work\n\
                  994 1 990 VLLM::EngineCore\n\
                  995 1 995 /Users/me/src/.venv/bin/python -m backend_service.mlx_worker serve\n\
                  996 1 990 /Users/me/src/.venv/bin/python /Users/me/src/notes.py\n";
        assert_eq!(found(ps, Some(990)), vec![991, 992, 994, 993]);
        assert_eq!(found(ps, None), Vec::<i32>::new());
    }

    #[test]
    fn the_own_folders_are_whole_paths() {
        for folder in own_folders() {
            assert!(folder.starts_with('/') && folder.ends_with('/') && folder.len() > 10, "{folder}");
        }
    }
}
