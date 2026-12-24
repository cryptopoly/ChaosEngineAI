use serde::Serialize;
use std::{
    env, fs,
    fs::OpenOptions,
    path::Path,
    process::{Child, Command},
    sync::{Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use tauri::{AppHandle, Manager};

pub(crate) const DEFAULT_BACKEND_PORT: u16 = 8876;
pub(crate) const BACKEND_START_TIMEOUT: Duration = Duration::from_secs(12);
pub(crate) const BACKEND_POLL_INTERVAL: Duration = Duration::from_millis(200);

mod settings;
mod binaries;
mod closing;
mod dropped_files;
mod env_setup;
mod runtime;
mod runtime_folders;
use runtime::source_workspace_root;
mod probe;
use probe::port_responding;
mod lease;
mod restart;
use restart::{RestartState, RestartTracker};
mod window;
// FU-042: rust-i18n compile-time message catalogs for native menu /
// tray / updater strings.  The `i18n!()` macro walks
// `src-tauri/locales/*.yml` so the bundle is materialised once at
// binary start; runtime calls to `i18n::set_locale("zh-CN")` flip the
// active tag.  Wired through to the React layer via the Tauri command
// `set_app_locale` (added alongside the Settings → Language dropdown).
//
// NOTE: `rust_i18n::i18n!` MUST live at crate root — the macro emits
// `_rust_i18n_t` here and `t!()` resolves it via `crate::_rust_i18n_t`.
// Calling `i18n!()` inside the `i18n` submodule places the symbol in
// the wrong namespace and `t!()` then fails to resolve at compile time.
rust_i18n::i18n!("locales", fallback = "en");
mod i18n;

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendRuntimeInfo {
    api_base: String,
    api_token: Option<String>,
    port: u16,
    managed_by_tauri: bool,
    process_running: bool,
    started: bool,
    startup_error: Option<String>,
    workspace_root: Option<String>,
    python_executable: Option<String>,
    log_path: Option<String>,
    launcher_mode: String,
    /// Whether the shell will start the sidecar again after it died (B1410).
    restart_state: RestartState,
    /// Exit status and last error lines of the sidecar that died last.
    restart_reason: Option<String>,
    /// Exits counted towards the restart cap (those within the last minute).
    recent_exits: u32,
}

impl Default for BackendRuntimeInfo {
    fn default() -> Self {
        Self {
            api_base: format!("http://127.0.0.1:{DEFAULT_BACKEND_PORT}"),
            api_token: None,
            port: DEFAULT_BACKEND_PORT,
            managed_by_tauri: false,
            process_running: false,
            started: false,
            startup_error: None,
            workspace_root: None,
            python_executable: None,
            log_path: None,
            launcher_mode: "unknown".to_string(),
            restart_state: RestartState::Idle,
            restart_reason: None,
            recent_exits: 0,
        }
    }
}

#[derive(Default)]
struct ManagedBackend {
    info: BackendRuntimeInfo,
    child: Option<Child>,
    // True while `info.startup_error` holds only a note about a sidecar that is
    // still running (a slow start, a port fallback). A crash replaces the note
    // and a successful start clears it.
    startup_note_soft: bool,
    // Starts the sidecar again when it dies on its own (see restart.rs).
    restart: RestartTracker,
    // Set when the app is closing, so nothing starts a sidecar after its shutdown ran.
    exiting: bool,
}

#[derive(Default)]
struct BackendManager {
    inner: Mutex<ManagedBackend>,
}

#[tauri::command]
fn app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// Tauri runs a plain command on the window's thread and an async one off it. These can take seconds, or wait for
// one that does, so they are async: the window would freeze (BC-19).

#[tauri::command]
async fn backend_runtime_info(app: AppHandle) -> BackendRuntimeInfo {
    app.state::<BackendManager>().runtime_info()
}

/// Held by a Stop or Restart, also the automatic one, so a second waits for the first instead of starting a backend in
/// the middle of it.
static STOP_OR_RESTART: Mutex<()> = Mutex::new(());

#[tauri::command]
async fn stop_backend_sidecar(app: AppHandle) -> BackendRuntimeInfo {
    let _turn = STOP_OR_RESTART.lock().unwrap_or_else(PoisonError::into_inner);
    let state = app.state::<BackendManager>();
    state.shutdown();
    state.runtime_info()
}

#[tauri::command]
async fn restart_backend_sidecar(app: AppHandle) -> Result<BackendRuntimeInfo, String> {
    // A thread of its own, since the async runtime ends idle threads and the sidecar would die with the one that
    // forked it.
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    spawn_sidecar_thread(move || {
        let _ = sender.blocking_send(restart_backend(&app));
    });
    receiver.recv().await.ok_or_else(|| "The backend restart ended early.".to_string())
}

fn restart_backend(app: &AppHandle) -> BackendRuntimeInfo {
    let _turn = STOP_OR_RESTART.lock().unwrap_or_else(PoisonError::into_inner);
    let state = app.state::<BackendManager>();
    let port = {
        let mut inner = state.inner.lock().expect("backend lock poisoned");
        // The user asked for it: count automatic restarts from zero again.
        inner.restart.reset();
        inner.info.port
    };
    state.shutdown();
    // Wait for the OS to actually release the port before re-spawning.
    // A fixed sleep is unreliable on slow hardware — poll until the port
    // stops responding (or bail after 5 seconds).
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !port_responding(port) {
            break;
        }
        thread::sleep(Duration::from_millis(150));
    }
    state.bootstrap(app);
    state.runtime_info()
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct RebuildLlamaCppResult {
    ok: bool,
    exit_code: Option<i32>,
    output: String,
}

#[tauri::command]
async fn rebuild_llama_cpp() -> Result<RebuildLlamaCppResult, String> {
    tauri::async_runtime::spawn_blocking(run_llama_cpp_update).await.map_err(|error| error.to_string())
}

fn run_llama_cpp_update() -> RebuildLlamaCppResult {
    // Run scripts/update-llama-cpp.sh from the workspace root and return
    // stdout+stderr. Blocking: the frontend shows a "rebuilding..." state
    // until this returns. Typical wall time is 2-5 min.
    //
    // IMPORTANT: we spawn the build in its OWN process group via setsid()
    // so that if the user later kills the Tauri dev session (or the
    // ChaosEngineAI process dies), the running cmake build is NOT killed
    // by SIGTERM propagation. Tauri child processes normally inherit the
    // parent process group, and `./scripts/kill-dev.sh` / Ctrl-C would
    // tear the build down mid-compile and leave the binary outdated.
    let workspace_root = source_workspace_root();
    let script = workspace_root.join("scripts").join("update-llama-cpp.sh");
    if !script.exists() {
        return RebuildLlamaCppResult {
            ok: false,
            exit_code: None,
            output: format!("update script not found at {}", script.display()),
        };
    }
    let mut command = Command::new("bash");
    command
        .arg(script.as_os_str())
        .current_dir(&workspace_root);
    #[cfg(unix)]
    unsafe {
        command.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let output = command.output();
    match output {
        Ok(out) => {
            let mut combined = String::new();
            combined.push_str(&String::from_utf8_lossy(&out.stdout));
            if !out.stderr.is_empty() {
                combined.push_str("\n--- stderr ---\n");
                combined.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            RebuildLlamaCppResult {
                ok: out.status.success(),
                exit_code: out.status.code(),
                output: combined,
            }
        }
        Err(err) => RebuildLlamaCppResult {
            ok: false,
            exit_code: None,
            output: format!("failed to spawn update script: {err}"),
        },
    }
}

fn open_log_file(path: &Path) -> Option<std::fs::File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
}

fn read_log_tail(path: &Path) -> String {
    // Lossily: one byte that is not UTF-8 (a program's output in the system's code page) must not hide the rest.
    let payload = fs::read(path).unwrap_or_default();
    let payload = String::from_utf8_lossy(&payload);
    let mut lines = payload.lines().rev().take(30).collect::<Vec<_>>();
    lines.reverse();
    lines.join("\n")
}

// Orphan-process cleanup at app launch — see orphans.rs.
mod orphans;

// BackendManager impl — sidecar lifecycle (bootstrap / shutdown / probe).
mod backend;

// Windows-only Job Object orphan prevention.
// See windows_job.rs for the full explanation + safety notes.
#[cfg(windows)]
mod windows_job;

#[cfg(unix)]
static SIGNAL_RECEIVED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[tauri::command]
async fn pick_directory(app: AppHandle) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    let (tx, rx) = std::sync::mpsc::channel();
    app.dialog()
        .file()
        .set_title("Choose data directory")
        .pick_folder(move |path| {
            let result = path.and_then(|p| p.into_path().ok().map(|pb| pb.to_string_lossy().into_owned()));
            let _ = tx.send(result);
        });
    rx.recv().ok().flatten()
}

/// FU-042: flip the Tauri shell's active locale so native menu / tray /
/// updater dialog strings (compiled in via `rust_i18n!`) re-render in
/// the picked language.  Called by the React Settings → Language
/// dropdown via `@tauri-apps/api` `invoke("set_app_locale", { locale })`.
///
/// Idempotent + threadsafe.  Unknown locales fall back to the
/// compiled-in `en` baseline at lookup time so a typo doesn't blank
/// the menu — the underlying `rust-i18n` macro guarantees that.
///
/// Note: native menus that were *already built* before this call (the
/// app menu, tray menu) keep showing the previous language until they
/// are explicitly rebuilt.  That rebuild is a separate follow-up
/// (`window.menu().set_menu(...)`); this command is the first half of
/// the pair and is safe to ship on its own.
#[tauri::command]
fn set_app_locale(locale: String) -> Result<(), String> {
    let trimmed = locale.trim();
    if trimmed.is_empty() {
        return Err("locale must be a non-empty string".to_string());
    }
    i18n::set_locale(trimmed);
    Ok(())
}

/// Run `job` on a background thread, keeping that thread alive afterwards on
/// Linux.
///
/// Linux sends `PR_SET_PDEATHSIG` when the *thread* that forked the child
/// exits, not when the whole process does (prctl(2)). `BackendManager::bootstrap`
/// forks the sidecar from the thread it runs on, so letting that thread return
/// would SIGKILL the backend the moment it became ready and leave the window on
/// its loading screen. Parking the thread ties the sidecar to the life of the
/// app, which is what the death signal is for.
fn spawn_sidecar_thread(job: impl FnOnce() + Send + 'static) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        job();
        #[cfg(target_os = "linux")]
        loop {
            thread::park();
        }
    })
}

#[cfg(test)]
mod command_tests {
    use super::*;
    use std::future::Future;

    #[test]
    fn slow_commands_do_not_run_on_the_windows_thread() {
        fn assert_async<A, F: Future>(_command: fn(A) -> F) {}
        assert_async(backend_runtime_info);
        assert_async(stop_backend_sidecar);
        assert_async(restart_backend_sidecar);
        assert_async(|()| rebuild_llama_cpp());
    }

    #[test]
    fn the_llama_cpp_rebuild_answers_in_the_names_the_page_reads() {
        let result = RebuildLlamaCppResult { ok: false, exit_code: Some(2), output: "boom".into() };
        assert_eq!(
            serde_json::to_value(result).unwrap(),
            serde_json::json!({ "ok": false, "exitCode": 2, "output": "boom" })
        );
    }

    #[test]
    fn a_log_line_that_is_not_utf8_does_not_hide_the_crash_reason() {
        let path = env::temp_dir().join(format!("chaosengine-log-tail-test-{}.log", std::process::id()));
        fs::write(&path, b"caf\xe9 loaded\nRuntimeError: out of memory\n").unwrap();
        let tail = read_log_tail(&path);
        let _ = fs::remove_file(&path);
        assert_eq!(tail, "caf\u{fffd} loaded\nRuntimeError: out of memory");
    }
}

// Runs on every Unix so the plumbing stays compiled; only Linux has a death
// signal, so only there does the assertion mean anything.
#[cfg(all(test, unix))]
mod sidecar_thread_tests {
    use super::*;
    use std::os::unix::process::CommandExt;
    use std::sync::mpsc;

    #[test]
    fn a_child_with_a_death_signal_outlives_the_closure_that_forked_it() {
        let (sender, receiver) = mpsc::channel();
        spawn_sidecar_thread(move || {
            let mut command = Command::new("sleep");
            command.arg("30");
            unsafe {
                command.pre_exec(|| {
                    #[cfg(target_os = "linux")]
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    Ok(())
                });
            }
            sender.send(command.spawn().expect("spawn sleep")).expect("send child");
        });
        let mut child = receiver.recv().expect("child handle");
        thread::sleep(Duration::from_millis(300));
        let status = child.try_wait().expect("try_wait");
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            status.is_none(),
            "the child died with {status:?} once the thread that forked it finished its closure"
        );
    }
}

/// The window's own colours for the saved theme: its title bar, and the colour behind the page
/// until the page has loaded (`--app-bg` in src/styles/01-tokens.css). Dark leaves the title bar following the
/// system, as it always did.
fn apply_window_theme(window: &tauri::WebviewWindow, saved: settings::SavedTheme) {
    use settings::SavedTheme;
    let light = match saved {
        SavedTheme::Light => true,
        SavedTheme::Dark => false,
        SavedTheme::System => matches!(window.theme(), Ok(tauri::Theme::Light)),
    };
    if saved == SavedTheme::Light {
        let _ = window.set_theme(Some(tauri::Theme::Light));
    }
    let (red, green, blue) = if light { (0xf2, 0xf4, 0xf7) } else { (0x0f, 0x12, 0x15) };
    let _ = window.set_background_color(Some(tauri::window::Color(red, green, blue, 255)));
}

/// Linux: WebKitGTK ships with media capture off and refuses any permission
/// request nobody answers, so the voice microphone would never open. Turn
/// media streams on and allow microphone / camera requests from our own page.
/// macOS (wry grants WKWebView capture requests; TCC asks the user once) and
/// Windows (WebView2 shows its own prompt) need nothing here.
#[cfg(target_os = "linux")]
fn allow_microphone(app: &tauri::App) {
    use webkit2gtk::glib::prelude::*;
    use webkit2gtk::{PermissionRequestExt, SettingsExt, UserMediaPermissionRequest, WebViewExt};

    for window in app.webview_windows().values() {
        let _ = window.with_webview(|webview| {
            let view = webview.inner();
            if let Some(settings) = WebViewExt::settings(&view) {
                settings.set_enable_media_stream(true);
            }
            view.connect_permission_request(|_, request| {
                if request.is::<UserMediaPermissionRequest>() {
                    request.allow();
                    true
                } else {
                    false
                }
            });
        });
    }
}

pub fn run() {
    let builder = tauri::Builder::default();
    #[cfg(target_os = "macos")]
    let builder = builder.menu(closing::menu).on_menu_event(|app, event| {
        if event.id() == closing::QUIT {
            closing::requested(app);
        }
    });
    let app = builder
        // D0171: registered first, so a second launch hands over to this copy and exits
        // before it touches the backend, the lease or the runtime folder.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.webview_windows().values().next() {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .manage(dropped_files::DroppedFiles::default())
        .manage(closing::Closing::default())
        .on_window_event(dropped_files::remember)
        .setup(|app| {
            // FU-042: seed the rust-i18n active locale from the user's
            // persisted ``settings.locale`` *before* anything reads from
            // the catalog.  When unset, falls through to the compiled-in
            // ``en`` baseline.  Native menus / tray / updater dialogs
            // built downstream pick up this value automatically.
            if let Some(locale) = settings::saved_locale() {
                i18n::set_locale(&locale);
            }

            // Colour theme (D0269): colour the window before the page loads, so a light
            // window never opens dark. The page keeps it in step afterwards (useTheme.ts).
            apply_window_theme(&window::open(app)?, settings::saved_theme());

            // Register the manager in its default (not-yet-started) state
            // immediately so the frontend can query runtime_info without
            // racing the bootstrap. The frontend already renders a
            // "Connecting..." state when started=false.
            app.manage(BackendManager::default());

            #[cfg(target_os = "linux")]
            allow_microphone(app);

            // The Python sidecar serves /api/* — without it the desktop
            // app is dead. Always bootstrap on launch, regardless of the
            // `autoStartServer` setting (which controls whether the
            // OpenAI inference server *inside* the backend auto-starts,
            // not whether the backend process itself runs).
            //
            // Bootstrap runs on a background thread so the Tauri event
            // loop stays responsive — otherwise the window paints but
            // can't service events for up to ~15s (runtime extraction +
            // Python startup + port-wait), which macOS surfaces as the
            // spinning beachball and looks like a crash.
            //
            // The same thread then watches the sidecar and starts it again
            // when it dies on its own (B1410), so every restart forks from a
            // thread that lives as long as the app (see spawn_sidecar_thread).
            let bootstrap_handle = app.handle().clone();
            spawn_sidecar_thread(move || {
                let state = bootstrap_handle.state::<BackendManager>();
                state.bootstrap(&bootstrap_handle);
                state.watch(&bootstrap_handle);
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            app_version,
            backend_runtime_info,
            stop_backend_sidecar,
            restart_backend_sidecar,
            rebuild_llama_cpp,
            pick_directory,
            dropped_files::read_dropped_file,
            set_app_locale,
            closing::hold_close,
            closing::stay_open
        ])
        .build(tauri::generate_context!())
        .expect("error while running ChaosEngineAI");

    // Translate Unix terminal signals (Ctrl-C in `npm run tauri:dev`, SIGTERM
    // from a parent process, etc.) into a clean Tauri exit so the
    // RunEvent::Exit handler below fires and tears down the Python sidecar
    // process group. Without this the Tauri event loop dies on signal and
    // the spawned backend gets orphaned.
    #[cfg(unix)]
    {
        let signal_handle = app.handle().clone();
        std::thread::spawn(move || {
            extern "C" fn forward(_sig: libc::c_int) {
                // Re-raise default disposition is unsafe inside this handler;
                // we just set a flag via a self-pipe-less approach: write to
                // a global AtomicBool that the polling thread reads.
                SIGNAL_RECEIVED.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            unsafe {
                libc::signal(libc::SIGINT, forward as libc::sighandler_t);
                libc::signal(libc::SIGTERM, forward as libc::sighandler_t);
                libc::signal(libc::SIGHUP, forward as libc::sighandler_t);
            }
            loop {
                std::thread::sleep(std::time::Duration::from_millis(150));
                if SIGNAL_RECEIVED.load(std::sync::atomic::Ordering::SeqCst) {
                    signal_handle.exit(0);
                    break;
                }
            }
        });
    }

    app.run(|app_handle, event| {
        match event {
            tauri::RunEvent::WindowEvent {
                event: tauri::WindowEvent::CloseRequested { api, .. },
                ..
            } => {
                api.prevent_close();
                closing::requested(app_handle);
            }
            tauri::RunEvent::Exit => {
                app_handle.state::<BackendManager>().shutdown_on_exit();
            }
            _ => {}
        }
    });
}
