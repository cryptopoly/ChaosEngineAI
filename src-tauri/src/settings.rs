//! Desktop settings + port selection.
//!
//! Reads the settings JSON the backend writes (`~/.chaosengine/settings.json`,
//! or in the data folder `.location.json` points at) and resolves
//! the backend port + bind host from the values stored there. The
//! `select_backend_port` helper falls back to an OS-assigned port when
//! the preferred one is busy so users get a deterministic startup
//! even on machines where another service has claimed 8876.
//!
//! Extracted from `lib.rs` as part of the v0.8.0 refactor.

use std::env;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedDesktopSettings {
    pub preferred_server_port: Option<u16>,
    pub allow_remote_connections: Option<bool>,
    // Redirects HuggingFace cache to a user-chosen drive. We read it here
    // so we can set HF_HOME on the backend child BEFORE huggingface_hub
    // is first imported — setting it post-import is a no-op.
    pub hf_cache_path: Option<String>,
    // FU-042 i18n: persisted UI locale.  Read on backend startup so we
    // can flip `rust_i18n::set_locale(...)` BEFORE the Tauri menu /
    // tray / updater dialogs are built — otherwise the first paint
    // shows English chrome even on a `ja` / `zh-CN` machine.  The
    // sentinel `"system"` means "auto-detect at runtime via
    // tauri-plugin-os".
    pub locale: Option<String>,
    // Colour theme (D0269): "system", "dark" or "light". Read at startup so the window is
    // coloured before the page loads.
    pub theme: Option<String>,
    // `auto_start_server` was previously read here to gate Python sidecar
    // bootstrap. The sidecar now always starts (it's required for /api/*),
    // and that toggle only controls the inference engine inside the backend.
}

// USERPROFILE on Windows, HOME elsewhere: what the backend's `Path.home()` reads.
fn home_dir() -> Option<PathBuf> {
    env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(PathBuf::from)
}

fn expand_home(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    match raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        Some(rest) => home.join(rest),
        None => PathBuf::from(raw),
    }
}

// What makes a folder the app's data folder: `is_data_folder` in backend_service/helpers/data_folder.py.
const DATA_FOLDER_FILES: [&str; 8] = [
    "settings.json",
    "benchmark-history.json",
    "chat-sessions.json",
    "workspaces.json",
    "licence-gate.json",
    "licence-gate-audit.jsonl",
    "library_cache.json",
    ".chaosengine-moved-from.json",
];

// Mirrors `DataLocation` in backend_service/helpers/settings.py: a chosen folder that is gone or empty (a drive that is
// not connected) is not followed, or the shell and the backend would read different settings.
fn settings_path_in(home: &Path) -> PathBuf {
    let bootstrap = home.join(".chaosengine");
    let moved = fs::read_to_string(bootstrap.join(".location.json"))
        .ok()
        .and_then(|payload| serde_json::from_str::<serde_json::Value>(&payload).ok())
        .and_then(|value| value.get("dataDirectory")?.as_str().map(str::to_owned))
        .filter(|raw| !raw.trim().is_empty())
        .map(|raw| expand_home(&raw, home))
        .filter(|folder| DATA_FOLDER_FILES.iter().any(|name| folder.join(name).is_file()));
    moved.unwrap_or(bootstrap).join("settings.json")
}

pub fn settings_path() -> Option<PathBuf> {
    home_dir().map(|home| settings_path_in(&home))
}

pub fn saved_backend_port() -> Option<u16> {
    let path = settings_path()?;
    let payload = fs::read_to_string(path).ok()?;
    let settings: SavedDesktopSettings = serde_json::from_str(&payload).ok()?;
    settings
        .preferred_server_port
        .filter(|port| (1024..=65535).contains(port))
}

pub fn saved_allow_remote_connections() -> Option<bool> {
    let path = settings_path()?;
    let payload = fs::read_to_string(path).ok()?;
    let settings: SavedDesktopSettings = serde_json::from_str(&payload).ok()?;
    settings.allow_remote_connections
}

/// FU-042: read the user-persisted UI locale from `settings.json`.
/// Returns `None` when the file is missing, the `locale` key is absent,
/// or the value is the sentinel `"system"` (= auto-detect at runtime).
/// The Tauri shell uses this to seed `rust_i18n::set_locale(...)` before
/// any native menu is built.
pub fn saved_locale() -> Option<String> {
    let path = settings_path()?;
    let payload = fs::read_to_string(path).ok()?;
    let settings: SavedDesktopSettings = serde_json::from_str(&payload).ok()?;
    let raw = settings.locale?.trim().to_string();
    if raw.is_empty() || raw.eq_ignore_ascii_case("system") {
        return None;
    }
    Some(raw)
}

/// The window's theme for a saved `theme` setting. Only "light" and "system" change anything:
/// a missing, unknown or "dark" value is the dark theme every install had before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SavedTheme {
    Dark,
    Light,
    System,
}

fn parse_theme(raw: Option<&str>) -> SavedTheme {
    match raw.map(str::trim) {
        Some("light") => SavedTheme::Light,
        Some("system") => SavedTheme::System,
        _ => SavedTheme::Dark,
    }
}

/// Colour theme (D0269) from `settings.json`; dark when the file or the key is missing.
pub fn saved_theme() -> SavedTheme {
    let saved = settings_path()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|payload| serde_json::from_str::<SavedDesktopSettings>(&payload).ok())
        .and_then(|settings| settings.theme);
    parse_theme(saved.as_deref())
}

// Read the user-configured HuggingFace cache path from settings.json.
// Returns None when the setting is missing / empty (falls through to HF's
// platform default). Expands `~` to the user profile so the value is
// directly usable as HF_HOME by Rust/Python consumers that don't call
// expanduser themselves (e.g. huggingface_hub internals).
pub fn saved_hf_cache_path() -> Option<String> {
    let path = settings_path()?;
    let payload = fs::read_to_string(path).ok()?;
    let settings: SavedDesktopSettings = serde_json::from_str(&payload).ok()?;
    let raw = settings.hf_cache_path?.trim().to_string();
    if raw.is_empty() {
        return None;
    }
    match home_dir() {
        Some(home) => Some(expand_home(&raw, &home).to_string_lossy().into_owned()),
        None => Some(raw),
    }
}

pub fn selected_bind_host(allow_remote_connections: bool) -> &'static str {
    if allow_remote_connections {
        "0.0.0.0"
    } else {
        "127.0.0.1"
    }
}

/// Try to bind the preferred port; fall back to an OS-assigned port if busy.
/// Returns `(port, warning)` — `warning` is set when the preferred port was
/// unavailable so the caller can surface it to the user.
pub fn select_backend_port(preferred: u16, allow_remote_connections: bool) -> (u16, Option<String>) {
    let bind_host = selected_bind_host(allow_remote_connections);
    if TcpListener::bind((bind_host, preferred)).is_ok() {
        return (preferred, None);
    }
    match TcpListener::bind((bind_host, 0)) {
        Ok(listener) => {
            if let Ok(addr) = listener.local_addr() {
                let alt = addr.port();
                (alt, Some(format!(
                    "Port {preferred} is in use. Using port {alt} instead."
                )))
            } else {
                (preferred, Some(format!(
                    "Port {preferred} is in use and no alternative could be determined."
                )))
            }
        }
        Err(_) => (preferred, Some(format!(
            "Port {preferred} is in use and no alternative port could be allocated."
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(label: &str) -> PathBuf {
        let home = env::temp_dir().join(format!("ce-settings-{label}-{}", std::process::id()));
        fs::create_dir_all(home.join(".chaosengine")).unwrap();
        home
    }

    #[test]
    fn settings_live_in_the_profile_folder_the_backend_writes() {
        let home = temp_home("default");
        assert_eq!(settings_path_in(&home), home.join(".chaosengine").join("settings.json"));
        let _ = fs::remove_dir_all(home);
    }

    #[test]
    fn only_light_and_system_leave_the_dark_theme() {
        assert_eq!(parse_theme(None), SavedTheme::Dark);
        assert_eq!(parse_theme(Some("dark")), SavedTheme::Dark);
        assert_eq!(parse_theme(Some("sepia")), SavedTheme::Dark);
        assert_eq!(parse_theme(Some("light")), SavedTheme::Light);
        assert_eq!(parse_theme(Some(" system ")), SavedTheme::System);
    }

    #[test]
    fn a_moved_data_folder_is_followed() {
        let home = temp_home("moved");
        fs::write(home.join(".chaosengine").join(".location.json"), r#"{"dataDirectory": "~/data"}"#).unwrap();
        assert_eq!(settings_path_in(&home), home.join(".chaosengine").join("settings.json")); // not there
        fs::create_dir_all(home.join("data")).unwrap();
        assert_eq!(settings_path_in(&home), home.join(".chaosengine").join("settings.json")); // nothing of the app in it
        fs::write(home.join("data").join("chat-sessions.json"), "[]").unwrap();
        assert_eq!(settings_path_in(&home), home.join("data").join("settings.json"));
        let _ = fs::remove_dir_all(home);
    }
}
