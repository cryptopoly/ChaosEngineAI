//! The app's window: what may load in it, and what the page is told about the files it saves.
//!
//! tauri.conf.json describes the window with `"create": false`, because these rules can only be given while it is made.

use serde::Serialize;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Mutex, PoisonError},
};
use tauri::{
    webview::{DownloadEvent, NewWindowResponse},
    App, Emitter, Url, WebviewWindow, WebviewWindowBuilder,
};

pub(crate) fn open(app: &App) -> tauri::Result<WebviewWindow> {
    let config = app.config();
    let dev = config.build.dev_url.clone().filter(|_| tauri::is_dev());
    let saves = Saves::default();
    WebviewWindowBuilder::from_config(app, &config.app.windows[0])?
        .on_navigation(move |url| is_own_address(url, dev.as_ref()))
        // A link opened with Cmd or the middle button asks for a window of its own.
        .on_new_window(|url, _| {
            if matches!(url.scheme(), "http" | "https" | "mailto" | "tel") {
                let _ = tauri_plugin_opener::open_url(url, None::<&str>);
            }
            NewWindowResponse::Deny
        })
        .on_download(move |webview, event| {
            if let Some(saved) = saves.hear(event) {
                let _ = webview.emit_to(webview.label(), "file-saved", saved);
            }
            true
        })
        .build()
}

/// Whether an address is the app's own. Any other page would take the app's place, in a window that has no Back button
/// (CHAT-03). The page opens links in the person's browser; this holds for whatever the page did not think of.
fn is_own_address(url: &Url, dev: Option<&Url>) -> bool {
    match url.scheme() {
        "tauri" => url.host_str() == Some("localhost"),
        "http" | "https" => {
            url.host_str() == Some("tauri.localhost") // the same pages on Windows
                || dev.is_some_and(|dev| dev.origin() == url.origin())
        }
        // The previews of the HTML Challenge are frames whose address is `about:srcdoc`.
        "about" => true,
        // A file the page made to save it. The address holds the one of the page.
        "blob" => Url::parse(url.path()).is_ok_and(|page| page.scheme() != "blob" && is_own_address(&page, dev)),
        _ => false,
    }
}

/// What the page hears when a file it saved is on the disk, or is not.
#[derive(Clone, Serialize, PartialEq, Debug)]
struct Saved {
    url: String,
    path: Option<PathBuf>,
    success: bool,
}

/// Where the files on their way go: macOS does not say it again when one is done.
#[derive(Default)]
struct Saves(Mutex<HashMap<String, PathBuf>>);

impl Saves {
    fn hear(&self, event: DownloadEvent<'_>) -> Option<Saved> {
        let mut going = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match event {
            DownloadEvent::Requested { url, destination } => {
                going.insert(url.into(), destination.clone());
                None
            }
            DownloadEvent::Finished { url, path, success } => {
                let url = String::from(url);
                let asked = going.remove(&url);
                Some(Saved { path: path.or(asked).filter(|_| success), url, success })
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn own(address: &str, dev: Option<&str>) -> bool {
        let dev = dev.map(|dev| Url::parse(dev).unwrap());
        is_own_address(&Url::parse(address).unwrap(), dev.as_ref())
    }

    #[test]
    fn only_the_apps_own_pages_load_in_its_window() {
        for address in [
            "tauri://localhost",
            "tauri://localhost/index.html?a#main-content",
            "http://tauri.localhost/",
            "https://tauri.localhost/assets/x",
            "about:blank",
            "about:srcdoc",
            "blob:tauri://localhost/1f2e",
            "blob:http://tauri.localhost/1f2e",
        ] {
            assert!(own(address, None), "{address}");
        }
        for address in [
            "https://example.com",
            "http://localhost:5174/",
            "http://127.0.0.1:8876/api/health",
            "https://tauri.localhost.example.com/",
            "https://tauri.localhost@example.com/",
            "tauri://example.com/",
            "blob:https://example.com/1f2e",
            "blob:null/1f2e",
            "data:text/html,hello",
            "file:///etc/hosts",
            "javascript:alert(1)",
            "mailto:me@example.com",
        ] {
            assert!(!own(address, None), "{address}");
        }
    }

    #[test]
    fn a_development_build_loads_its_dev_server_too_and_no_other_port() {
        let dev = Some("http://localhost:5174");
        assert!(own("http://localhost:5174/?tab=chat", dev));
        assert!(own("blob:http://localhost:5174/1f2e", dev));
        assert!(!own("http://localhost:8876/", dev));
        assert!(!own("https://localhost:5174/", dev));
        assert!(!own("https://example.com/", dev));
    }

    #[test]
    fn a_saved_file_is_told_with_its_path_and_a_failed_one_without() {
        let saves = Saves::default();
        let url = |name: &str| Url::parse(&format!("blob:tauri://localhost/{name}")).unwrap();
        for name in ["a", "b", "c"] {
            let mut destination = PathBuf::from(format!("/downloads/{name}.md"));
            assert_eq!(saves.hear(DownloadEvent::Requested { url: url(name), destination: &mut destination }), None);
        }
        let told = |name: &str, path: Option<&str>, success: bool| {
            saves.hear(DownloadEvent::Finished { url: url(name), path: path.map(PathBuf::from), success }).unwrap()
        };
        let saved = |name: &str, path: Option<&str>, success: bool| {
            Saved { url: url(name).into(), path: path.map(PathBuf::from), success }
        };
        assert_eq!(told("b", None, true), saved("b", Some("/downloads/b.md"), true)); // macOS
        assert_eq!(told("a", Some("/other/a.md"), true), saved("a", Some("/other/a.md"), true)); // Windows and Linux
        assert_eq!(told("c", None, false), saved("c", None, false));
    }
}
