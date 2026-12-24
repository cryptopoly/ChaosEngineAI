//! Closing the window and quitting while work is running (D0319).
//!
//! The page asks, with the same list as before a restart of the backend: it knows the running work and speaks the
//! person's language. The shell only passes the press on and sees to it that nothing keeps the window open: with no work
//! possible the app closes at once, with no word from the page it closes after `PAGE_ANSWERS_WITHIN`, and a second press
//! closes it whatever the page does.

use std::{
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::BackendManager;

/// The page's own wait for the list of running work, LIST_WITHIN_MS in restartConfirm.ts, must stay below this.
const PAGE_ANSWERS_WITHIN: Duration = Duration::from_secs(2);
/// A double click on the close button and the repeats of a held key are one press.
const SAME_PRESS: Duration = Duration::from_secs(1);

#[derive(Default)]
pub(crate) struct Closing(Mutex<Presses>);

#[derive(Default)]
struct Presses {
    /// The page was told and the person has not chosen to stay.
    open: bool,
    /// The question is on the screen.
    asking: bool,
    turn: u64,
    last: Option<Instant>,
}

#[derive(Debug, PartialEq)]
enum Press {
    Ask(u64),
    Same,
    Close,
}

impl Presses {
    fn press(&mut self, now: Instant) -> Press {
        let same = self.last.is_some_and(|last| now.duration_since(last) < SAME_PRESS);
        self.last = Some(now);
        if self.open {
            return if same { Press::Same } else { Press::Close };
        }
        self.open = true;
        self.asking = false;
        self.turn += 1;
        Press::Ask(self.turn)
    }

    fn unanswered(&self, turn: u64) -> bool {
        self.open && !self.asking && self.turn == turn
    }
}

impl Closing {
    fn presses(&self) -> MutexGuard<'_, Presses> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The close button, Alt+F4, Cmd+W or Quit.
pub(crate) fn requested(app: &AppHandle) {
    let turn = match app.state::<Closing>().presses().press(Instant::now()) {
        Press::Same => return,
        Press::Close => return app.exit(0),
        Press::Ask(turn) => turn,
    };
    if !app.state::<BackendManager>().may_be_working() || app.emit("close-asked", ()).is_err() {
        return app.exit(0);
    }
    let app = app.clone();
    thread::spawn(move || {
        thread::sleep(PAGE_ANSWERS_WITHIN);
        if app.state::<Closing>().presses().unanswered(turn) {
            app.exit(0);
        }
    });
}

/// The page has the question on the screen: bring the window up, since Quit also works while it is minimised.
#[tauri::command]
pub(crate) fn hold_close(app: AppHandle, closing: State<'_, Closing>) {
    closing.presses().asking = true;
    if let Some(window) = app.webview_windows().values().next() {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

/// The person stays: the next press asks again.
#[tauri::command]
pub(crate) fn stay_open(closing: State<'_, Closing>) {
    closing.presses().open = false;
}

/// The menu macOS gives every app, with a Quit that comes here first. The system's own Quit item ends the app without
/// a word to it.
#[cfg(target_os = "macos")]
pub(crate) fn menu(app: &AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    use tauri::menu::{Menu, MenuItem, MenuItemKind};
    let menu = Menu::default(app)?;
    if let Some(MenuItemKind::Submenu(own)) = menu.items()?.first() {
        if let Some(MenuItemKind::Predefined(quit)) = own.items()?.last() {
            let asking = MenuItem::with_id(app, QUIT, quit.text()?, true, Some("Cmd+Q"))?;
            own.remove(quit)?;
            own.append(&asking)?;
        }
    }
    Ok(menu)
}

#[cfg(target_os = "macos")]
pub(crate) const QUIT: &str = "quit-asking";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_press_asks_and_a_second_one_closes() {
        let mut presses = Presses::default();
        let at = Instant::now();
        assert_eq!(presses.press(at), Press::Ask(1));
        assert_eq!(presses.press(at + SAME_PRESS), Press::Close);
    }

    #[test]
    fn a_double_click_or_a_held_key_is_one_press() {
        let mut presses = Presses::default();
        let at = Instant::now();
        assert_eq!(presses.press(at), Press::Ask(1));
        for repeat in 1..=30 {
            assert_eq!(presses.press(at + Duration::from_millis(100) * repeat), Press::Same);
        }
        assert_eq!(presses.press(at + Duration::from_secs(3) + SAME_PRESS), Press::Close);
    }

    #[test]
    fn a_page_that_says_nothing_does_not_keep_the_window_open() {
        assert!(PAGE_ANSWERS_WITHIN <= Duration::from_secs(2));
        let mut presses = Presses::default();
        presses.press(Instant::now());
        assert!(presses.unanswered(1));
        presses.asking = true;
        assert!(!presses.unanswered(1));
    }

    #[test]
    fn who_stays_is_asked_again_and_the_wait_of_the_press_before_ends_nothing() {
        let mut presses = Presses::default();
        let at = Instant::now();
        presses.press(at);
        presses.asking = true;
        presses.open = false;
        assert!(!presses.unanswered(1));
        assert_eq!(presses.press(at + Duration::from_millis(10)), Press::Ask(2));
        assert!(!presses.unanswered(1));
        assert!(presses.unanswered(2));
    }
}
