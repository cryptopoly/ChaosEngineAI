//! Starting the backend sidecar again after it dies on its own (B1410).
//!
//! A sidecar this app spawned that exits after it has served requests (killed,
//! crashed, out of memory) is started again `RESTART_GRACE` after the exit. Once
//! it has died `MAX_EXITS` times within `RESTART_WINDOW` the app stops trying, and
//! the window offers a Restart button with the reason. A sidecar the user
//! stopped, one stopped because the app is closing, one that never answered (the
//! launch screen reports that) and a backend this app only attached to are never
//! started again from here.

use std::fmt::Display;
use std::time::{Duration, Instant};

use serde::Serialize;

/// How long a sidecar stays down before it is started again.
pub(crate) const RESTART_GRACE: Duration = Duration::from_secs(2);
/// Exits older than this no longer count towards the cap.
pub(crate) const RESTART_WINDOW: Duration = Duration::from_secs(60);
/// The exit that brings the count within the window to this many is not followed by a restart.
pub(crate) const MAX_EXITS: usize = 3;
/// How often the shell looks at the sidecar.
pub(crate) const WATCH_INTERVAL: Duration = Duration::from_millis(500);

/// What the shell does about the sidecar, as the window sees it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum RestartState {
    /// Nothing to do: the sidecar is up, stopped by the user, or not ours.
    #[default]
    Idle,
    /// It exited and will be started again once `RESTART_GRACE` has passed.
    Scheduled,
    /// It is being started again.
    Restarting,
    /// It died too often (or could not be started again); only the user restarts it now.
    GaveUp,
}

/// What follows an exit, given how many exits (this one included) fall within `RESTART_WINDOW`.
pub(crate) fn decide(exits_in_window: usize) -> RestartState {
    if exits_in_window >= MAX_EXITS {
        RestartState::GaveUp
    } else {
        RestartState::Scheduled
    }
}

#[derive(Debug, Default)]
pub(crate) struct RestartTracker {
    /// True once the current run of the sidecar has answered; a user's Stop or the app's exit clears it.
    armed: bool,
    exits: Vec<Instant>,
    /// When the current sidecar's exit was first seen; `None` while it runs.
    exited_at: Option<Instant>,
    state: RestartState,
    reason: Option<String>,
}

impl RestartTracker {
    /// True once the current sidecar has answered, until it is stopped on purpose.
    pub(crate) fn has_served(&self) -> bool {
        self.armed
    }

    pub(crate) fn state(&self) -> RestartState {
        self.state
    }

    pub(crate) fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    pub(crate) fn recent_exits(&self, now: Instant) -> usize {
        self.exits.iter().filter(|at| now.duration_since(**at) < RESTART_WINDOW).count()
    }

    /// True once the current sidecar's exit has been recorded.
    pub(crate) fn exit_noted(&self) -> bool {
        self.exited_at.is_some()
    }

    /// The sidecar answers. Earlier exits stay counted, so a sidecar that dies
    /// again soon after each restart still reaches the cap.
    pub(crate) fn on_served(&mut self) {
        self.armed = true;
        self.state = RestartState::Idle;
        self.reason = None;
        self.exited_at = None;
    }

    /// The sidecar has exited; recorded once per sidecar. Returns the resulting state.
    pub(crate) fn on_exit(&mut self, now: Instant, reason: String) -> RestartState {
        if self.exited_at.is_some() {
            return self.state;
        }
        self.exited_at = Some(now);
        if !self.armed {
            return self.state;
        }
        self.exits.retain(|at| now.duration_since(*at) < RESTART_WINDOW);
        self.exits.push(now);
        self.reason = Some(reason);
        self.state = decide(self.exits.len());
        self.state
    }

    /// True when a restart is scheduled and the sidecar has been down for `RESTART_GRACE`.
    pub(crate) fn due(&self, now: Instant) -> bool {
        self.state == RestartState::Scheduled
            && self.exited_at.is_some_and(|at| now.duration_since(at) >= RESTART_GRACE)
    }

    /// A restart begins: the next exit seen belongs to the new sidecar.
    pub(crate) fn begin_restart(&mut self) {
        self.state = RestartState::Restarting;
        self.exited_at = None;
    }

    /// A restart could not start a sidecar at all.
    pub(crate) fn give_up(&mut self, reason: Option<String>) {
        self.state = RestartState::GaveUp;
        if reason.is_some() {
            self.reason = reason;
        }
    }

    /// The user stopped the backend, or the app is closing: never start it again from here.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
        self.state = RestartState::Idle;
        self.exited_at = None;
        self.reason = None;
    }

    /// The user pressed Restart: start counting again.
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Words that mark a log line as an error rather than routine output.
const ERROR_MARKERS: &[&str] = &[
    "Traceback",
    "Error",
    "Exception",
    "Fatal",
    "FATAL",
    "CRITICAL",
    "Killed",
    "Segmentation fault",
    "out of memory",
];

/// Why the sidecar stopped, for the window: its exit status and the last error
/// lines of its log. Access-log lines are skipped: a killed backend's log ends
/// with requests, which say nothing about why it stopped.
pub(crate) fn exit_reason(status: impl Display, log_tail: &str) -> String {
    let errors: Vec<&str> = log_tail
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.contains("HTTP/1."))
        .filter(|line| ERROR_MARKERS.iter().any(|marker| line.contains(marker)))
        .collect();
    let mut reason = status.to_string();
    for line in &errors[errors.len().saturating_sub(3)..] {
        reason.push('\n');
        reason.push_str(&line.chars().take(300).collect::<String>());
    }
    reason
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served() -> RestartTracker {
        let mut tracker = RestartTracker::default();
        tracker.on_served();
        tracker
    }

    /// Kill the running sidecar at `at`, then start it again and see it answer.
    fn die_and_come_back(tracker: &mut RestartTracker, at: Instant) -> RestartState {
        let state = tracker.on_exit(at, "exit code: 1".to_string());
        if state == RestartState::Scheduled {
            tracker.begin_restart();
            tracker.on_served();
        }
        state
    }

    #[test]
    fn decide_restarts_until_the_cap() {
        assert_eq!(decide(1), RestartState::Scheduled);
        assert_eq!(decide(MAX_EXITS - 1), RestartState::Scheduled);
        assert_eq!(decide(MAX_EXITS), RestartState::GaveUp);
        assert_eq!(decide(MAX_EXITS + 5), RestartState::GaveUp);
    }

    #[test]
    fn a_served_sidecar_that_exits_is_restarted_after_the_grace_period() {
        let mut tracker = served();
        let at = Instant::now();
        assert_eq!(tracker.on_exit(at, "exit code: 1".to_string()), RestartState::Scheduled);
        assert!(!tracker.due(at));
        assert!(!tracker.due(at + RESTART_GRACE - Duration::from_millis(1)));
        assert!(tracker.due(at + RESTART_GRACE));
        assert_eq!(tracker.reason(), Some("exit code: 1"));
        tracker.begin_restart();
        assert_eq!(tracker.state(), RestartState::Restarting);
        assert!(!tracker.due(at + RESTART_GRACE * 2));
        tracker.on_served();
        assert_eq!(tracker.state(), RestartState::Idle);
        assert_eq!(tracker.reason(), None);
    }

    #[test]
    fn three_quick_deaths_stop_the_restarts() {
        let mut tracker = served();
        let start = Instant::now();
        assert_eq!(die_and_come_back(&mut tracker, start), RestartState::Scheduled);
        assert_eq!(die_and_come_back(&mut tracker, start + Duration::from_secs(10)), RestartState::Scheduled);
        assert_eq!(die_and_come_back(&mut tracker, start + Duration::from_secs(20)), RestartState::GaveUp);
        assert!(!tracker.due(start + Duration::from_secs(30)));
        assert_eq!(tracker.recent_exits(start + Duration::from_secs(20)), 3);
    }

    #[test]
    fn deaths_spread_over_more_than_a_minute_keep_being_restarted() {
        let mut tracker = served();
        let start = Instant::now();
        for minute in 0..5u64 {
            let at = start + Duration::from_secs(minute * 40);
            assert_eq!(die_and_come_back(&mut tracker, at), RestartState::Scheduled, "death at {}s", minute * 40);
        }
    }

    #[test]
    fn an_exit_is_counted_once_however_often_it_is_seen() {
        let mut tracker = served();
        let at = Instant::now();
        tracker.on_exit(at, "first".to_string());
        tracker.on_exit(at + Duration::from_secs(1), "second".to_string());
        tracker.on_exit(at + Duration::from_secs(2), "third".to_string());
        assert_eq!(tracker.recent_exits(at + Duration::from_secs(2)), 1);
        assert_eq!(tracker.reason(), Some("first"));
        assert!(tracker.due(at + RESTART_GRACE));
    }

    #[test]
    fn a_sidecar_that_never_answered_is_left_to_the_launch_screen() {
        let mut tracker = RestartTracker::default();
        let at = Instant::now();
        assert_eq!(tracker.on_exit(at, "exit code: 1".to_string()), RestartState::Idle);
        assert!(!tracker.due(at + RESTART_GRACE));
        assert_eq!(tracker.recent_exits(at), 0);
    }

    #[test]
    fn a_stopped_backend_is_never_restarted() {
        let mut tracker = served();
        tracker.disarm();
        let at = Instant::now();
        assert_eq!(tracker.on_exit(at, "exit code: 1".to_string()), RestartState::Idle);
        assert!(!tracker.due(at + RESTART_GRACE));
    }

    #[test]
    fn a_restart_that_starts_nothing_gives_up_with_its_reason() {
        let mut tracker = served();
        let at = Instant::now();
        tracker.on_exit(at, "exit code: 1".to_string());
        tracker.begin_restart();
        tracker.give_up(Some("Failed to start the backend sidecar: denied".to_string()));
        assert_eq!(tracker.state(), RestartState::GaveUp);
        assert_eq!(tracker.reason(), Some("Failed to start the backend sidecar: denied"));
    }

    #[test]
    fn the_users_restart_starts_the_count_again() {
        let mut tracker = served();
        let start = Instant::now();
        for second in [0u64, 5, 10] {
            die_and_come_back(&mut tracker, start + Duration::from_secs(second));
        }
        assert_eq!(tracker.state(), RestartState::GaveUp);
        tracker.reset();
        tracker.on_served();
        assert_eq!(die_and_come_back(&mut tracker, start + Duration::from_secs(15)), RestartState::Scheduled);
    }

    #[test]
    fn exit_reason_keeps_the_last_error_lines_and_drops_requests() {
        let tail = "INFO:     Started server process\n\
                    INFO:     127.0.0.1:5000 - \"GET /api/diagnostics/errors HTTP/1.1\" 200 OK\n\
                    Traceback (most recent call last):\n\
                    \x20 File \"x.py\", line 1\n\
                    RuntimeError: one\n\
                    MemoryError: Unable to allocate 12.0 GiB\n";
        let reason = exit_reason("exit code: 1", tail);
        assert_eq!(
            reason,
            "exit code: 1\nTraceback (most recent call last):\nRuntimeError: one\nMemoryError: Unable to allocate 12.0 GiB"
        );
        assert_eq!(exit_reason("exit code: 1", "INFO: \"GET /api/health HTTP/1.1\" 200 OK"), "exit code: 1");
        assert_eq!(exit_reason("exit code: 1", ""), "exit code: 1");
    }
}
