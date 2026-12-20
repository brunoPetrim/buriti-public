//! One retry without the vision/audio projector (round a25).
//!
//! `llama-server` started with `--mmproj <file>` can refuse to start because of the projector (a file the installed llama.cpp cannot read, not enough
//! memory for it). The chat of the model would work without it, so the engine starts the model ONCE more without the projector and tells the user
//! that pictures and sound are off for this session. Pure decisions here (tested); the engine only asks them.

use std::sync::Mutex;

use crate::errcode::coded;

/// Planted bugs (tests only, `BURITI_PLANT_A25_MMPROJ=<n>`): 1 = never retry, 2 = retry again after a retry (no limit), 3 = the retry still passes the
/// projector, 4 = a run that became ready and crashed later is retried too.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A25_MMPROJ").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Planted bugs of the glue (tests only, `BURITI_PLANT_A26_MMPROJ=<n>`): 1 = `status()` never retries, 2 = the retry sets no note, 3 = the note
/// stays after the retry itself exits, 4 = the retry flag is not consumed by `start()`, 5 = `status()` forgets that the process was ready,
/// 6 = the note is lost while llama.cpp serves as the fall back.
pub fn plant26(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A26_MMPROJ").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// The note is process-wide: the tests that set or read it take turns.
#[cfg(test)]
pub(crate) static TEST_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Retry now? Only when the process exited BEFORE it ever answered `/health`, it had a projector, and this start was not already the retry.
pub fn should_retry(had_projector: bool, was_retry: bool, ever_ready: bool) -> bool {
    if plant(1) {
        return false;
    }
    had_projector && (!was_retry || plant(2)) && (!ever_ready || plant(4))
}

/// Does this start leave the projector out? (`skip` is the retry flag; the plant keeps it in.)
pub fn leave_projector_out(skip: bool) -> bool {
    skip && !plant(3)
}

/// The text shown (coded, so the page translates it by `err_mmproj_retry`).
pub fn notice() -> String {
    coded("err_mmproj_retry", &[], NOTICE_EN)
}

pub const NOTICE_EN: &str = "The model did not start with its vision/audio part, so it was started without it. Pictures and sound are off for this session.";

static NOTE: Mutex<bool> = Mutex::new(false);

/// The note is on while the model runs without its projector after a retry.
pub fn set_note(on: bool) {
    *NOTE.lock().unwrap_or_else(|e| e.into_inner()) = on;
}

pub fn note() -> Option<String> {
    if *NOTE.lock().unwrap_or_else(|e| e.into_inner()) { Some(notice()) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Fails with `BURITI_PLANT_A25_MMPROJ=1` (never), `=2` (no limit), `=4` (a crash after ready is retried).
    #[test]
    fn the_retry_happens_once_and_only_for_a_start_that_failed_with_a_projector() {
        assert!(should_retry(true, false, false), "first failure with a projector: retry");
        assert!(!should_retry(true, true, false), "the retry itself failed: no second retry");
        assert!(!should_retry(false, false, false), "no projector: nothing to leave out");
        assert!(!should_retry(true, false, true), "it ran before and crashed later: not a start failure");
    }

    /// Fails with `BURITI_PLANT_A25_MMPROJ=3`.
    #[test]
    fn the_retry_leaves_the_projector_out_and_a_normal_start_keeps_it() {
        assert!(leave_projector_out(true));
        assert!(!leave_projector_out(false));
    }

    #[test]
    fn the_note_says_pictures_and_sound_are_off_and_goes_away() {
        let _g = TEST_SERIAL.blocking_lock();
        set_note(false);
        assert!(note().is_none());
        set_note(true);
        let n = note().expect("note on");
        assert_eq!(crate::errcode::code_of(&n).as_deref(), Some("err_mmproj_retry"));
        let en = crate::errcode::english(&n);
        assert!(en.contains("without it") && en.contains("off for this session"), "{en}");
        set_note(false);
        assert!(note().is_none());
    }
}
