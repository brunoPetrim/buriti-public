//! Ctrl+C while an answer is being generated (D222). The terminal is in its normal mode then (the line editor of `lineedit.rs` is
//! only in raw mode while a line is typed), so the system would kill the program. While a `Guard` lives, Ctrl+C only sets a flag
//! that the answer loop of `client.rs` checks, and the answer is cancelled. No crate: a few functions the platform already has
//! (`std` links libc on Unix and kernel32 on Windows). This file imports nothing from the rest of the program, so it can be
//! type-checked alone for any target:
//! `rustc --edition 2021 --crate-type lib --emit=metadata --target x86_64-unknown-linux-gnu src/cli/sigint.rs`.
//!
//! * Unix: `sigaction` with oversized opaque buffers (the layout of `struct sigaction` differs between Linux and macOS and is never
//!   looked at, except that the handler is the FIRST field on every Unix). The current action is read, only its handler field is
//!   replaced (so the flags and the mask of whatever was installed stay, for example the ones the Tokio signal driver uses for
//!   `ctrl_c()` in the embedded prompt) and the saved copy is put back when the guard is dropped. The handler only stores to an
//!   atomic, which is async-signal-safe.
//! * Windows: `SetConsoleCtrlHandler` with a handler that sets the flag and says "handled" for Ctrl+C only (Ctrl+Break and closing
//!   the window keep their default effect). The handler is removed when the guard is dropped.
//! * Any other target, or any call that fails: `Guard::install` gives `None` and Ctrl+C acts as the system does (kills the program).
//!
//! The flag is cleared when a guard is installed and when it is dropped, so a Ctrl+C that arrives between two answers is not
//! remembered for the next one.

use std::sync::atomic::{AtomicBool, Ordering};

static FLAG: AtomicBool = AtomicBool::new(false);

/// Has Ctrl+C been pressed since the guard was installed?
pub fn requested() -> bool {
    FLAG.load(Ordering::SeqCst)
}

/// While this value lives, Ctrl+C sets `requested()` instead of killing the program.
pub struct Guard {
    saved: imp::Saved,
}

impl Guard {
    pub fn install() -> Option<Guard> {
        FLAG.store(false, Ordering::SeqCst);
        imp::install().map(|saved| Guard { saved })
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        imp::restore(&self.saved);
        FLAG.store(false, Ordering::SeqCst);
    }
}

#[cfg(unix)]
mod imp {
    use super::FLAG;
    use std::os::raw::c_int;
    use std::sync::atomic::Ordering;

    /// Larger than `struct sigaction` on every Unix that Rust supports (152 bytes on Linux, 16 on macOS), 8-byte aligned.
    #[repr(C, align(8))]
    #[derive(Clone)]
    pub struct Saved([u8; 512]);

    extern "C" {
        fn sigaction(sig: c_int, act: *const Saved, old: *mut Saved) -> c_int;
    }

    const SIGINT: c_int = 2;

    extern "C" fn on_sigint(_sig: c_int) {
        FLAG.store(true, Ordering::SeqCst);
    }

    pub fn install() -> Option<Saved> {
        let mut old = Saved([0; 512]);
        // SAFETY: `old` is bigger than any `struct sigaction` and suitably aligned; a null `act` only reads the current action.
        if unsafe { sigaction(SIGINT, std::ptr::null(), &mut old) } != 0 {
            return None;
        }
        let mut new = old.clone();
        let handler = on_sigint as extern "C" fn(c_int) as usize;
        // the handler is the first field of `struct sigaction` (Linux, macOS and the BSDs); the flags and the mask stay as they were
        new.0[..std::mem::size_of::<usize>()].copy_from_slice(&handler.to_ne_bytes());
        // SAFETY: `new` is the structure the system gave, with a valid handler address in its first field.
        if unsafe { sigaction(SIGINT, &new, std::ptr::null_mut()) } != 0 {
            return None;
        }
        Some(old)
    }

    pub fn restore(s: &Saved) {
        // SAFETY: `s` is what `sigaction` returned.
        unsafe { sigaction(SIGINT, s, std::ptr::null_mut()) };
    }

    /// Test helper: sends SIGINT to this process.
    #[allow(dead_code)]
    pub fn raise_for_test() {
        extern "C" {
            fn raise(sig: c_int) -> c_int;
        }
        // SAFETY: plain libc call.
        unsafe { raise(SIGINT) };
    }

    /// The bytes of the current action (tests compare them before and after a guard).
    #[allow(dead_code)]
    pub fn current_for_test() -> Vec<u8> {
        let mut old = Saved([0; 512]);
        // SAFETY: as in `install`.
        unsafe { sigaction(SIGINT, std::ptr::null(), &mut old) };
        old.0.to_vec()
    }
}

#[cfg(windows)]
mod imp {
    use super::FLAG;
    use std::sync::atomic::Ordering;

    pub struct Saved;

    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }

    const CTRL_C_EVENT: u32 = 0;

    unsafe extern "system" fn on_ctrl(kind: u32) -> i32 {
        if kind == CTRL_C_EVENT {
            FLAG.store(true, Ordering::SeqCst);
            1 // handled: the program is not ended (and the handlers added before this one do not see it)
        } else {
            0
        }
    }

    pub fn install() -> Option<Saved> {
        // SAFETY: registers a function of the right signature; it is removed in `restore`.
        (unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 1) } != 0).then_some(Saved)
    }

    pub fn restore(_: &Saved) {
        // SAFETY: removes the handler added by `install`.
        unsafe { SetConsoleCtrlHandler(Some(on_ctrl), 0) };
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub struct Saved;
    pub fn install() -> Option<Saved> {
        None
    }
    pub fn restore(_: &Saved) {}
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn sigint_sets_the_flag_while_the_guard_lives_and_the_old_action_comes_back() {
        let before = imp::current_for_test();
        {
            let g = Guard::install().expect("sigaction works on Unix");
            assert!(!requested());
            imp::raise_for_test();
            assert!(requested(), "the handler ran and stored the flag (the program is still alive)");
            drop(g);
        }
        assert!(!requested(), "dropping the guard clears the flag");
        // only the handler field (the first 8 bytes): glibc adds SA_RESTORER and a restorer address to any action it installs, so the
        // flags and the rest can differ from a never-set default although the handler is back
        let after = imp::current_for_test();
        assert_eq!(after[..8], before[..8], "the handler that was there (default, or Tokio's) is back");
    }
}
