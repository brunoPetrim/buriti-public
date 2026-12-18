//! Terminal "raw" mode for the line editor of the prompt, with no crate: a few declarations of functions the platform already has
//! (`std` links libc on Unix and kernel32 on Windows). This file imports nothing from the rest of the program, so it can be
//! type-checked alone for any target:
//! `rustc --edition 2021 --crate-type lib --emit=metadata --target x86_64-unknown-linux-gnu src/cli/termraw.rs`.
//!
//! * Unix: `tcgetattr` into an opaque, oversized, aligned buffer (the layout of `struct termios` differs between Linux and macOS and is
//!   never looked at), `cfmakeraw` on that buffer, `tcsetattr` to apply it, and the saved copy to restore. Raw mode turns off the
//!   signal keys, so Ctrl+C arrives as the byte 3 and the editor decides what it does (D222: drop the line, a hint, a second one
//!   leaves; it no longer raises SIGINT).
//! * Windows: `GetConsoleMode` / `SetConsoleMode` on the input handle (no line input, no echo, no "processed input" so Ctrl+C arrives
//!   as the byte 3 like on Unix, virtual terminal input so the arrows arrive as escape sequences) and on the output handle (virtual
//!   terminal processing, so the escape sequences that redraw the line work).
//! * `width()` (A19): the columns of the terminal, asked at every repaint so a resized window is followed. Unix: `ioctl(TIOCGWINSZ)` on the
//!   output, then the input (the request number is only known for Linux x86/ARM/RISC-V and macOS; elsewhere `None`). Windows:
//!   `GetConsoleScreenBufferInfo` (the visible window, not the buffer). Then the `COLUMNS` variable. `None` = unknown: the editor does not wrap.
//! * Any other target, or any call that fails: `enter` gives `None` and the prompt keeps reading whole lines, as before.

/// While this value lives the terminal is in raw mode; dropping it restores the mode that was set before.
pub struct RawGuard {
    inner: imp::Saved,
}

impl RawGuard {
    pub fn enter() -> Option<RawGuard> {
        imp::enter().map(|inner| RawGuard { inner })
    }
}

/// The width of the terminal in columns (at least 2), or `None` when it cannot be known.
pub fn width() -> Option<usize> {
    imp::width().or_else(|| std::env::var("COLUMNS").ok().and_then(|v| v.trim().parse::<usize>().ok())).filter(|w| *w >= 2 && *w <= 10_000)
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        imp::restore(&self.inner);
    }
}

#[cfg(unix)]
mod imp {
    use std::os::raw::c_int;

    /// Larger than `struct termios` on every Unix that Rust supports (60 bytes on Linux, 72 on macOS and the BSDs), 8-byte aligned.
    #[repr(C, align(8))]
    #[derive(Clone)]
    pub struct Saved([u8; 512]);

    extern "C" {
        fn tcgetattr(fd: c_int, t: *mut Saved) -> c_int;
        fn tcsetattr(fd: c_int, action: c_int, t: *const Saved) -> c_int;
        fn cfmakeraw(t: *mut Saved);
    }

    const TCSADRAIN: c_int = 1; // the same value on Linux, macOS and the BSDs

    #[repr(C)]
    struct WinSize {
        rows: u16,
        cols: u16,
        xpixel: u16,
        ypixel: u16,
    }

    #[cfg(any(
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm", target_arch = "riscv64")),
        target_os = "macos"
    ))]
    mod ws {
        use std::os::raw::{c_int, c_ulong};
        extern "C" {
            pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        }
        #[cfg(target_os = "linux")]
        pub const TIOCGWINSZ: c_ulong = 0x5413;
        #[cfg(target_os = "macos")]
        pub const TIOCGWINSZ: c_ulong = 0x4008_7468;
    }

    #[cfg(any(
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm", target_arch = "riscv64")),
        target_os = "macos"
    ))]
    pub fn width() -> Option<usize> {
        for fd in [1, 0] {
            let mut w = WinSize { rows: 0, cols: 0, xpixel: 0, ypixel: 0 };
            // SAFETY: `w` is a `struct winsize` (four 16-bit fields on Linux and macOS); the request fills it and nothing else.
            if unsafe { ws::ioctl(fd, ws::TIOCGWINSZ, &mut w as *mut WinSize) } == 0 && w.cols > 0 {
                return Some(w.cols as usize);
            }
        }
        None
    }

    #[cfg(not(any(
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64", target_arch = "arm", target_arch = "riscv64")),
        target_os = "macos"
    )))]
    pub fn width() -> Option<usize> {
        None
    }

    pub fn enter() -> Option<Saved> {
        let mut old = Saved([0; 512]);
        // SAFETY: `old` is bigger than any `struct termios` and suitably aligned; fd 0 is the standard input.
        if unsafe { tcgetattr(0, &mut old) } != 0 {
            return None;
        }
        let mut raw = old.clone();
        // SAFETY: same buffer rules; `cfmakeraw` only edits the structure that `tcgetattr` filled.
        unsafe { cfmakeraw(&mut raw) };
        // SAFETY: `raw` holds a valid termios.
        if unsafe { tcsetattr(0, TCSADRAIN, &raw) } != 0 {
            return None;
        }
        Some(old)
    }

    pub fn restore(s: &Saved) {
        // SAFETY: `s` is what `tcgetattr` returned.
        unsafe { tcsetattr(0, TCSADRAIN, s) };
    }
}

#[cfg(windows)]
mod imp {
    use std::os::raw::c_void;

    pub struct Saved {
        input: (*mut c_void, u32),
        output: (*mut c_void, u32),
    }

    extern "system" {
        fn GetStdHandle(which: u32) -> *mut c_void;
        fn GetConsoleMode(h: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(h: *mut c_void, mode: u32) -> i32;
        fn GetConsoleScreenBufferInfo(h: *mut c_void, info: *mut ScreenInfo) -> i32;
    }

    /// `CONSOLE_SCREEN_BUFFER_INFO`: dwSize, dwCursorPosition (two COORD of two i16), wAttributes, srWindow (four i16), dwMaximumWindowSize.
    #[repr(C)]
    struct ScreenInfo {
        size: [i16; 2],
        cursor: [i16; 2],
        attributes: u16,
        window: [i16; 4], // left, top, right, bottom
        max: [i16; 2],
    }

    pub fn width() -> Option<usize> {
        // SAFETY: a console handle and a structure of the size the call fills.
        unsafe {
            let h = GetStdHandle(STD_OUTPUT);
            if h.is_null() || h as isize == -1 {
                return None;
            }
            let mut info = ScreenInfo { size: [0; 2], cursor: [0; 2], attributes: 0, window: [0; 4], max: [0; 2] };
            if GetConsoleScreenBufferInfo(h, &mut info) == 0 {
                return None;
            }
            let w = i32::from(info.window[2]) - i32::from(info.window[0]) + 1;
            (w > 0).then_some(w as usize)
        }
    }

    const STD_INPUT: u32 = 0xFFFF_FFF6; // (DWORD)-10
    const STD_OUTPUT: u32 = 0xFFFF_FFF5; // (DWORD)-11
    const ENABLE_PROCESSED_INPUT: u32 = 0x0001;
    const ENABLE_LINE_INPUT: u32 = 0x0002;
    const ENABLE_ECHO_INPUT: u32 = 0x0004;
    const ENABLE_VIRTUAL_TERMINAL_INPUT: u32 = 0x0200;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    fn handle(which: u32) -> Option<(*mut c_void, u32)> {
        // SAFETY: plain kernel32 calls; the handle is only used with the console functions below.
        unsafe {
            let h = GetStdHandle(which);
            if h.is_null() || h as isize == -1 {
                return None;
            }
            let mut mode = 0u32;
            (GetConsoleMode(h, &mut mode) != 0).then_some((h, mode))
        }
    }

    pub fn enter() -> Option<Saved> {
        let input = handle(STD_INPUT)?;
        let output = handle(STD_OUTPUT)?;
        // SAFETY: handles of the console, modes read from it just above.
        unsafe {
            if SetConsoleMode(output.0, output.1 | ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0 {
                return None;
            }
            // no "processed input" either: Ctrl+C then arrives as the byte 3 (like the Unix raw mode) and the editor decides what it does
            let new_in = (input.1 & !(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT)) | ENABLE_VIRTUAL_TERMINAL_INPUT;
            if SetConsoleMode(input.0, new_in) == 0 {
                SetConsoleMode(output.0, output.1);
                return None;
            }
        }
        Some(Saved { input, output })
    }

    pub fn restore(s: &Saved) {
        // SAFETY: the handles and modes saved by `enter`.
        unsafe {
            SetConsoleMode(s.input.0, s.input.1);
            SetConsoleMode(s.output.0, s.output.1);
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    pub struct Saved;
    pub fn enter() -> Option<Saved> {
        None
    }
    pub fn width() -> Option<usize> {
        None
    }
    pub fn restore(_: &Saved) {}
}
