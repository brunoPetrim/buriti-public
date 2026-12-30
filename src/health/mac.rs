//! macOS: what the system tells any program. No privilege, no process started (the record of the starts is in `events.rs`).
//!
//! - `[[NSProcessInfo processInfo] thermalState]`: how much the system is slowing down for heat, as Apple grades it. Apple gives programs this
//!   grade, not a temperature or a clock (`powermetrics` needs an administrator).
//! - `sysctlbyname`: `kern.memorystatus_vm_pressure_level` (1 normal, 2 warning, 4 critical), `kern.bootsessionuuid` (xnu, bsd/kern).
//! - IOKit `IOPSCopyPowerSourcesInfo` and `IOPSGetProvidingPowerSourceType` ("AC Power", "Battery Power", "UPS Power").
//!
//! NEVER COMPILED OR RUN WHEN WRITTEN (no Mac in the loop): `tools/verify-health` checks the types; the CI of macOS is the first run.

/// NSProcessInfoThermalState.
pub fn heat_word(state: i64) -> Option<&'static str> {
    match state {
        0 => Some("nominal"),
        1 => Some("fair"),
        2 => Some("serious"),
        3 => Some("critical"),
        _ => None,
    }
}

pub fn pressure_word(level: i32) -> Option<&'static str> {
    match level {
        1 => Some("normal"),
        2 => Some("warning"),
        4 => Some("critical"),
        _ => None,
    }
}

/// `None` = a word this version does not know.
pub fn on_battery(source: &str) -> Option<bool> {
    match source.trim() {
        "AC Power" => Some(false),
        "Battery Power" | "UPS Power" => Some(true),
        _ => None,
    }
}

/// How many starts in the output of `last reboot` have no "shutdown time" before them. The newest line is first; both kinds of line are
/// printed for the word `reboot` (adv_cmds, last.c). The dates have no year, so only the number is used. The oldest start of the list is not counted.
pub fn last_unexpected(text: &str) -> Option<u64> {
    let kinds: Vec<bool> = text
        .lines()
        .rev() // oldest first
        .filter_map(|l| {
            let l = l.trim_start();
            if l.starts_with("reboot") || l.starts_with("boot time") {
                Some(true)
            } else if l.starts_with("shutdown") {
                Some(false)
            } else {
                None
            }
        })
        .collect();
    if kinds.is_empty() {
        return None;
    }
    Some(kinds.windows(2).filter(|w| w[0] && w[1]).count() as u64)
}

#[cfg(target_os = "macos")]
pub mod sys {
    use super::super::value::*;
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        // declared without parameters on purpose: the call casts it to the exact type of the message
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }
    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}
    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> *const c_void;
        fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: *const c_void);
        fn CFStringGetCString(s: *const c_void, buf: *mut c_char, size: isize, encoding: u32) -> u8;
    }
    extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    const UTF8: u32 = 0x0800_0100;

    fn heat() -> Option<&'static str> {
        let (class, info, state) = (CString::new("NSProcessInfo").ok()?, CString::new("processInfo").ok()?, CString::new("thermalState").ok()?);
        // SAFETY: names end with NUL; both messages take no argument and return an object and an integer; the pool is balanced on this thread.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let c = objc_getClass(class.as_ptr());
            let object: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let integer: unsafe extern "C" fn(*mut c_void, *mut c_void) -> isize = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            let p = if c.is_null() { std::ptr::null_mut() } else { object(c, sel_registerName(info.as_ptr())) };
            let r = if p.is_null() { None } else { heat_word(integer(p, sel_registerName(state.as_ptr())) as i64) };
            objc_autoreleasePoolPop(pool);
            r
        }
    }

    fn power_source() -> Option<bool> {
        // SAFETY: the snapshot is released here; the string belongs to it (Get rule) and is copied before that.
        unsafe {
            let snap = IOPSCopyPowerSourcesInfo();
            if snap.is_null() {
                return None;
            }
            let s = IOPSGetProvidingPowerSourceType(snap);
            let mut b = [0 as c_char; 64];
            let ok = !s.is_null() && CFStringGetCString(s, b.as_mut_ptr(), b.len() as isize, UTF8) != 0;
            CFRelease(snap);
            if !ok {
                return None;
            }
            on_battery(&CStr::from_ptr(b.as_ptr()).to_string_lossy())
        }
    }

    fn sysctl_int(name: &str) -> Option<i32> {
        let n = CString::new(name).ok()?;
        let (mut v, mut len) = (0i32, std::mem::size_of::<i32>());
        // SAFETY: the buffer is one i32 and its size is given; nothing is written to the system.
        let r = unsafe { sysctlbyname(n.as_ptr(), (&mut v as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
        (r == 0 && len == std::mem::size_of::<i32>()).then_some(v)
    }

    fn sysctl_text(name: &str) -> Option<String> {
        let n = CString::new(name).ok()?;
        let mut b = [0u8; 128];
        let mut len = b.len();
        // SAFETY: the buffer and its size are given; nothing is written to the system.
        let r = unsafe { sysctlbyname(n.as_ptr(), b.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
        (r == 0).then(|| String::from_utf8_lossy(&b[..len.min(b.len())]).trim_matches(['\0', ' ', '\n']).to_string()).filter(|s| !s.is_empty())
    }

    pub fn boot_id() -> Option<String> {
        sysctl_text("kern.bootsessionuuid")
    }

    pub fn read() -> Vec<(&'static str, Val)> {
        vec![
            ("heat", Val::text_of(heat(), NOT_REPORTED)),
            ("mem_pressure", Val::text_of(sysctl_int("kern.memorystatus_vm_pressure_level").and_then(pressure_word), NOT_REPORTED)),
            ("on_battery", Val::flag_of(power_source(), NOT_REPORTED)),
            ("temp_c", Val::No(NEEDS_ADMIN)),
        ]
    }
}
