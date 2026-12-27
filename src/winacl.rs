//! Windows: a file or folder that only its owner may open (the Unix side is the modes `0600` and `0700`, `fsafe.rs`). The access list has three
//! entries: the user that runs Buriti, the system and the administrators; nothing is inherited from the folder above.
//!
//! Used for the key files (`config::write_private`) and for a data folder created by this start (`config::Paths::ensure_dirs`); a folder that
//! was there is never changed, and `BURITI_PRIVATE_DATA=0` leaves a new one as the folder above it, for accounts that share it on purpose.
//! Every program that runs as the same user keeps full access: what it puts there later inherits the three entries.
//!
//! No crate is added: the functions are declared here by hand, like the ones of `autostart.rs` and `child_guard.rs`. A disk without access
//! lists (FAT, some network disks) makes the call fail; the caller goes on, as before this file existed.

use std::path::Path;

/// Gives `path` the owner-only access list. `Err` says why it could not (never fatal for the callers).
#[cfg(not(windows))]
pub fn owner_only(_path: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(windows)]
pub fn owner_only(path: &Path) -> Result<(), String> {
    if crate::hardening::plant_a63(11) {
        return Ok(()); // planted: the access list of the folder above stays
    }
    imp::owner_only(path)
}

/// The access list in the text form of Windows. A folder hands it down to what is created inside.
#[allow(dead_code)] // used on Windows and by the tests
fn sddl(user_sid: &str, folder: bool) -> String {
    let f = if folder { "OICI" } else { "" };
    format!("D:P(A;{f};FA;;;SY)(A;{f};FA;;;BA)(A;{f};FA;;;{user_sid})")
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::sync::OnceLock;

    type Handle = isize;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_USER: i32 = 1;
    const SDDL_REVISION_1: u32 = 1;
    const SE_FILE_OBJECT: i32 = 1;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
        fn GetTokenInformation(token: Handle, class: i32, out: *mut c_void, len: u32, need: *mut u32) -> i32;
        fn ConvertSidToStringSidW(sid: *mut c_void, out: *mut *mut u16) -> i32;
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(text: *const u16, revision: u32, out: *mut *mut c_void, size: *mut u32) -> i32;
        fn GetSecurityDescriptorDacl(sd: *mut c_void, present: *mut i32, dacl: *mut *mut c_void, defaulted: *mut i32) -> i32;
        fn SetNamedSecurityInfoW(name: *mut u16, kind: i32, info: u32, owner: *mut c_void, group: *mut c_void, dacl: *mut c_void, sacl: *mut c_void) -> u32;
    }
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(h: Handle) -> i32;
        fn LocalFree(p: *mut c_void) -> *mut c_void;
    }

    fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// The text of a NUL-terminated UTF-16 string made by the system, which is freed.
    ///
    /// SAFETY: `p` must come from a function that allocates with `LocalAlloc`, and is not used again.
    unsafe fn take_text(p: *mut u16) -> String {
        let mut n = 0;
        while *p.add(n) != 0 {
            n += 1;
        }
        let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
        LocalFree(p.cast());
        s
    }

    /// The security identifier of the user of this process ("S-1-5-21-..."), asked once.
    pub(super) fn user_sid() -> Option<&'static str> {
        static SID: OnceLock<Option<String>> = OnceLock::new();
        SID.get_or_init(|| {
            let mut token: Handle = 0;
            // SAFETY: the pseudo handle of this process and an out-pointer to a live local.
            if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
                return None;
            }
            // `TOKEN_USER`: a pointer to the identifier, its attributes, then the identifier itself (68 bytes at most). `u64` for the alignment.
            let mut buf = [0u64; 32];
            let mut need = 0u32;
            // SAFETY: `buf` has the size that is passed; the token was opened above and is closed once.
            let ok = unsafe { GetTokenInformation(token, TOKEN_USER, buf.as_mut_ptr().cast(), std::mem::size_of_val(&buf) as u32, &mut need) };
            unsafe { CloseHandle(token) };
            if ok == 0 {
                return None;
            }
            // SAFETY: the first field of `TOKEN_USER` is the pointer to the identifier, which lies inside `buf`.
            let sid = unsafe { *buf.as_ptr().cast::<*mut c_void>() };
            let mut text: *mut u16 = std::ptr::null_mut();
            // SAFETY: a valid identifier and an out-pointer to a live local; the text is freed by `take_text`.
            if unsafe { ConvertSidToStringSidW(sid, &mut text) } == 0 || text.is_null() {
                return None;
            }
            Some(unsafe { take_text(text) })
        })
        .as_deref()
    }

    pub(super) fn owner_only(path: &Path) -> Result<(), String> {
        let sid = user_sid().ok_or("the user of this process is unknown")?;
        let text = wide(std::ffi::OsStr::new(&super::sddl(sid, path.is_dir())));
        let mut sd: *mut c_void = std::ptr::null_mut();
        // SAFETY: a NUL-terminated string and an out-pointer; `sd` is freed below.
        if unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(text.as_ptr(), SDDL_REVISION_1, &mut sd, std::ptr::null_mut()) } == 0 {
            return Err("the access list was not accepted".into());
        }
        let (mut present, mut dacl, mut defaulted) = (0i32, std::ptr::null_mut::<c_void>(), 0i32);
        // SAFETY: `sd` is the descriptor made above; the list points inside it and is used before it is freed.
        let r = unsafe {
            if GetSecurityDescriptorDacl(sd, &mut present, &mut dacl, &mut defaulted) == 0 || present == 0 || dacl.is_null() {
                u32::MAX // never hand over a missing list: it would mean "everybody"
            } else {
                let mut name = wide(path.as_os_str());
                SetNamedSecurityInfoW(name.as_mut_ptr(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, std::ptr::null_mut(), std::ptr::null_mut(), dacl, std::ptr::null_mut())
            }
        };
        // SAFETY: allocated by the conversion above, freed once.
        unsafe { LocalFree(sd) };
        if r == 0 {
            Ok(())
        } else {
            Err(format!("Windows error {r}"))
        }
    }

    /// Tests: the access list of `path` in its text form.
    #[cfg(test)]
    pub(super) fn describe(path: &Path) -> String {
        #[link(name = "advapi32")]
        extern "system" {
            fn GetNamedSecurityInfoW(name: *const u16, kind: i32, info: u32, owner: *mut *mut c_void, group: *mut *mut c_void, dacl: *mut *mut c_void, sacl: *mut *mut c_void, sd: *mut *mut c_void) -> u32;
            fn ConvertSecurityDescriptorToStringSecurityDescriptorW(sd: *mut c_void, revision: u32, info: u32, out: *mut *mut u16, len: *mut u32) -> i32;
        }
        let name = wide(path.as_os_str());
        let mut sd: *mut c_void = std::ptr::null_mut();
        let null = std::ptr::null_mut::<*mut c_void>;
        // SAFETY: a NUL-terminated name, null for the parts that are not wanted, and an out-pointer for the descriptor.
        let r = unsafe { GetNamedSecurityInfoW(name.as_ptr(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, null(), null(), null(), null(), &mut sd) };
        assert_eq!(r, 0, "GetNamedSecurityInfoW");
        let mut text: *mut u16 = std::ptr::null_mut();
        // SAFETY: the descriptor of the call above; both blocks are freed once.
        unsafe {
            let ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, SDDL_REVISION_1, DACL_SECURITY_INFORMATION, &mut text, std::ptr::null_mut());
            LocalFree(sd);
            assert_ne!(ok, 0, "ConvertSecurityDescriptorToStringSecurityDescriptorW");
            take_text(text)
        }
    }
}

#[cfg(test)]
mod a63_tests {
    use super::*;

    #[test]
    fn a63_the_access_list_names_three_accounts_and_inherits_nothing() {
        assert_eq!(sddl("S-1-5-21-1-2-3-1001", false), "D:P(A;;FA;;;SY)(A;;FA;;;BA)(A;;FA;;;S-1-5-21-1-2-3-1001)");
        assert_eq!(sddl("S-1-1", true).matches("OICI").count(), 3, "a folder hands every entry down");
    }

    /// Windows only: a data folder made by the start is for this user, and what other programs of the same user put there later still works; a
    /// folder that was there keeps its list. Plants `BURITI_PLANT_A63_SEC=26` (only on request) and 27 (an old folder is changed too).
    #[cfg(windows)]
    #[test]
    fn a63_a_new_data_folder_is_for_its_owner_and_other_programs_still_work() {
        let base = std::env::temp_dir().join(format!("buriti-a63-data-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&base).unwrap();
        let paths = |home: std::path::PathBuf| crate::config::Paths { models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json"), home };
        let new = paths(base.join("new"));
        new.ensure_dirs().unwrap();
        let d = imp::describe(&new.home);
        assert!(d.starts_with("D:P") && d.matches("(A;").count() == 3, "{d}");
        // a model put there by a plain write (another program of this user): it inherits the same three accounts
        let model = new.models.join("m.gguf");
        std::fs::write(&model, b"GGUF-later").unwrap();
        let d = imp::describe(&model);
        assert_eq!(d.matches("(A;").count(), 3, "{d}");
        assert!(d.contains(imp::user_sid().unwrap()), "{d}");
        // a child process, like the engine: it runs as the same user and reads the file
        let out = std::process::Command::new(crate::hardening::system_exe("cmd.exe")).args(["/C", "type"]).arg(&model).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), "GGUF-later");
        std::fs::write(&model, b"replaced").unwrap();
        std::fs::remove_file(&model).unwrap();
        // a folder that was there is not changed
        let old = paths(base.join("old"));
        std::fs::create_dir_all(&old.home).unwrap();
        let before = imp::describe(&old.home);
        old.ensure_dirs().unwrap();
        assert_eq!(imp::describe(&old.home), before);
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Windows only: a key file written by the program can be opened by this user, the system and the administrators, and by nobody else.
    #[cfg(windows)]
    #[test]
    fn a63_a_key_file_is_for_its_owner_only() {
        let dir = std::env::temp_dir().join(format!("buriti-a63-acl-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("k").join("key.bin");
        crate::config::write_private(&f, b"0123456789").unwrap();
        for p in [f.clone(), dir.join("k")] {
            let d = imp::describe(&p);
            assert!(d.starts_with("D:P"), "nothing comes from the folder above: {d}");
            assert_eq!(d.matches("(A;").count(), 3, "{d}");
            assert!(d.contains(";;;SY)") && d.contains(";;;BA)"), "{d}");
        }
        // the owner still reads it, replaces it and deletes it
        assert_eq!(std::fs::read(&f).unwrap(), b"0123456789");
        crate::config::write_private(&f, b"abc").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"abc");
        assert!(imp::describe(&f).starts_with("D:P"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
