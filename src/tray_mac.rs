//! The macOS menu bar icon (ROADMAP 22, round a25): an `NSStatusItem` with the same menu as the Windows tray (`tray.rs`): "Open Buriti",
//! "Start with the system" (a check mark, a toggle) and "Quit". The same four translated texts (`tray_texts.rs`), no new text.
//!
//! No crate (owner rule of 2026-12-18: nothing the user would need to build or install). The Objective-C runtime functions are declared
//! by hand in `extern "C"` blocks (libobjc, AppKit, Foundation and ApplicationServices are on every Mac) and `objc_msgSend` is cast to the
//! exact function type of each call. There is no C source and no build script.
//!
//! THE MAIN THREAD. AppKit needs the main thread and a run loop for a menu bar item. The server is a tokio program that is happy anywhere.
//! So, ONLY for a `--background` start on a Mac with a desktop session, `main()` calls `run_with_main_thread`: the whole `cli::main` (the
//! server) runs on a worker thread and the main thread runs `[NSApplication run]` as an "accessory" application (no Dock icon). The server
//! calls `tray::start` as always; on macOS that lands in `start` here, which asks the main thread (`performSelectorOnMainThread`) to create
//! the status item. "Quit" signals the same `Notify` as Ctrl+C; when the server returns, the worker thread ends the process with its code.
//! Every other start (a terminal, the CLI, `--no-web`, `BURITI_NO_TRAY`, an SSH session without a desktop) never touches AppKit.
//!
//! The pure decisions (who gets the main thread, the menu, the id to action map, the language list, the toggle) are compiled and tested on
//! every system; only the `ffi` module is macOS only. THE FFI NEVER RAN WHEN THIS WAS WRITTEN (no Mac in the loop): see the decision draft.

use crate::autostart::Status;
use crate::tray::{command_for, menu_items, resolve_lang, texts_for, Command, Texts, ID_AUTOSTART, ID_OPEN, ID_QUIT};

/// A planted bug of the tests (`BURITI_PLANT_A25_TRAYMAC=<n>`, only under cfg(test), never in the program).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_TRAYMAC").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Should `main` hand the main thread to the menu bar loop? Only for `buriti [serve] --background ...` with a desktop session.
pub fn wants_main_thread(args: &[String], env_no_tray: bool, gui_session: bool) -> bool {
    if !gui_session || env_no_tray {
        return false;
    }
    if args.iter().any(|a| matches!(a.as_str(), "-h" | "--help" | "-V" | "--version" | "--cli" | "--no-web")) {
        return false;
    }
    // the words of the server: nothing, `serve`, or options; any other first word is a CLI command (`buriti autostart ...`)
    let serve = match args.first() {
        None => true,
        Some(f) => f == "serve" || f.starts_with('-'),
    };
    serve && (args.iter().any(|a| a == "--background") || plant(4))
}

/// Should `tray::start` create the status item? (the loop must be running on the main thread, which implies the guard above, but the
/// server checks its own options again so a changed call site cannot create an icon for `--no-web`)
pub fn should_start(background: bool, no_web: bool, env_no_tray: bool, loop_running: bool) -> bool {
    loop_running && background && !no_web && !env_no_tray
}

/// The menu language from the page's recorded choice, then the Mac's preferred languages in order (`[NSLocale preferredLanguages]`, e.g.
/// `["pt-BR", "en-US"]`), then English.
pub fn pick_lang_list(saved: &str, prefs: &[String]) -> &'static str {
    if plant(2) {
        // planted: the system list wins over what the page recorded
        return prefs.iter().find_map(|p| resolve_lang(p)).or_else(|| resolve_lang(saved)).unwrap_or("en");
    }
    resolve_lang(saved).or_else(|| prefs.iter().find_map(|p| resolve_lang(p))).unwrap_or("en")
}

/// The tag of a menu item is the id of the shared menu model.
pub fn mac_command_for(tag: i64) -> Option<Command> {
    let id = u32::try_from(tag).ok()?;
    let c = command_for(id);
    if plant(1) {
        // planted: Open and Quit swapped
        return match c {
            Some(Command::Open) => Some(Command::Quit),
            Some(Command::Quit) => Some(Command::Open),
            other => other,
        };
    }
    c
}

/// Is the check mark shown? Anything registered (also a moved entry) counts as on, as in the Windows menu.
pub fn autostart_checked(status: &Status) -> bool {
    let on = !matches!(status, Status::Off);
    if plant(5) {
        !on
    } else {
        on
    }
}

/// What a click on "Start with the system" asks for: the new state (off -> on; on or moved -> off, the owner can turn it on again).
pub fn toggle_target(status: &Status) -> bool {
    let want_on = matches!(status, Status::Off);
    if plant(3) {
        !want_on
    } else {
        want_on
    }
}

/// The menu as `(tag, title, checked)`; tag 0 is a separator.
pub fn menu_for(status: &Status, tx: &Texts) -> Vec<(i64, &'static str, bool)> {
    menu_items(autostart_checked(status), tx).into_iter().map(|(id, label, checked)| (id as i64, label, checked)).collect()
}

/// The texts of the menu now: the recorded page language, else the Mac's languages, else English.
pub fn mac_texts(paths: &crate::config::Paths, prefs: &[String]) -> (&'static str, Texts) {
    let saved = paths.load_settings().ui_lang;
    let lang = pick_lang_list(&saved, prefs);
    (lang, texts_for(lang))
}

/// The template image of the icon as RGBA (black with transparency; macOS tints a template image for the light and dark menu bar):
/// a ring with a dot in the middle, anti-aliased by the distance to the circles.
pub fn icon_rgba(size: usize) -> Vec<u8> {
    let c = (size as f32 - 1.0) / 2.0;
    let (r_out, r_in, r_dot) = (size as f32 * 0.46, size as f32 * 0.32, size as f32 * 0.14);
    let mut px = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
            // coverage of a one pixel wide edge
            let edge = |dist: f32| (dist + 0.5).clamp(0.0, 1.0);
            let ring = edge(r_out - d).min(edge(d - r_in));
            let dot = edge(r_dot - d);
            let a = ring.max(dot);
            let rgb = if plant(6) { 255 } else { 0 }; // planted: a white image is not a template
            px.extend_from_slice(&[rgb, rgb, rgb, (a * 255.0).round() as u8]);
        }
    }
    px
}

/// The icon as a PNG (what `NSImage initWithData:` reads); the `png` crate is already a dependency (the isolated image decoder).
pub fn icon_png(size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, size as u32, size as u32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let Ok(mut w) = enc.write_header() else { return Vec::new() };
        if w.write_image_data(&icon_rgba(size)).is_err() {
            return Vec::new();
        }
    }
    out
}

/// The tag of each item of the shared menu model, as the FFI sets it (`setTag:`).
pub fn tags() -> [i64; 3] {
    [ID_OPEN as i64, ID_AUTOSTART as i64, ID_QUIT as i64]
}

#[cfg(target_os = "macos")]
pub use ffi::{run_with_main_thread, start, wants_main_thread_now};

// ------------------------------------------------------------------------------------------------ FFI (macOS only)

#[cfg(target_os = "macos")]
mod ffi {
    use super::*;
    use crate::tray::{Handle, StartArgs};
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::OnceLock;

    type Id = *mut c_void;
    type Sel = *mut c_void;
    type Class = *mut c_void;
    type Imp = unsafe extern "C" fn();

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> Class;
        fn sel_registerName(name: *const c_char) -> Sel;
        // declared without parameters on purpose: every call casts it to the exact type of that message (see `send!`)
        fn objc_msgSend();
        fn objc_allocateClassPair(superclass: Class, name: *const c_char, extra_bytes: usize) -> Class;
        fn class_addMethod(cls: Class, name: Sel, imp: Imp, types: *const c_char) -> u8;
        fn objc_registerClassPair(cls: Class);
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }
    // the frameworks must be linked for the classes (NSApplication, NSStatusBar, NSMenu, NSImage ...) to exist
    #[link(name = "AppKit", kind = "framework")]
    extern "C" {}
    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        /// NULL when the process has no login (desktop) session, e.g. over SSH; the dictionary is released with `CFRelease`.
        fn CGSessionCopyCurrentDictionary() -> *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    /// One `objc_msgSend` call cast to its exact type: `send!(RET; receiver, "selector:"; ArgType = value, ...)`. Only pointers, integers
    /// and one f64 are used (never a struct), so on x86_64 and on arm64 the plain `objc_msgSend` is the right entry (no `_stret`, no `_fpret`).
    macro_rules! send {
        ($ret:ty; $obj:expr, $sel:expr $(; $($t:ty = $v:expr),+ )?) => {{
            let f: unsafe extern "C" fn(Id, Sel $(, $($t),+ )?) -> $ret = std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            f($obj, sel($sel) $(, $($v),+ )?)
        }};
    }

    fn cstr(s: &str) -> CString {
        CString::new(s.replace('\0', "")).unwrap_or_default()
    }
    fn sel(name: &str) -> Sel {
        // SAFETY: a NUL-terminated name; registering a selector is idempotent.
        unsafe { sel_registerName(cstr(name).as_ptr()) }
    }
    fn class(name: &str) -> Class {
        // SAFETY: a NUL-terminated name.
        unsafe { objc_getClass(cstr(name).as_ptr()) }
    }
    /// `NSString` from UTF-8 (autoreleased: call inside a pool).
    unsafe fn nsstring(s: &str) -> Id {
        let c = cstr(s);
        send!(Id; class("NSString"), "stringWithUTF8String:"; *const c_char = c.as_ptr())
    }
    /// Runs `f` inside an autorelease pool.
    fn pooled<R>(f: impl FnOnce() -> R) -> R {
        // SAFETY: push and pop are balanced on this thread.
        let pool = unsafe { objc_autoreleasePoolPush() };
        let r = f();
        unsafe { objc_autoreleasePoolPop(pool) };
        r
    }

    struct Ctx {
        url: String,
        paths: crate::config::Paths,
        quit: std::sync::Arc<tokio::sync::Notify>,
    }
    static CTX: OnceLock<Ctx> = OnceLock::new();
    /// The delegate object (an instance of the class made below); 0 until the main thread made it.
    static DELEGATE: AtomicUsize = AtomicUsize::new(0);
    /// The `NSStatusItem` (retained); 0 when there is no icon.
    static ITEM: AtomicUsize = AtomicUsize::new(0);
    /// The main thread is in (or just before) `[NSApplication run]`.
    static LOOP: AtomicBool = AtomicBool::new(false);
    static INSTALLED: AtomicBool = AtomicBool::new(false);

    /// Is there a desktop (login) session? An SSH session or a daemon has none and AppKit would abort there.
    fn gui_session() -> bool {
        // SAFETY: no arguments; the result is only tested and released.
        unsafe {
            let d = CGSessionCopyCurrentDictionary();
            if d.is_null() {
                return false;
            }
            CFRelease(d);
            true
        }
    }

    /// The Mac's preferred languages in order, e.g. `["pt-BR", "en-US"]` (`NSLocale preferredLanguages`; usable from any thread).
    fn preferred_languages() -> Vec<String> {
        pooled(|| {
            let mut out = Vec::new();
            // SAFETY: plain Foundation messages on objects returned by Foundation; null results are checked.
            unsafe {
                let arr = send!(Id; class("NSLocale"), "preferredLanguages");
                if arr.is_null() {
                    return out;
                }
                let n = send!(usize; arr, "count");
                for i in 0..n.min(16) {
                    let s = send!(Id; arr, "objectAtIndex:"; usize = i);
                    if s.is_null() {
                        continue;
                    }
                    let p = send!(*const c_char; s, "UTF8String");
                    if !p.is_null() {
                        out.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                    }
                }
            }
            out
        })
    }

    pub fn wants_main_thread_now(args: &[String]) -> bool {
        // the cheap checks first: the desktop session is only asked when the arguments already want the tray
        wants_main_thread(args, std::env::var_os("BURITI_NO_TRAY").is_some(), true) && gui_session()
    }

    /// Runs the server (`worker`, normally `cli::main`) on a worker thread and gives this, the main thread, to AppKit. The worker ends the
    /// process with its exit code. Returns only if the thread could not start (a code to exit with).
    pub fn run_with_main_thread(worker: impl FnOnce() -> i32 + Send + 'static) -> i32 {
        let spawned = std::thread::Builder::new().name("buriti-server".into()).stack_size(8 << 20).spawn(move || {
            let code = worker();
            std::process::exit(code);
        });
        if let Err(e) = spawned {
            eprintln!("error: could not start the server thread: {e}");
            return 1;
        }
        cocoa_multithreaded();
        run_loop();
        // `[NSApp run]` does not return in practice; if it did (or never started) the server must go on, so this thread only waits for the
        // worker to end the process
        loop {
            std::thread::park();
        }
    }

    /// Rust threads are POSIX threads, which Cocoa does not notice; Apple's Threading Programming Guide asks for one `NSThread` (it may
    /// end at once) before Cocoa is used from several threads.
    fn cocoa_multithreaded() {
        pooled(|| {
            // SAFETY: a plain NSThread with no target; its main method does nothing. The running thread keeps itself alive.
            unsafe {
                let t = send!(Id; send!(Id; class("NSThread"), "alloc"), "init");
                if !t.is_null() {
                    send!((); t, "start");
                    send!((); t, "release");
                }
            }
        });
    }

    // ---- the delegate class: methods called by AppKit (all `void (id self, SEL _cmd, id arg)`)

    extern "C" fn install_cb(this: Id, _cmd: Sel, _arg: Id) {
        pooled(|| {
            // SAFETY: AppKit messages on the main thread; every object comes from AppKit and null results are checked.
            unsafe {
                let Some(ctx) = CTX.get() else { return };
                let bar = send!(Id; class("NSStatusBar"), "systemStatusBar");
                if bar.is_null() {
                    return;
                }
                // NSVariableStatusItemLength = -1.0 (a CGFloat, a double on both architectures)
                let item = send!(Id; bar, "statusItemWithLength:"; f64 = -1.0);
                if item.is_null() {
                    return;
                }
                send!(Id; item, "retain");
                let button = send!(Id; item, "button");
                if !button.is_null() {
                    let png = icon_png(18);
                    let mut img: Id = std::ptr::null_mut();
                    if !png.is_empty() {
                        let data = send!(Id; class("NSData"), "dataWithBytes:length:"; *const c_void = png.as_ptr() as *const c_void, usize = png.len());
                        if !data.is_null() {
                            let alloc = send!(Id; class("NSImage"), "alloc");
                            img = send!(Id; alloc, "initWithData:"; Id = data);
                        }
                    }
                    if img.is_null() {
                        // fallback: a letter as the title
                        send!((); button, "setTitle:"; Id = nsstring("B"));
                    } else {
                        send!((); img, "setTemplate:"; u8 = 1);
                        send!((); button, "setImage:"; Id = img);
                    }
                }
                let menu = send!(Id; send!(Id; class("NSMenu"), "alloc"), "init");
                if menu.is_null() {
                    return;
                }
                send!((); menu, "setAutoenablesItems:"; u8 = 0);
                send!((); menu, "setDelegate:"; Id = this);
                rebuild(menu, this, &ctx.paths);
                send!((); item, "setMenu:"; Id = menu);
                send!((); menu, "release"); // the item keeps it
                ITEM.store(item as usize, Ordering::SeqCst);
                refresh_tip(item, &ctx.paths);
                INSTALLED.store(true, Ordering::SeqCst);
            }
        });
    }

    extern "C" fn remove_cb(_this: Id, _cmd: Sel, _arg: Id) {
        pooled(|| {
            let item = ITEM.swap(0, Ordering::SeqCst) as Id;
            if item.is_null() {
                return;
            }
            // SAFETY: the item was created and retained by `install_cb` on this thread.
            unsafe {
                let bar = send!(Id; class("NSStatusBar"), "systemStatusBar");
                if !bar.is_null() {
                    send!((); bar, "removeStatusItem:"; Id = item);
                }
                send!((); item, "release");
            }
        });
    }

    /// `menuNeedsUpdate:` of the menu delegate: called each time the menu opens, so the check mark and the language are current.
    extern "C" fn menu_needs_update(this: Id, _cmd: Sel, menu: Id) {
        pooled(|| {
            if menu.is_null() {
                return;
            }
            if let Some(ctx) = CTX.get() {
                // SAFETY: the menu is the one AppKit passes; this runs on the main thread.
                unsafe { rebuild(menu, this, &ctx.paths) };
                let item = ITEM.load(Ordering::SeqCst) as Id;
                if !item.is_null() {
                    unsafe { refresh_tip(item, &ctx.paths) };
                }
            }
        });
    }

    /// The action of every menu item: the tag says which one.
    extern "C" fn menu_action(_this: Id, _cmd: Sel, sender: Id) {
        if sender.is_null() {
            return;
        }
        // SAFETY: the sender is the NSMenuItem AppKit calls us for.
        let tag = unsafe { send!(isize; sender, "tag") };
        if let Some(ctx) = CTX.get() {
            run(ctx, mac_command_for(tag as i64));
        }
    }

    fn run(ctx: &Ctx, cmd: Option<Command>) {
        match cmd {
            Some(Command::Open) => crate::cli::boot::open_browser(&ctx.url),
            Some(Command::ToggleAutostart) => {
                let status = crate::autostart::report().map(|r| r.status).unwrap_or(Status::Off);
                if let Err(e) = crate::autostart::apply_and_save(&ctx.paths, toggle_target(&status)) {
                    eprintln!("Could not change start with the system: {e}");
                }
            }
            Some(Command::Quit) => ctx.quit.notify_one(),
            None => {}
        }
    }

    /// Fills `menu` with the items of the shared model (in the current language and with the current check mark).
    unsafe fn rebuild(menu: Id, target: Id, paths: &crate::config::Paths) {
        let status = crate::autostart::report().map(|r| r.status).unwrap_or(Status::Off);
        let (_lang, tx) = mac_texts(paths, &preferred_languages());
        send!((); menu, "removeAllItems");
        for (tag, label, checked) in menu_for(&status, &tx) {
            if tag == 0 {
                let sep = send!(Id; class("NSMenuItem"), "separatorItem");
                if !sep.is_null() {
                    send!((); menu, "addItem:"; Id = sep);
                }
                continue;
            }
            let alloc = send!(Id; class("NSMenuItem"), "alloc");
            let mi = send!(Id; alloc, "initWithTitle:action:keyEquivalent:"; Id = nsstring(label), Sel = sel("menuAction:"), Id = nsstring(""));
            if mi.is_null() {
                continue;
            }
            send!((); mi, "setTarget:"; Id = target);
            send!((); mi, "setTag:"; isize = tag as isize);
            // NSControlStateValueOn = 1, Off = 0
            send!((); mi, "setState:"; isize = if checked { 1 } else { 0 });
            send!((); menu, "addItem:"; Id = mi);
            send!((); mi, "release"); // the menu keeps it
        }
    }

    unsafe fn refresh_tip(item: Id, paths: &crate::config::Paths) {
        let button = send!(Id; item, "button");
        if !button.is_null() {
            let (_l, tx) = mac_texts(paths, &preferred_languages());
            send!((); button, "setToolTip:"; Id = nsstring(tx.tooltip));
        }
    }

    /// Makes the delegate class (once) and one instance of it.
    unsafe fn make_delegate() -> Id {
        let name = cstr("BuritiTrayDelegate");
        let mut cls = objc_allocateClassPair(class("NSObject"), name.as_ptr(), 0);
        if cls.is_null() {
            cls = objc_getClass(name.as_ptr()); // already registered
        } else {
            // the type string "v@:@" = returns void, takes (id self, SEL _cmd, id arg)
            let types = cstr("v@:@");
            let add = |s: &str, f: extern "C" fn(Id, Sel, Id)| {
                class_addMethod(cls, sel(s), std::mem::transmute::<extern "C" fn(Id, Sel, Id), Imp>(f), types.as_ptr());
            };
            add("install:", install_cb);
            add("remove:", remove_cb);
            add("menuNeedsUpdate:", menu_needs_update);
            add("menuAction:", menu_action);
            objc_registerClassPair(cls);
        }
        if cls.is_null() {
            return std::ptr::null_mut();
        }
        send!(Id; send!(Id; cls, "alloc"), "init")
    }

    /// The main thread: makes the application an accessory (no Dock icon), the delegate, and runs the loop (does not return in practice).
    fn run_loop() {
        // SAFETY: AppKit on the main thread (this function is only called from `main`'s thread).
        unsafe {
            let app = send!(Id; class("NSApplication"), "sharedApplication");
            if app.is_null() {
                return;
            }
            // NSApplicationActivationPolicyAccessory = 1 (an NSInteger); the BOOL result is ignored
            send!(u8; app, "setActivationPolicy:"; isize = 1);
            let d = make_delegate();
            DELEGATE.store(d as usize, Ordering::SeqCst);
            LOOP.store(true, Ordering::SeqCst);
            send!((); app, "run");
        }
    }

    /// Called by the server (`tray::start`) on a tokio thread: asks the main thread to create the icon and waits for it.
    pub fn start(wants_background: bool, no_web: bool, args: StartArgs) -> Option<Handle> {
        if !should_start(wants_background, no_web, std::env::var_os("BURITI_NO_TRAY").is_some(), LOOP.load(Ordering::SeqCst)) {
            return None;
        }
        let StartArgs { url, paths, quit } = args;
        CTX.set(Ctx { url, paths, quit }).ok()?;
        // the main thread sets DELEGATE just before `run`; give it a moment
        for _ in 0..100 {
            if DELEGATE.load(Ordering::SeqCst) != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let d = DELEGATE.load(Ordering::SeqCst) as Id;
        if d.is_null() {
            return None;
        }
        // SAFETY: the delegate is an instance of our class and lives for the whole process; `waitUntilDone` blocks until the main
        // thread's loop ran `install:` (the loop is already running, or starts right after DELEGATE was set).
        // (this is a tokio thread: it has no autorelease pool of its own)
        pooled(|| unsafe { send!((); d, "performSelectorOnMainThread:withObject:waitUntilDone:"; Sel = sel("install:"), Id = std::ptr::null_mut(), u8 = 1) });
        if !INSTALLED.load(Ordering::SeqCst) {
            return None;
        }
        let dd = d as usize;
        Some(Handle::new(Box::new(move || {
            // SAFETY: as above; the icon is removed on the main thread.
            pooled(|| unsafe { send!((); dd as Id, "performSelectorOnMainThread:withObject:waitUntilDone:"; Sel = sel("remove:"), Id = std::ptr::null_mut(), u8 = 1) });
        })))
    }
}

// ------------------------------------------------------------------------------------------------ tests (pure parts, every system)

#[cfg(test)]
mod tests {
    use super::*;

    fn a(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn only_a_background_server_start_with_a_desktop_gets_the_main_thread() {
        assert!(wants_main_thread(&a(&["--background"]), false, true));
        assert!(wants_main_thread(&a(&["serve", "--background"]), false, true));
        assert!(wants_main_thread(&a(&["--port", "8500", "--background"]), false, true));
        assert!(!wants_main_thread(&a(&[]), false, true), "a normal start keeps the terminal and no icon");
        assert!(!wants_main_thread(&a(&["serve"]), false, true));
        assert!(!wants_main_thread(&a(&["--background"]), false, false), "no desktop session (SSH): AppKit would abort");
        assert!(!wants_main_thread(&a(&["--background"]), true, true), "BURITI_NO_TRAY");
        assert!(!wants_main_thread(&a(&["--background", "--no-web"]), false, true), "an API-only server has nothing to open");
        assert!(!wants_main_thread(&a(&["autostart", "--background"]), false, true), "another command is not the server");
        assert!(!wants_main_thread(&a(&["--background", "--help"]), false, true));
        assert!(!wants_main_thread(&a(&["--cli", "--background"]), false, true));
    }

    #[test]
    fn the_icon_is_created_only_when_the_loop_runs_and_the_options_allow() {
        assert!(should_start(true, false, false, true));
        assert!(!should_start(true, false, false, false), "no main thread loop: waiting for it would hang");
        assert!(!should_start(false, false, false, true));
        assert!(!should_start(true, true, false, true));
        assert!(!should_start(true, false, true, true));
    }

    #[test]
    fn menu_tags_map_to_the_actions_of_the_windows_menu() {
        assert_eq!(tags(), [1, 2, 3]);
        assert_eq!(mac_command_for(ID_OPEN as i64), Some(Command::Open));
        assert_eq!(mac_command_for(ID_AUTOSTART as i64), Some(Command::ToggleAutostart));
        assert_eq!(mac_command_for(ID_QUIT as i64), Some(Command::Quit));
        assert_eq!(mac_command_for(0), None, "the separator does nothing");
        assert_eq!(mac_command_for(-1), None);
        assert_eq!(mac_command_for(99), None);
    }

    #[test]
    fn the_menu_language_follows_the_page_then_the_mac_list_then_english() {
        assert_eq!(pick_lang_list("de", &a(&["pt-BR", "en-US"])), "de", "the page's choice wins");
        assert_eq!(pick_lang_list("", &a(&["pt-BR", "en-US"])), "pt");
        assert_eq!(pick_lang_list("", &a(&["xx-YY", "es-419"])), "es", "the first language of the list that the app has");
        assert_eq!(pick_lang_list("zzz", &a(&["fil-PH"])), "fil", "an unknown recorded code is ignored");
        assert_eq!(pick_lang_list("", &a(&[])), "en");
        assert_eq!(pick_lang_list("", &a(&["xx-YY"])), "en");
    }

    #[test]
    fn the_toggle_turns_the_entry_the_other_way_and_the_check_follows_the_state() {
        let moved = Status::Moved(Some(std::path::PathBuf::from("/old/buriti")));
        assert!(toggle_target(&Status::Off), "off -> on");
        assert!(!toggle_target(&Status::On), "on -> off");
        assert!(!toggle_target(&moved), "a moved entry counts as on: the click turns it off");
        assert!(!autostart_checked(&Status::Off));
        assert!(autostart_checked(&Status::On));
        assert!(autostart_checked(&moved));
    }

    #[test]
    fn the_menu_is_the_shared_model_with_the_right_check_mark() {
        let tx = texts_for("en");
        let off = menu_for(&Status::Off, &tx);
        assert_eq!(off.iter().map(|m| m.0).collect::<Vec<_>>(), vec![1, 2, 0, 3]);
        assert_eq!(off[0].1, "Open Buriti");
        assert_eq!(off[3].1, "Quit");
        assert_eq!(off.iter().map(|m| m.2).collect::<Vec<_>>(), vec![false, false, false, false]);
        assert_eq!(menu_for(&Status::On, &tx).iter().map(|m| m.2).collect::<Vec<_>>(), vec![false, true, false, false]);
        let pt = menu_for(&Status::On, &texts_for("pt"));
        assert_eq!(pt[0].1, "Abrir o Buriti", "the translated text of the shared table");
    }

    #[test]
    fn the_icon_is_a_black_template_png_with_a_transparent_corner() {
        let rgba = icon_rgba(18);
        assert_eq!(rgba.len(), 18 * 18 * 4);
        assert!(rgba.chunks(4).all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0), "a template image is black; macOS tints it");
        assert_eq!(rgba[3], 0, "the corner is transparent");
        let mid = (9 * 18 + 9) * 4;
        assert!(rgba[mid + 3] > 128, "the dot in the middle is drawn");
        assert!(rgba.chunks(4).filter(|p| p[3] > 128).count() > 40);
        // the PNG decodes back to the same pixels
        let bytes = icon_png(18);
        let mut r = png::Decoder::new(std::io::Cursor::new(bytes)).read_info().expect("a valid PNG");
        let mut buf = vec![0u8; r.output_buffer_size().expect("size")];
        let info = r.next_frame(&mut buf).expect("a frame");
        assert_eq!((info.width, info.height), (18, 18));
        assert_eq!(info.color_type, png::ColorType::Rgba);
        assert_eq!(&buf[..info.buffer_size()], &rgba[..]);
    }
}
