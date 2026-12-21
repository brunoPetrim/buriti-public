//! The tray icon (ROADMAP 22, round a24), WINDOWS ONLY: a notification-area icon with the menu "Open Buriti", "Start with the system"
//! (a check mark, a toggle) and "Quit"; a double click opens the page.
//!
//! It is built straight on Win32 (`Shell_NotifyIconW`, a hidden window and a message loop on its own thread), the functions declared
//! by hand like `child_guard.rs` and `cli/sigint.rs` do: no crate, no Cargo.toml change, nothing for the user to install.
//!
//! Linux has a tray too (round a25, `tray_linux.rs`): a StatusNotifierItem over the session D-Bus, the protocol written by hand in
//! `dbus_wire.rs` (no GTK, no libappindicator, no libdbus). macOS has a menu bar icon in `tray_mac.rs` (hand-declared Objective-C
//! runtime calls, no crate; round a25). On any other system `start` returns `None`.
//!
//! The tray only exists when the program was started with `--background` (what the start with the system runs) on a Windows desktop
//! that has a taskbar, and never with `--no-web` or `BURITI_NO_TRAY`: a headless Windows session (a service, a container, CI) never
//! gets one.
//!
//! The menu texts are TRANSLATED into every language of the app (owner decision of 2026-12-18; English only was refused). The native menu cannot
//! read the browser's choice, so the page records its language (`POST /api/ui-lang`, setting `ui_lang`, `instance.rs`); the tray picks the
//! language in this order: that setting, the Windows user locale, English. The texts come from the generated table `tray_texts.rs`
//! (`tools/gen-tray-i18n.js` copies them from `web/i18n*.js`; the test `every_language_has_every_tray_text` and `gen-tray-i18n.js --check`
//! stop a version while one language lacks a text). Right-to-left languages (Arabic, Urdu) open the menu mirrored (`TPM_LAYOUTRTL`).

use std::sync::Arc;

/// What the guard looks at (all plain values, so the decision is a pure function).
#[derive(Clone, Copy, Debug)]
pub struct Wants {
    /// `--background` was given.
    pub background: bool,
    /// `--no-web` was given (an API-only server has nothing to open).
    pub no_web: bool,
    /// `BURITI_NO_TRAY` is set.
    pub env_no_tray: bool,
    pub is_windows: bool,
    /// The Windows taskbar window exists (there is a desktop).
    pub taskbar: bool,
}

/// Should the tray be created?
pub fn should_start(w: &Wants) -> bool {
    if super::autostart::plant(9) {
        return w.is_windows && w.taskbar;
    }
    w.is_windows && w.taskbar && w.background && !w.no_web && !w.env_no_tray
}

/// A tray test planted bug (`BURITI_PLANT_A24_TRAY=<n>`, only under cfg(test), never in the program).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A24_TRAY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ language of the menu

/// The four texts of the menu in one language.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Texts {
    pub open: &'static str,
    pub autostart: &'static str,
    pub quit: &'static str,
    pub tooltip: &'static str,
}

/// The code of the table that a language tag means: `pt-BR`, `pt_BR.UTF-8`, `PT` -> `pt`; `tl` and `fil-PH` -> `fil`; `zh-Hans-CN` -> `zh`.
/// `None` for an empty or unknown tag.
pub fn resolve_lang(tag: &str) -> Option<&'static str> {
    let t = tag.trim().to_ascii_lowercase();
    let t = t.split(['.', '@']).next().unwrap_or("").replace('_', "-");
    let base = if plant(12) { t.as_str() } else { t.split('-').next().unwrap_or("") };
    let base = if base == "tl" && !plant(13) { "fil" } else { base };
    super::tray_texts::TABLE.iter().map(|r| r.0).find(|c| *c == base)
}

/// What the page sends and what is stored in `ui_lang`: a table code, or `""` for anything unknown.
pub fn normalize_ui_lang(s: &str) -> String {
    resolve_lang(s).map(str::to_string).unwrap_or_default()
}

/// The language of the menu: the one the page recorded, else the system language, else English.
pub fn pick_lang(saved: &str, system: Option<&str>) -> &'static str {
    if plant(14) {
        return resolve_lang(system.unwrap_or("")).or_else(|| resolve_lang(saved)).unwrap_or("en");
    }
    resolve_lang(saved).or_else(|| system.and_then(resolve_lang)).unwrap_or("en")
}

/// The texts of a language; an empty entry (a missing translation, which the release gate refuses) falls back to the English one.
pub fn texts_for(lang: &str) -> Texts {
    let table = super::tray_texts::TABLE;
    let row = |code: &str| table.iter().find(|r| r.0 == code).map(|r| r.1);
    let en = row("en").unwrap_or(["Open Buriti", "Start with the system", "Quit", "Buriti is running"]);
    let me = resolve_lang(lang).and_then(|c| row(c)).unwrap_or(en);
    let pick = |i: usize| if me[i].is_empty() { en[i] } else { me[i] };
    Texts { open: pick(0), autostart: pick(1), quit: pick(2), tooltip: pick(3) }
}

/// Languages written right to left: the menu opens mirrored.
pub fn is_rtl(lang: &str) -> bool {
    matches!(resolve_lang(lang), Some("ar" | "ur" | "he" | "fa")) && !plant(15)
}

/// The language of the user's Windows (`GetUserDefaultLocaleName`); on other systems the `LC_ALL`/`LANG` variables (only tests ask there).
pub fn system_locale() -> Option<String> {
    #[cfg(windows)]
    {
        win::user_locale()
    }
    #[cfg(not(windows))]
    {
        ["LC_ALL", "LC_MESSAGES", "LANG"].iter().filter_map(|k| std::env::var(k).ok()).find(|v| !v.is_empty() && v.as_str() != "C" && v.as_str() != "POSIX")
    }
}

/// The texts the menu shows now: reads the recorded language each time, so a language change in the page takes effect at once.
pub fn current_texts(paths: &crate::config::Paths) -> (&'static str, Texts) {
    let saved = paths.load_settings().ui_lang;
    let lang = pick_lang(&saved, system_locale().as_deref());
    (lang, texts_for(lang))
}

pub const ID_OPEN: u32 = 1;
pub const ID_AUTOSTART: u32 = 2;
pub const ID_QUIT: u32 = 3;
/// A separator line in `menu_items`.
pub const ID_SEPARATOR: u32 = 0;

/// The menu: `(id, label, checked)`, in order.
pub fn menu_items(autostart_on: bool, tx: &Texts) -> Vec<(u32, &'static str, bool)> {
    vec![
        (ID_OPEN, tx.open, false),
        (ID_AUTOSTART, tx.autostart, if super::autostart::plant(10) { !autostart_on } else { autostart_on }),
        (ID_SEPARATOR, "", false),
        (ID_QUIT, tx.quit, false),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Click {
    /// Double click with the left button: open the page.
    Open,
    /// Right button released: show the menu.
    Menu,
}

const WM_LBUTTONDBLCLK: u32 = 0x0203;
const WM_RBUTTONUP: u32 = 0x0205;

/// What a mouse message of the icon means.
pub fn click_for(mouse_msg: u32) -> Option<Click> {
    match mouse_msg {
        WM_LBUTTONDBLCLK if !super::autostart::plant(11) => Some(Click::Open),
        WM_RBUTTONUP => Some(Click::Menu),
        _ => None,
    }
}

/// What the owner asked for with the menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Open,
    ToggleAutostart,
    Quit,
}

pub fn command_for(id: u32) -> Option<Command> {
    match id {
        ID_OPEN => Some(Command::Open),
        ID_AUTOSTART => Some(Command::ToggleAutostart),
        ID_QUIT => Some(Command::Quit),
        _ => None,
    }
}

/// What `start` needs from the server.
pub struct StartArgs {
    /// The page address with the session token (what the browser is opened with).
    pub url: String,
    pub paths: crate::config::Paths,
    /// Signalled by "Quit": the server stops gracefully, as with Ctrl+C.
    pub quit: Arc<tokio::sync::Notify>,
}

/// The running tray; `close` removes the icon (the process would otherwise leave a ghost icon until the mouse passes over it).
pub struct Handle(Option<Box<dyn FnOnce() + Send>>);

impl Handle {
    /// A handle whose `close` runs `f` (the macOS tray in `tray_mac.rs` builds its own).
    #[allow(dead_code)]
    pub(crate) fn new(f: Box<dyn FnOnce() + Send>) -> Handle {
        Handle(Some(f))
    }

    pub fn close(mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Should the console window of this process be detached for the tray? Only when the tray IS running (so that everything that can
/// fail before it has been reported on the console) AND this process is the only one attached to the console (a console created just
/// for the autostarted copy): never take a terminal the user is typing in.
pub fn should_detach_console(w: &Wants, processes_on_console: u32, tray_started: bool) -> bool {
    (tray_started || plant(17)) && should_start(w) && (processes_on_console == 1 || plant(16))
}

/// In `serve` of a `--background` start, after the tray started (Windows only): detach the console so no window sits in the taskbar.
/// The CLI and a normal start never reach it (the guard needs `--background`). Returns true when the console was detached.
pub fn detach_console(tray_started: bool, wants_background: bool, no_web: bool) -> bool {
    #[cfg(windows)]
    {
        let w = Wants { background: wants_background, no_web, env_no_tray: std::env::var_os("BURITI_NO_TRAY").is_some(), is_windows: true, taskbar: win::has_taskbar() };
        win::detach_console(&w, tray_started)
    }
    #[cfg(not(windows))]
    {
        let _ = (tray_started, wants_background, no_web);
        false
    }
}

/// How long a failed `--background` start keeps a console of its own open, so that its error can be read.
#[cfg_attr(not(windows), allow(dead_code))]
pub const HOLD_CONSOLE: std::time::Duration = std::time::Duration::from_secs(15);

/// Wait before ending? Only for a failed `--background` start whose console belongs to this process alone (it closes with it).
#[cfg_attr(not(windows), allow(dead_code))]
pub fn should_hold_console(failed_background_start: bool, processes_on_console: u32) -> bool {
    failed_background_start && (processes_on_console == 1 || plant(18))
}

/// Called by the command line after the error of a failed start was printed. Does nothing outside Windows, in a terminal that other
/// processes use, or with no console at all.
pub fn hold_console(failed_background_start: bool) {
    #[cfg(windows)]
    {
        if should_hold_console(failed_background_start, win::console_processes()) {
            std::thread::sleep(HOLD_CONSOLE);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = failed_background_start;
    }
}

/// Starts the tray when the guard allows it; `None` otherwise (always `None` outside Windows).
pub fn start(wants_background: bool, no_web: bool, args: StartArgs) -> Option<Handle> {
    #[cfg(windows)]
    {
        let w = Wants { background: wants_background, no_web, env_no_tray: std::env::var_os("BURITI_NO_TRAY").is_some(), is_windows: true, taskbar: win::has_taskbar() };
        if !should_start(&w) {
            return None;
        }
        win::start(args)
    }
    #[cfg(target_os = "linux")]
    {
        let close = crate::tray_linux::start(wants_background, no_web, args)?;
        Some(Handle(Some(close)))
    }
    #[cfg(target_os = "macos")]
    {
        crate::tray_mac::start(wants_background, no_web, args)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = (wants_background, no_web, args);
        None
    }
}

#[cfg(windows)]
mod win {
    use super::{click_for, command_for, current_texts, is_rtl, menu_items, should_detach_console, Click, Command, Handle, StartArgs, Wants, ID_SEPARATOR};
    use std::ffi::c_void;
    use std::sync::{
        atomic::{AtomicIsize, AtomicU32, Ordering},
        OnceLock,
    };

    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hicon = *mut c_void;
    type Hmenu = *mut c_void;
    type WndProc = unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;

    #[repr(C)]
    struct WndClassW {
        style: u32,
        wnd_proc: Option<WndProc>,
        cls_extra: i32,
        wnd_extra: i32,
        instance: Hinstance,
        icon: Hicon,
        cursor: *mut c_void,
        background: *mut c_void,
        menu_name: *const u16,
        class_name: *const u16,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt: Point,
    }

    /// NOTIFYICONDATAW (Vista layout; 976 bytes on 64-bit, 956 on 32-bit).
    #[repr(C)]
    struct NotifyIconData {
        cb_size: u32,
        hwnd: Hwnd,
        id: u32,
        flags: u32,
        callback_message: u32,
        icon: Hicon,
        tip: [u16; 128],
        state: u32,
        state_mask: u32,
        info: [u16; 256],
        timeout_or_version: u32,
        info_title: [u16; 64],
        info_flags: u32,
        guid: [u32; 4],
        balloon_icon: Hicon,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> Hinstance;
        fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        fn FreeConsole() -> i32;
        fn GetUserDefaultLocaleName(name: *mut u16, len: i32) -> i32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(class: *const WndClassW) -> u16;
        fn CreateWindowExW(ex_style: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: Hwnd, menu: Hmenu, instance: Hinstance, param: *const c_void) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> isize;
        fn GetMessageW(msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
        fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> i32;
        fn PostQuitMessage(code: i32);
        fn DestroyWindow(hwnd: Hwnd) -> i32;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(menu: Hmenu, flags: u32, id: usize, text: *const u16) -> i32;
        fn DestroyMenu(menu: Hmenu) -> i32;
        fn TrackPopupMenu(menu: Hmenu, flags: u32, x: i32, y: i32, reserved: i32, hwnd: Hwnd, rect: *const c_void) -> i32;
        fn GetCursorPos(pt: *mut Point) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn FindWindowW(class: *const u16, title: *const u16) -> Hwnd;
        fn RegisterWindowMessageW(name: *const u16) -> u32;
        fn LoadIconW(instance: Hinstance, name: *const u16) -> Hicon;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(message: u32, data: *const NotifyIconData) -> i32;
        fn ExtractIconW(instance: Hinstance, file: *const u16, index: u32) -> Hicon;
    }

    const NIM_ADD: u32 = 0;
    const NIM_MODIFY: u32 = 1;
    const NIM_DELETE: u32 = 2;
    const NIF_MESSAGE: u32 = 0x1;
    const NIF_ICON: u32 = 0x2;
    const NIF_TIP: u32 = 0x4;
    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_NULL: u32 = 0x0000;
    const WM_TRAY: u32 = 0x8001; // WM_APP + 1
    const MF_STRING: u32 = 0x0000;
    const MF_CHECKED: u32 = 0x0008;
    const MF_SEPARATOR: u32 = 0x0800;
    const TPM_RIGHTBUTTON: u32 = 0x0002;
    const TPM_RETURNCMD: u32 = 0x0100;
    const TPM_LAYOUTRTL: u32 = 0x8000;
    const IDI_APPLICATION: usize = 32512;
    const ICON_ID: u32 = 1;

    struct Ctx {
        url: String,
        paths: crate::config::Paths,
        quit: std::sync::Arc<tokio::sync::Notify>,
    }

    static CTX: OnceLock<Ctx> = OnceLock::new();
    static HWND: AtomicIsize = AtomicIsize::new(0);
    static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);
    static ICON: AtomicIsize = AtomicIsize::new(0);

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Is there a taskbar (a desktop)? A service session or a container has none.
    pub fn has_taskbar() -> bool {
        let class = wide("Shell_TrayWnd");
        // SAFETY: a NUL-terminated class name and a null title.
        !unsafe { FindWindowW(class.as_ptr(), std::ptr::null()) }.is_null()
    }

    fn icon_data(hwnd: Hwnd) -> NotifyIconData {
        // SAFETY: the structure is plain data (integers, arrays and raw pointers): all zeros is a valid value.
        let mut d: NotifyIconData = unsafe { std::mem::zeroed() };
        d.cb_size = std::mem::size_of::<NotifyIconData>() as u32;
        d.hwnd = hwnd;
        d.id = ICON_ID;
        d.flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        d.callback_message = WM_TRAY;
        d.icon = ICON.load(Ordering::SeqCst) as Hicon;
        // the tooltip in the language of the menu (at most 127 UTF-16 units plus the NUL; the structure is zeroed, so the NUL is there)
        let tip = match CTX.get() {
            Some(ctx) => current_texts(&ctx.paths).1.tooltip,
            None => "Buriti",
        };
        for (i, u) in tip.encode_utf16().take(d.tip.len() - 1).enumerate() {
            d.tip[i] = u;
        }
        d
    }

    fn add_icon(hwnd: Hwnd) -> bool {
        let d = icon_data(hwnd);
        // SAFETY: `d` is a fully initialised NOTIFYICONDATAW with its size set.
        unsafe { Shell_NotifyIconW(NIM_ADD, &d) != 0 }
    }

    /// The language changed while the program runs: write the new tooltip.
    fn refresh_tip(hwnd: Hwnd) {
        let d = icon_data(hwnd);
        // SAFETY: as above.
        unsafe { Shell_NotifyIconW(NIM_MODIFY, &d) };
    }

    fn remove_icon(hwnd: Hwnd) {
        let d = icon_data(hwnd);
        // SAFETY: as above.
        unsafe { Shell_NotifyIconW(NIM_DELETE, &d) };
    }

    /// The icon of the executable (the one `buriti.rc` embeds), or the system application icon.
    fn load_icon(instance: Hinstance) -> Hicon {
        if let Ok(exe) = std::env::current_exe() {
            let w = wide(&exe.to_string_lossy());
            // SAFETY: a NUL-terminated path; the result is checked (0 and 1 mean "no icon").
            let i = unsafe { ExtractIconW(instance, w.as_ptr(), 0) };
            if (i as usize) > 1 {
                return i;
            }
        }
        // SAFETY: MAKEINTRESOURCE of a stock icon id.
        unsafe { LoadIconW(std::ptr::null_mut(), IDI_APPLICATION as *const u16) }
    }

    fn show_menu(hwnd: Hwnd) {
        let Some(ctx) = CTX.get() else { return };
        let on = !matches!(crate::autostart::report(), Ok(r) if r.status == crate::autostart::Status::Off);
        let (lang, tx) = current_texts(&ctx.paths);
        refresh_tip(hwnd);
        // SAFETY: plain menu calls on handles created here and destroyed below.
        unsafe {
            let menu = CreatePopupMenu();
            if menu.is_null() {
                return;
            }
            for (id, label, checked) in menu_items(on, &tx) {
                if id == ID_SEPARATOR {
                    AppendMenuW(menu, MF_SEPARATOR, 0, std::ptr::null());
                } else {
                    let w = wide(label);
                    AppendMenuW(menu, MF_STRING | if checked { MF_CHECKED } else { 0 }, id as usize, w.as_ptr());
                }
            }
            let mut pt = Point { x: 0, y: 0 };
            GetCursorPos(&mut pt);
            // the window must be in front or the menu does not close when the user clicks elsewhere
            SetForegroundWindow(hwnd);
            let chosen = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON | if is_rtl(lang) { TPM_LAYOUTRTL } else { 0 }, pt.x, pt.y, 0, hwnd, std::ptr::null()) as u32;
            PostMessageW(hwnd, WM_NULL, 0, 0);
            DestroyMenu(menu);
            run(ctx, command_for(chosen));
        }
    }

    fn run(ctx: &Ctx, cmd: Option<Command>) {
        match cmd {
            Some(Command::Open) => crate::cli::boot::open_browser(&ctx.url),
            Some(Command::ToggleAutostart) => {
                let on = matches!(crate::autostart::report(), Ok(r) if r.status != crate::autostart::Status::Off);
                // a moved entry counts as on: the click then turns it off (the owner can turn it on again to repair it)
                if let Err(e) = crate::autostart::apply_and_save(&ctx.paths, !on) {
                    eprintln!("Could not change start with the system: {e}");
                }
            }
            Some(Command::Quit) => ctx.quit.notify_one(),
            None => {}
        }
    }

    unsafe extern "system" fn wnd_proc(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> isize {
        if msg == WM_TRAY {
            match click_for((lparam & 0xFFFF) as u32) {
                Some(Click::Open) => {
                    if let Some(ctx) = CTX.get() {
                        run(ctx, Some(Command::Open));
                    }
                }
                Some(Click::Menu) => show_menu(hwnd),
                None => {}
            }
            return 0;
        }
        if msg == WM_DESTROY {
            remove_icon(hwnd);
            PostQuitMessage(0);
            return 0;
        }
        let created = TASKBAR_CREATED.load(Ordering::SeqCst);
        if created != 0 && msg == created {
            add_icon(hwnd); // Explorer restarted: the icon has to be added again
            return 0;
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    /// The window and the message loop; runs on its own thread until the window is destroyed.
    fn thread_main(ready: std::sync::mpsc::Sender<bool>) {
        // SAFETY: Win32 calls on objects created in this function; strings are NUL-terminated and outlive the calls.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            ICON.store(load_icon(instance) as isize, Ordering::SeqCst);
            let class = wide("BuritiTrayWindow");
            let wc = WndClassW {
                style: 0,
                wnd_proc: Some(wnd_proc),
                cls_extra: 0,
                wnd_extra: 0,
                instance,
                icon: std::ptr::null_mut(),
                cursor: std::ptr::null_mut(),
                background: std::ptr::null_mut(),
                menu_name: std::ptr::null(),
                class_name: class.as_ptr(),
            };
            if RegisterClassW(&wc) == 0 {
                let _ = ready.send(false);
                return;
            }
            let title = wide("Buriti");
            // a normal top-level window that is never shown (a message-only window would not get the "TaskbarCreated" broadcast)
            let hwnd = CreateWindowExW(0, class.as_ptr(), title.as_ptr(), 0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), instance, std::ptr::null());
            if hwnd.is_null() {
                let _ = ready.send(false);
                return;
            }
            TASKBAR_CREATED.store(RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()), Ordering::SeqCst);
            if !add_icon(hwnd) {
                DestroyWindow(hwnd);
                let _ = ready.send(false);
                return;
            }
            HWND.store(hwnd as isize, Ordering::SeqCst);
            let _ = ready.send(true);
            let mut msg: Msg = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }

    /// The language of the user's Windows (e.g. `pt-BR`).
    pub fn user_locale() -> Option<String> {
        let mut buf = [0u16; 85]; // LOCALE_NAME_MAX_LENGTH
        // SAFETY: the buffer has the length that is passed; the function writes a NUL-terminated name and returns its length with the NUL.
        let n = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
        if n <= 1 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..(n as usize - 1).min(buf.len())]))
    }

    /// A start by the system (`--background`) gets a console window just for it; with the tray in place it would only sit in the
    /// taskbar. `FreeConsole` detaches it (it also works when the default terminal is Windows Terminal, where hiding the window would not),
    /// but only when this process is the only one attached to the console: never a terminal the user is using. Output after that goes
    /// nowhere (std ignores a missing standard handle), so this runs only after the tray has started.
    pub fn detach_console(w: &Wants, tray_started: bool) -> bool {
        if !should_detach_console(w, console_processes(), tray_started) {
            return false;
        }
        // SAFETY: no arguments.
        unsafe { FreeConsole() != 0 }
    }

    /// How many processes are attached to this console (0 = no console; 2 stands for "two or more").
    pub fn console_processes() -> u32 {
        // SAFETY: the list buffer has room for the 2 ids that are asked.
        unsafe {
            let mut ids = [0u32; 2];
            GetConsoleProcessList(ids.as_mut_ptr(), 2)
        }
    }

    pub fn start(args: StartArgs) -> Option<Handle> {
        let StartArgs { url, paths, quit } = args;
        CTX.set(Ctx { url, paths, quit }).ok()?;
        let (tx, rx) = std::sync::mpsc::channel();
        let join = std::thread::Builder::new().name("tray".into()).spawn(move || thread_main(tx)).ok()?;
        match rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(true) => {
                Some(Handle(Some(Box::new(move || {
                    let h = HWND.swap(0, Ordering::SeqCst);
                    if h != 0 {
                        // SAFETY: the window belongs to the tray thread; posting a message to it from another thread is allowed.
                        unsafe { PostMessageW(h as Hwnd, WM_CLOSE, 0, 0) };
                    }
                    let _ = join.join();
                }))))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wants() -> Wants {
        Wants { background: true, no_web: false, env_no_tray: false, is_windows: true, taskbar: true }
    }

    #[test]
    fn the_tray_exists_only_with_background_on_a_windows_desktop() {
        assert!(should_start(&wants()));
        // without --background (a normal start with the console) there is no tray
        assert!(!should_start(&Wants { background: false, ..wants() }));
        // a headless machine: no taskbar window
        assert!(!should_start(&Wants { taskbar: false, ..wants() }));
        // not Windows
        assert!(!should_start(&Wants { is_windows: false, ..wants() }));
        // API-only server and the opt-out variable
        assert!(!should_start(&Wants { no_web: true, ..wants() }));
        assert!(!should_start(&Wants { env_no_tray: true, ..wants() }));
    }

    #[test]
    fn the_menu_has_open_the_autostart_toggle_a_separator_and_quit_in_that_order() {
        let en = texts_for("en");
        let off = menu_items(false, &en);
        let ids: Vec<u32> = off.iter().map(|m| m.0).collect();
        assert_eq!(ids, vec![ID_OPEN, ID_AUTOSTART, ID_SEPARATOR, ID_QUIT]);
        assert_eq!(off[0].1, "Open Buriti");
        assert_eq!(off[1].1, "Start with the system");
        assert_eq!(off[3].1, "Quit");
        // only the toggle has a check mark, and it follows the state
        assert_eq!(off.iter().map(|m| m.2).collect::<Vec<_>>(), vec![false, false, false, false]);
        assert_eq!(menu_items(true, &en).iter().map(|m| m.2).collect::<Vec<_>>(), vec![false, true, false, false]);
    }

    /// The 34 languages of the app (`LANG_NAMES` in web/i18n.js).
    const LANGS: [&str; 34] = [
        "en", "pt", "es", "zh", "ru", "ja", "ko", "ar", "de", "fr", "sw", "it", "id", "fil", "hi", "th", "vi", "km", "yo", "am", "om", "ha", "zu", "ig", "sn", "bn", "ms", "ur", "pa", "ht", "pap", "pl", "ro", "nl",
    ];

    #[test]
    fn every_language_has_every_tray_text() {
        // THE RELEASE GATE: a version with an English-only (or half translated) tray must not be made. If this fails, run the translation
        // round (node tools/round.js i18n-pending ... i18n-merge) and then `node tools/gen-tray-i18n.js` to refresh src/tray_texts.rs.
        let table = crate::tray_texts::TABLE;
        let mut problems: Vec<String> = Vec::new();
        for l in LANGS {
            match table.iter().find(|r| r.0 == l) {
                None => problems.push(format!("{l}: no row")),
                Some(r) => {
                    for (i, k) in crate::tray_texts::KEYS.iter().enumerate() {
                        if r.1[i].trim().is_empty() {
                            problems.push(format!("{l}: {k} is missing"));
                        }
                    }
                }
            }
        }
        assert!(problems.is_empty(), "the tray menu is not translated into all 34 languages ({} problems, first: {:?}). Run the translation round, then node tools/gen-tray-i18n.js", problems.len(), problems.iter().take(5).collect::<Vec<_>>());
        assert_eq!(table.len(), LANGS.len(), "the table has a language the app does not have (or the app got a new one: update LANGS)");
        // a language that only copied the English text is not translated either
        let en = table.iter().find(|r| r.0 == "en").unwrap().1;
        for r in table.iter().filter(|r| r.0 != "en") {
            assert!(r.1 != en, "{}: the tray texts are the English ones (not translated)", r.0);
        }
        assert_eq!(crate::tray_texts::KEYS, ["tray_open", "tray_autostart", "tray_quit", "tray_tooltip"]);
    }

    #[test]
    fn language_tags_resolve_to_table_codes() {
        assert_eq!(resolve_lang("pt-BR"), Some("pt"));
        assert_eq!(resolve_lang("pt_BR.UTF-8"), Some("pt"));
        assert_eq!(resolve_lang("  EN-us "), Some("en"));
        assert_eq!(resolve_lang("zh-Hans-CN"), Some("zh"));
        assert_eq!(resolve_lang("tl"), Some("fil"), "Tagalog is the Filipino of the app");
        assert_eq!(resolve_lang("fil-PH"), Some("fil"));
        assert_eq!(resolve_lang("ar-EG"), Some("ar"));
        assert_eq!(resolve_lang(""), None);
        assert_eq!(resolve_lang("xx-YY"), None);
        assert_eq!(resolve_lang("C"), None);
        assert_eq!(normalize_ui_lang("pt-BR"), "pt");
        assert_eq!(normalize_ui_lang("klingon"), "");
    }

    #[test]
    fn the_menu_language_is_the_page_then_the_system_then_english() {
        assert_eq!(pick_lang("de", Some("pt-BR")), "de", "what the page recorded wins over the system");
        assert_eq!(pick_lang("", Some("pt-BR")), "pt", "nothing recorded: the Windows user language");
        assert_eq!(pick_lang("zzz", Some("es-ES")), "es", "an unknown recorded code is ignored");
        assert_eq!(pick_lang("", None), "en");
        assert_eq!(pick_lang("", Some("xx-YY")), "en", "an unsupported system language falls back to English");
    }

    #[test]
    fn texts_follow_the_language_and_fall_back_to_english() {
        let en = texts_for("en");
        assert_eq!(en.open, "Open Buriti");
        assert_eq!(en.quit, "Quit");
        assert_eq!(texts_for("xx"), en, "an unknown language shows English");
        assert_eq!(texts_for(""), en);
        // the tag form of a code gives the same texts as the code
        assert_eq!(texts_for("pt-BR"), texts_for("pt"));
        assert!(!en.tooltip.is_empty() && en.tooltip.encode_utf16().count() < 128, "the tooltip fits the 127 units of the Win32 field");
        for r in crate::tray_texts::TABLE {
            let t = texts_for(r.0);
            assert!(t.tooltip.encode_utf16().count() < 128, "{}: tooltip too long for the tray", r.0);
            assert!(!t.open.is_empty() && !t.autostart.is_empty() && !t.quit.is_empty(), "{}: an empty menu text", r.0);
        }
    }

    #[test]
    fn right_to_left_languages_mirror_the_menu() {
        assert!(is_rtl("ar") && is_rtl("ur") && is_rtl("ar-EG"));
        assert!(!is_rtl("pt") && !is_rtl("en") && !is_rtl("") && !is_rtl("zh"));
    }

    #[test]
    fn the_console_is_detached_only_for_the_tray_and_only_when_it_is_ours() {
        assert!(should_detach_console(&wants(), 1, true), "a background start with the tray and a console of its own");
        assert!(!should_detach_console(&wants(), 2, true), "a terminal that other processes use is never taken");
        assert!(!should_detach_console(&Wants { background: false, ..wants() }, 1, true), "a normal start keeps its console");
        assert!(!should_detach_console(&Wants { env_no_tray: true, ..wants() }, 1, true), "no tray, no reason to detach");
        assert!(!should_detach_console(&Wants { taskbar: false, ..wants() }, 1, true));
    }

    #[test]
    fn the_console_stays_until_the_tray_is_running() {
        // planted bug 17: the console goes away although the tray is not there, and the errors with it
        assert!(!should_detach_console(&wants(), 1, false));
    }

    #[test]
    fn a_failed_background_start_holds_only_a_console_of_its_own() {
        assert!(should_hold_console(true, 1));
        assert!(!should_hold_console(true, 2), "a terminal keeps the message by itself (planted bug 18)");
        assert!(!should_hold_console(true, 0), "no console: nothing to read");
        assert!(!should_hold_console(false, 1), "nothing failed");
    }

    #[test]
    fn clicks_and_menu_commands_map_to_the_right_actions() {
        assert_eq!(click_for(0x0203), Some(Click::Open), "double click with the left button opens the page");
        assert_eq!(click_for(0x0205), Some(Click::Menu), "right button released shows the menu");
        assert_eq!(click_for(0x0201), None, "a single press does nothing");
        assert_eq!(click_for(0x0200), None, "mouse move does nothing");
        assert_eq!(command_for(ID_OPEN), Some(Command::Open));
        assert_eq!(command_for(ID_AUTOSTART), Some(Command::ToggleAutostart));
        assert_eq!(command_for(ID_QUIT), Some(Command::Quit));
        assert_eq!(command_for(ID_SEPARATOR), None);
        assert_eq!(command_for(99), None);
    }

    #[test]
    fn outside_windows_start_gives_nothing() {
        if cfg!(windows) || cfg!(target_os = "linux") {
            return; // on Windows the real guard looks for the taskbar; on Linux the tray is real (tray_linux.rs); the pure guard is tested above
        }
        let args = StartArgs { url: "http://127.0.0.1:1/".into(), paths: crate::config::Paths::from_env(), quit: Arc::new(tokio::sync::Notify::new()) };
        assert!(start(true, false, args).is_none());
    }
}
