//! Start with the system (ROADMAP 22, round a24): the program starts by itself when the user logs in, with `--background` (the
//! server WITHOUT opening the browser; on Windows also the tray icon, `tray.rs`).
//!
//! No dependency and nothing for the user to install:
//! * Windows: a value `Buriti` in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` (functions declared by hand against
//!   `advapi32`, the same way `child_guard.rs` and `cli/sigint.rs` declare theirs: `windows-sys` is only a transitive crate here and
//!   no Cargo.toml change is needed).
//! * macOS: a LaunchAgent file `~/Library/LaunchAgents/ai.buriti.app.plist` (`RunAtLoad`).
//! * Linux: an XDG autostart file `~/.config/autostart/buriti.desktop` (or under `$XDG_CONFIG_HOME`).
//!
//! Everything that decides something is a pure function (render the value or file, parse it back, compare with the executable that
//! runs now) over a small `Backend` trait that only stores one text; the real backends are a few lines each and the tests use a
//! memory one and temp folders (paths are injected).

use std::path::{Path, PathBuf};

use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::server::Shared;

/// The flag the registered command passes: start the server without opening the browser.
pub const BACKGROUND_ARG: &str = "--background";
/// The name of the registry value (Windows).
pub const REG_VALUE: &str = "Buriti";
/// The LaunchAgent label (macOS).
pub const AGENT_LABEL: &str = "ai.buriti.app";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The text of the `Run` registry value: a command line.
    WinRun,
    /// A LaunchAgent property list.
    Plist,
    /// An XDG `.desktop` file.
    Desktop,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::WinRun => "registry",
            Kind::Plist => "launchagent",
            Kind::Desktop => "xdg",
        }
    }
}

// ------------------------------------------------------------------------------------------------ pure: render and parse

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&apos;")
}

fn xml_unescape(s: &str) -> String {
    // `&amp;` last, so that "&amp;lt;" becomes "&lt;" and not "<"
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// The Windows `Run` value: the quoted executable and the flag.
pub fn render_win_run(exe: &Path) -> Result<String, String> {
    let s = exe.to_string_lossy();
    if s.contains('"') || s.contains('\0') || s.contains('\n') || s.contains('\r') {
        return Err("the executable path has a character that cannot be written in the Run key".into());
    }
    if plant(1) {
        return Ok(format!("{s} {BACKGROUND_ARG}"));
    }
    Ok(format!("\"{s}\" {BACKGROUND_ARG}"))
}

/// The executable of a `Run` value written by `render_win_run` (also accepts an unquoted path ending in the flag); `None` for any
/// other command.
pub fn parse_win_run(raw: &str) -> Option<PathBuf> {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix('"') {
        let (exe, after) = rest.split_once('"')?;
        return (after.trim() == BACKGROUND_ARG && !exe.is_empty()).then(|| PathBuf::from(exe));
    }
    let exe = t.strip_suffix(BACKGROUND_ARG)?.trim_end();
    (!exe.is_empty() && !exe.contains('"')).then(|| PathBuf::from(exe))
}

/// The LaunchAgent plist.
pub fn render_plist(exe: &Path) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n  <key>Label</key>\n  <string>{AGENT_LABEL}</string>\n  <key>ProgramArguments</key>\n  <array>\n    <string>{}</string>\n    <string>{BACKGROUND_ARG}</string>\n  </array>\n  <key>RunAtLoad</key>\n  <true/>\n</dict>\n</plist>\n",
        xml_escape(&exe.to_string_lossy())
    )
}

/// The executable of a plist written by `render_plist`: the first `ProgramArguments` string, when the second one is the flag.
pub fn parse_plist(raw: &str) -> Option<PathBuf> {
    let after = raw.split_once("<key>ProgramArguments</key>")?.1;
    let arr = after.split_once("<array>")?.1.split_once("</array>")?.0;
    let mut items = Vec::new();
    let mut rest = arr;
    while let Some((_, tail)) = rest.split_once("<string>") {
        let (body, next) = tail.split_once("</string>")?;
        items.push(if plant(2) { body.to_string() } else { xml_unescape(body) });
        rest = next;
    }
    (items.len() == 2 && items[1] == BACKGROUND_ARG && !items[0].is_empty()).then(|| PathBuf::from(&items[0]))
}

/// `Exec=` of the XDG desktop entry: the path is always quoted; inside the quotes `"`, `` ` ``, `$` and `\` take a backslash and `%`
/// is doubled (field codes); the whole value then takes the string-level escape of the file (every `\` doubled).
pub fn desktop_exec(exe: &Path) -> String {
    let mut quoted = String::from("\"");
    for c in exe.to_string_lossy().chars() {
        match c {
            '"' | '`' | '$' | '\\' => {
                quoted.push('\\');
                quoted.push(c);
            }
            '%' if !plant(4) => quoted.push_str("%%"),
            _ => quoted.push(c),
        }
    }
    quoted.push('"');
    let line = format!("{quoted} {BACKGROUND_ARG}");
    line.replace('\\', "\\\\")
}

pub fn render_desktop(exe: &Path) -> String {
    format!("[Desktop Entry]\nType=Application\nName=Buriti\nComment=Local AI models\nExec={}\nTerminal=false\nX-GNOME-Autostart-enabled=true\n", desktop_exec(exe))
}

/// The words of an `Exec` value (after the string-level unescape): whitespace separates, double quotes group, a backslash inside the
/// quotes takes the next character literally, `%%` is a `%`.
fn split_exec(s: &str) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut quoted = false;
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if quoted {
            match c {
                '\\' => cur.push(it.next()?),
                '"' => quoted = false,
                '%' if it.peek() == Some(&'%') => {
                    it.next();
                    cur.push('%');
                }
                _ => cur.push(c),
            }
        } else if c == '"' {
            quoted = true;
            in_word = true;
        } else if c.is_whitespace() {
            if in_word {
                out.push(std::mem::take(&mut cur));
                in_word = false;
            }
        } else {
            cur.push(c);
            in_word = true;
        }
    }
    if quoted {
        return None;
    }
    if in_word {
        out.push(cur);
    }
    Some(out)
}

/// The executable of a desktop entry written by `render_desktop`.
pub fn parse_desktop(raw: &str) -> Option<PathBuf> {
    let line = raw.lines().find_map(|l| l.strip_prefix("Exec="))?;
    // string-level unescape: `\\` is a backslash (the other escapes of the format are not written by us)
    let unescaped = line.replace("\\\\", "\\");
    let words = split_exec(&unescaped)?;
    (words.len() == 2 && words[1] == BACKGROUND_ARG && !words[0].is_empty()).then(|| PathBuf::from(&words[0]))
}

pub fn render(kind: Kind, exe: &Path) -> Result<String, String> {
    match kind {
        Kind::WinRun => render_win_run(exe),
        Kind::Plist => Ok(render_plist(exe)),
        Kind::Desktop => Ok(render_desktop(exe)),
    }
}

pub fn parse(kind: Kind, raw: &str) -> Option<PathBuf> {
    match kind {
        Kind::WinRun => parse_win_run(raw),
        Kind::Plist => parse_plist(raw),
        Kind::Desktop => parse_desktop(raw),
    }
}

/// `~/Library/LaunchAgents/ai.buriti.app.plist`
pub fn launch_agent_path(home: &Path) -> PathBuf {
    home.join("Library").join("LaunchAgents").join(format!("{AGENT_LABEL}.plist"))
}

/// `$XDG_CONFIG_HOME/autostart/buriti.desktop` (only when the variable is an absolute path, as the XDG rules say), else
/// `~/.config/autostart/buriti.desktop`; `None` when neither is known.
pub fn xdg_autostart_path(xdg_config_home: Option<&str>, home: Option<&Path>) -> Option<PathBuf> {
    // The XDG rule is about POSIX paths: "absolute" means it starts with a slash, whatever the host system is (`Path::is_absolute` says no
    // to `/data/cfg` on Windows), and the string is built with slashes so the rule gives the same answer on every host.
    let base = match xdg_config_home.map(str::trim).filter(|s| !s.is_empty() && (s.starts_with('/') || plant(5))) {
        Some(x) => x.trim_end_matches('/').to_string(),
        None => format!("{}/.config", home?.to_string_lossy().trim_end_matches('/')),
    };
    Some(PathBuf::from(format!("{base}/autostart/buriti.desktop")))
}

/// Are two executable paths the same file? Windows paths ignore case and the kind of slash.
pub fn same_exe(a: &Path, b: &Path) -> bool {
    if cfg!(windows) {
        let n = |p: &Path| p.to_string_lossy().replace('/', "\\").to_lowercase();
        n(a) == n(b)
    } else {
        a == b
    }
}

// ------------------------------------------------------------------------------------------------ state over a backend

/// Where the one text lives (the registry value, the plist or the desktop file).
pub trait Backend {
    fn kind(&self) -> Kind;
    /// The stored text, `None` when nothing is registered.
    fn read_raw(&self) -> Result<Option<String>, String>;
    fn write_raw(&self, text: &str) -> Result<(), String>;
    /// Removes the entry; nothing registered is not an error.
    fn remove_raw(&self) -> Result<(), String>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Nothing registered.
    Off,
    /// Registered for the executable that runs now.
    On,
    /// Registered, but for another executable (the program was moved or replaced) or for a command that is not ours (`None`): the
    /// registered start would not run this program; "fix" writes the entry again.
    Moved(Option<PathBuf>),
}

pub fn status(b: &dyn Backend, current_exe: &Path) -> Result<Status, String> {
    Ok(match b.read_raw()? {
        None => Status::Off,
        Some(raw) => match parse(b.kind(), &raw) {
            Some(p) if same_exe(&p, current_exe) || plant(3) => Status::On,
            other => Status::Moved(other),
        },
    })
}

/// Registers (or repairs) the start with the system for `exe`.
pub fn enable(b: &dyn Backend, exe: &Path) -> Result<(), String> {
    let text = render(b.kind(), exe)?;
    b.write_raw(&text)
}

pub fn disable(b: &dyn Backend) -> Result<(), String> {
    b.remove_raw()
}

/// A file backend (macOS plist, Linux desktop entry). The path is injected.
pub struct FileBackend {
    pub path: PathBuf,
    pub kind: Kind,
}

impl Backend for FileBackend {
    fn kind(&self) -> Kind {
        self.kind
    }
    fn read_raw(&self) -> Result<Option<String>, String> {
        match std::fs::read_to_string(&self.path) {
            Ok(s) => Ok(Some(s)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("cannot read {}: {e}", self.path.display())),
        }
    }
    fn write_raw(&self, text: &str) -> Result<(), String> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        crate::fsafe::write_atomic(&self.path, text.as_bytes()).map_err(|e| format!("cannot write {}: {e}", self.path.display()))
    }
    fn remove_raw(&self) -> Result<(), String> {
        if plant(7) {
            return Ok(());
        }
        match std::fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("cannot remove {}: {e}", self.path.display())),
        }
    }
}

/// The backend of this system, `None` where there is none (other Unix systems without XDG paths, or no home folder).
pub fn default_backend() -> Option<Box<dyn Backend>> {
    #[cfg(windows)]
    {
        Some(Box::new(winreg::RegBackend))
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        Some(Box::new(FileBackend { path: launch_agent_path(&home), kind: Kind::Plist }))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let home = std::env::var_os("HOME").map(PathBuf::from);
        let path = xdg_autostart_path(std::env::var("XDG_CONFIG_HOME").ok().as_deref(), home.as_deref())?;
        Some(Box::new(FileBackend { path, kind: Kind::Desktop }))
    }
    #[cfg(not(any(windows, unix)))]
    {
        None
    }
}

// ------------------------------------------------------------------------------------------------ Windows registry

#[cfg(windows)]
mod winreg {
    use super::{Backend, Kind, REG_VALUE};
    use std::ffi::c_void;

    type Hkey = isize;
    const HKEY_CURRENT_USER: Hkey = 0x8000_0001u32 as i32 as isize;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const KEY_SET_VALUE: u32 = 0x0002;
    const REG_SZ: u32 = 1;
    const ERROR_SUCCESS: i32 = 0;
    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const ERROR_MORE_DATA: i32 = 234;
    const SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(key: Hkey, sub: *const u16, reserved: u32, class: *const u16, options: u32, sam: u32, security: *const c_void, out: *mut Hkey, disposition: *mut u32) -> i32;
        fn RegSetValueExW(key: Hkey, name: *const u16, reserved: u32, kind: u32, data: *const u8, len: u32) -> i32;
        fn RegQueryValueExW(key: Hkey, name: *const u16, reserved: *const u32, kind: *mut u32, data: *mut u8, len: *mut u32) -> i32;
        fn RegDeleteValueW(key: Hkey, name: *const u16) -> i32;
        fn RegCloseKey(key: Hkey) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Opens (creating when needed) the Run key of the current user.
    fn open() -> Result<Hkey, String> {
        let sub = wide(SUBKEY);
        let mut key: Hkey = 0;
        let mut disp: u32 = 0;
        // SAFETY: valid NUL-terminated UTF-16 strings and out-pointers to live locals.
        let r = unsafe { RegCreateKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, std::ptr::null(), 0, KEY_QUERY_VALUE | KEY_SET_VALUE, std::ptr::null(), &mut key, &mut disp) };
        if r == ERROR_SUCCESS {
            Ok(key)
        } else {
            Err(format!("cannot open the Run key (Windows error {r})"))
        }
    }

    pub struct RegBackend;

    impl Backend for RegBackend {
        fn kind(&self) -> Kind {
            Kind::WinRun
        }
        fn read_raw(&self) -> Result<Option<String>, String> {
            let key = open()?;
            let name = wide(REG_VALUE);
            let mut kind: u32 = 0;
            let mut len: u32 = 0;
            // SAFETY: the first call only asks for the size (null data pointer).
            let r = unsafe { RegQueryValueExW(key, name.as_ptr(), std::ptr::null(), &mut kind, std::ptr::null_mut(), &mut len) };
            let out = if r == ERROR_FILE_NOT_FOUND {
                Ok(None)
            } else if r != ERROR_SUCCESS && r != ERROR_MORE_DATA {
                Err(format!("cannot read the Run value (Windows error {r})"))
            } else if kind != REG_SZ {
                Ok(Some(String::new())) // something else than text: not ours, reported as a foreign command
            } else {
                let mut buf = vec![0u8; len as usize + 2];
                let mut got = buf.len() as u32;
                // SAFETY: `buf` has `got` bytes.
                let r2 = unsafe { RegQueryValueExW(key, name.as_ptr(), std::ptr::null(), &mut kind, buf.as_mut_ptr(), &mut got) };
                if r2 != ERROR_SUCCESS {
                    Err(format!("cannot read the Run value (Windows error {r2})"))
                } else {
                    let units: Vec<u16> = buf[..got as usize].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|u| *u != 0).collect();
                    Ok(Some(String::from_utf16_lossy(&units)))
                }
            };
            // SAFETY: `key` was opened above.
            unsafe { RegCloseKey(key) };
            out
        }
        fn write_raw(&self, text: &str) -> Result<(), String> {
            let key = open()?;
            let name = wide(REG_VALUE);
            let data = wide(text);
            let bytes = data.len() * 2;
            // SAFETY: `data` is a NUL-terminated UTF-16 buffer of `bytes` bytes.
            let r = unsafe { RegSetValueExW(key, name.as_ptr(), 0, REG_SZ, data.as_ptr().cast(), bytes as u32) };
            // SAFETY: `key` was opened above.
            unsafe { RegCloseKey(key) };
            if r == ERROR_SUCCESS {
                Ok(())
            } else {
                Err(format!("cannot write the Run value (Windows error {r})"))
            }
        }
        fn remove_raw(&self) -> Result<(), String> {
            let key = open()?;
            let name = wide(REG_VALUE);
            // SAFETY: valid key and NUL-terminated name.
            let r = unsafe { RegDeleteValueW(key, name.as_ptr()) };
            // SAFETY: `key` was opened above.
            unsafe { RegCloseKey(key) };
            if r == ERROR_SUCCESS || r == ERROR_FILE_NOT_FOUND {
                Ok(())
            } else {
                Err(format!("cannot remove the Run value (Windows error {r})"))
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the program's own calls

/// What the screen, the CLI and the tray show: the state of the real system entry for the executable that runs now.
#[derive(Clone, Debug)]
pub struct Report {
    pub supported: bool,
    pub kind: Option<Kind>,
    pub status: Status,
    pub exe: PathBuf,
}

pub fn report() -> Result<Report, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this executable: {e}"))?;
    match default_backend() {
        None => Ok(Report { supported: false, kind: None, status: Status::Off, exe }),
        Some(b) => {
            let status = status(b.as_ref(), &exe)?;
            Ok(Report { supported: true, kind: Some(b.kind()), status, exe })
        }
    }
}

/// Switches the system entry (`on` also repairs a moved one) and returns the new state.
pub fn apply(on: bool) -> Result<Report, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot find this executable: {e}"))?;
    let b = default_backend().ok_or_else(|| "start with the system is not available on this system".to_string())?;
    if on {
        enable(b.as_ref(), &exe)?;
    } else {
        disable(b.as_ref())?;
    }
    report()
}

/// `apply` plus the saved setting (the settings file is the record of what the owner asked for).
pub fn apply_and_save(paths: &crate::config::Paths, on: bool) -> Result<Report, String> {
    let r = apply(on)?;
    let mut s = paths.load_settings();
    s.autostart = on;
    paths.save_settings(&s).map_err(|e| e.to_string())?;
    Ok(r)
}

pub fn report_json(r: &Report, setting: bool) -> Value {
    let (state, registered) = match &r.status {
        Status::Off => ("off", None),
        Status::On => ("on", None),
        Status::Moved(p) => ("moved", p.as_ref().map(|p| p.display().to_string())),
    };
    json!({
        "supported": r.supported,
        "kind": r.kind.map(Kind::as_str),
        "state": state,
        "enabled": state != "off",
        "setting": setting,
        "registered": registered,
        "exe": r.exe.display().to_string(),
        "flag": BACKGROUND_ARG,
    })
}

/// A line for the console at start when the owner asked for the start with the system and the entry points elsewhere.
pub fn startup_warning(setting: bool) -> Option<String> {
    if !setting {
        return None;
    }
    match report() {
        Ok(Report { supported: true, status: Status::Moved(_), .. }) => Some("Warning: start with the system is on but registered for another copy of Buriti; turn it off and on again in Settings (or run `buriti autostart on`).".into()),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ routes

pub fn routes() -> Router<Shared> {
    Router::new().route("/autostart", get(get_state).post(post_state))
}

type ApiErr = (StatusCode, String);

fn fail(e: String) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, crate::errcode::coded("err_autostart", &[&e], format!("Could not change start with the system: {e}")))
}

async fn get_state(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let setting = st.settings.read().await.autostart;
    Ok(Json(report_json(&report().map_err(fail)?, setting)))
}

#[derive(Deserialize)]
struct Body {
    enabled: bool,
}

async fn post_state(State(st): State<Shared>, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    let r = apply_and_save(&st.paths, b.enabled).map_err(fail)?;
    st.settings.write().await.autostart = b.enabled;
    Ok(Json(report_json(&r, b.enabled)))
}

// ------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A24_AUTOSTART").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Mem {
        kind: Kind,
        text: RefCell<Option<String>>,
    }
    impl Backend for Mem {
        fn kind(&self) -> Kind {
            self.kind
        }
        fn read_raw(&self) -> Result<Option<String>, String> {
            Ok(self.text.borrow().clone())
        }
        fn write_raw(&self, t: &str) -> Result<(), String> {
            *self.text.borrow_mut() = Some(t.to_string());
            Ok(())
        }
        fn remove_raw(&self) -> Result<(), String> {
            *self.text.borrow_mut() = None;
            Ok(())
        }
    }

    fn odd_paths() -> Vec<PathBuf> {
        vec![
            PathBuf::from("/usr/local/bin/buriti"),
            PathBuf::from("/srv/ana maria/My Apps/buriti"),
            PathBuf::from("/opt/a&b <c>/it's \"x\" $HOME `y` 100%/buriti"),
            PathBuf::from("/opt/back\\slash/buriti"),
        ]
    }

    #[test]
    fn windows_command_quotes_a_path_with_spaces_and_reads_it_back() {
        let exe = Path::new("C:\\Program Files\\Ana Maria\\My Apps\\buriti.exe");
        let raw = render_win_run(exe).unwrap();
        assert_eq!(raw, "\"C:\\Program Files\\Ana Maria\\My Apps\\buriti.exe\" --background");
        assert_eq!(parse_win_run(&raw).as_deref(), Some(exe));
        // an unquoted value (written by hand) is accepted when it ends with the flag; other commands are not ours
        assert_eq!(parse_win_run("C:\\x\\buriti.exe --background").as_deref(), Some(Path::new("C:\\x\\buriti.exe")));
        assert_eq!(parse_win_run("\"C:\\x\\buriti.exe\""), None);
        assert_eq!(parse_win_run("\"C:\\x\\buriti.exe\" --other"), None);
        assert_eq!(parse_win_run(""), None);
        assert!(render_win_run(Path::new("C:\\bad\"name\\buriti.exe")).is_err());
    }

    #[test]
    fn plist_round_trips_awkward_paths_and_is_well_formed() {
        for exe in odd_paths() {
            let xml = render_plist(&exe);
            assert_eq!(parse_plist(&xml).as_deref(), Some(exe.as_path()), "{exe:?}");
        }
        let xml = render_plist(Path::new("/Applications/Buriti App/buriti"));
        assert!(xml.contains("<key>RunAtLoad</key>\n  <true/>"));
        assert!(xml.contains("<string>ai.buriti.app</string>"));
        assert!(xml.contains("<string>--background</string>"));
        assert!(xml.contains("<string>/Applications/Buriti App/buriti</string>"), "a path with spaces needs no quoting inside the plist");
        // no flag = not ours
        assert_eq!(parse_plist("<key>ProgramArguments</key><array><string>/x</string></array>"), None);
        assert_eq!(parse_plist("nothing"), None);
    }

    #[test]
    fn desktop_entry_quotes_the_path_and_round_trips_awkward_paths() {
        for exe in odd_paths() {
            let text = render_desktop(&exe);
            assert!(text.starts_with("[Desktop Entry]\n"));
            assert_eq!(parse_desktop(&text).as_deref(), Some(exe.as_path()), "{exe:?}");
        }
        let e = desktop_exec(Path::new("/srv/ana maria/buriti"));
        assert_eq!(e, "\"/srv/ana maria/buriti\" --background");
        // the format asks for a doubled backslash on top of the quoting backslash: a literal backslash is four of them
        assert_eq!(desktop_exec(Path::new("/a\\b")), "\"/a\\\\\\\\b\" --background");
        assert_eq!(desktop_exec(Path::new("/100%/x")), "\"/100%%/x\" --background");
        assert_eq!(parse_desktop("[Desktop Entry]\nExec=/usr/bin/other\n"), None);
        assert_eq!(parse_desktop("[Desktop Entry]\nExec=\"/unterminated --background\n"), None);
    }

    #[test]
    fn the_autostart_paths_follow_the_xdg_and_launchagent_rules() {
        let home = Path::new("/srv/user");
        assert_eq!(launch_agent_path(home), PathBuf::from("/srv/user/Library/LaunchAgents/ai.buriti.app.plist"));
        assert_eq!(xdg_autostart_path(None, Some(home)), Some(PathBuf::from("/srv/user/.config/autostart/buriti.desktop")));
        assert_eq!(xdg_autostart_path(Some(""), Some(home)), Some(PathBuf::from("/srv/user/.config/autostart/buriti.desktop")));
        assert_eq!(xdg_autostart_path(Some("relative/dir"), Some(home)), Some(PathBuf::from("/srv/user/.config/autostart/buriti.desktop")));
        assert_eq!(xdg_autostart_path(Some("/data/cfg"), Some(home)), Some(PathBuf::from("/data/cfg/autostart/buriti.desktop")));
        assert_eq!(xdg_autostart_path(None, None), None);
    }

    #[test]
    fn status_says_off_on_or_moved_and_enable_repairs_a_moved_entry() {
        for kind in [Kind::WinRun, Kind::Plist, Kind::Desktop] {
            let b = Mem { kind, text: RefCell::new(None) };
            let here = Path::new("/apps/buriti/buriti");
            let there = Path::new("/apps/old copy/buriti");
            assert_eq!(status(&b, here).unwrap(), Status::Off);
            enable(&b, here).unwrap();
            assert_eq!(status(&b, here).unwrap(), Status::On, "{kind:?}");
            // the program was moved: the entry still points at the old place
            let moved = status(&b, there).unwrap();
            assert_eq!(moved, Status::Moved(Some(here.to_path_buf())), "{kind:?}");
            // a command that is not ours is reported as moved without a path
            *b.text.borrow_mut() = Some("something else".into());
            assert_eq!(status(&b, here).unwrap(), Status::Moved(None), "{kind:?}");
            // the fix writes it again for the executable that runs now
            enable(&b, there).unwrap();
            assert_eq!(status(&b, there).unwrap(), Status::On);
            disable(&b).unwrap();
            assert_eq!(status(&b, there).unwrap(), Status::Off);
            disable(&b).unwrap(); // nothing registered is not an error
        }
    }

    #[test]
    fn the_file_backend_writes_reads_and_removes_in_an_injected_folder() {
        let dir = std::env::temp_dir().join(format!("buriti-autostart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let exe = Path::new("/opt/my apps/buriti");
        for (kind, rel) in [(Kind::Plist, "Library/LaunchAgents/ai.buriti.app.plist"), (Kind::Desktop, ".config/autostart/buriti.desktop")] {
            let b = FileBackend { path: dir.join(rel), kind };
            assert_eq!(status(&b, exe).unwrap(), Status::Off);
            enable(&b, exe).unwrap(); // creates the missing folders
            assert!(dir.join(rel).is_file());
            assert_eq!(status(&b, exe).unwrap(), Status::On);
            disable(&b).unwrap();
            assert!(!dir.join(rel).exists());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_exe_ignores_case_only_on_windows() {
        assert!(same_exe(Path::new("/a/b"), Path::new("/a/b")));
        assert!(!same_exe(Path::new("/a/b"), Path::new("/a/c")));
        if cfg!(windows) {
            assert!(same_exe(Path::new("C:\\Apps\\Buriti.exe"), Path::new("c:/apps/buriti.exe")));
        } else {
            assert!(!same_exe(Path::new("/a/B"), Path::new("/a/b")));
        }
    }

    #[test]
    fn the_setting_is_off_by_default_and_survives_a_round_trip() {
        let d = crate::config::Settings::default();
        assert!(!d.autostart);
        let old: crate::config::Settings = serde_json::from_str("{}").unwrap();
        assert!(!old.autostart, "a settings file from before this setting has it off");
        let on: crate::config::Settings = serde_json::from_str("{\"autostart\":true}").unwrap();
        assert!(on.autostart);
        let back: crate::config::Settings = serde_json::from_str(&serde_json::to_string(&on).unwrap()).unwrap();
        assert!(back.autostart);
        assert!(on.sanitize().unwrap().autostart, "sanitize keeps it");
    }

    #[test]
    fn the_report_json_names_the_state_and_the_old_path() {
        let exe = PathBuf::from("/x/buriti");
        let mk = |status| Report { supported: true, kind: Some(Kind::Desktop), status, exe: exe.clone() };
        let off = report_json(&mk(Status::Off), false);
        assert_eq!((off["state"].as_str(), off["enabled"].as_bool()), (Some("off"), Some(false)));
        let on = report_json(&mk(Status::On), true);
        assert_eq!((on["state"].as_str(), on["enabled"].as_bool(), on["kind"].as_str()), (Some("on"), Some(true), Some("xdg")));
        let moved = report_json(&mk(Status::Moved(Some(PathBuf::from("/old/buriti")))), true);
        assert_eq!((moved["state"].as_str(), moved["registered"].as_str(), moved["enabled"].as_bool()), (Some("moved"), Some("/old/buriti"), Some(true)));
        let none = report_json(&Report { supported: false, kind: None, status: Status::Off, exe }, false);
        assert_eq!(none["supported"].as_bool(), Some(false));
    }
}
