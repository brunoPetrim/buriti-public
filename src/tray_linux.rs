//! The tray icon on LINUX (round a25): a StatusNotifierItem on the session D-Bus, the protocol KDE Plasma, XFCE, Cinnamon, MATE, LXQt and
//! (with the AppIndicator extension) GNOME show. The same menu as the Windows tray (`tray.rs`): "Open Buriti", "Start with the system"
//! (a check mark) and "Quit", the same four texts in the 34 languages (`tray_texts.rs`, chosen by `tray::current_texts`).
//!
//! NO crate and NO system library (no GTK, no libayatana-appindicator, no libdbus, no libsystemd): the D-Bus wire protocol is written by
//! hand in `dbus_wire.rs` over a `UnixStream`. The icon is an ARGB32 pixmap drawn in code (`icon_pixmap`), so no image file and no decoder.
//!
//! Layout of this file: the PURE part (the model, the answers to the method calls, the menu, the pixmap) compiles and is tested on every
//! platform; only `io` (the socket, the thread, the actions) is Linux only.
//!
//! The tray exists only with `--background`, with a graphical session (`DISPLAY` or `WAYLAND_DISPLAY`), without `--no-web` and without
//! `BURITI_NO_TRAY`. If there is no session bus or no StatusNotifierWatcher (a desktop without a tray host, GNOME without the extension),
//! the app goes on WITHOUT a tray and writes ONE English line; it never panics and never blocks the start (5 s at most).
//!
//! The menu is a `com.canonical.dbusmenu` object (what every host asks for); a click on the icon (`Activate`) opens the page.
//!
//! A host that is not there yet (autostart at login before the panel) or restarts: the thread listens for `NameOwnerChanged` of the
//! watcher and registers again. A change of language or of "Start with the system" (made in the page or the CLI) is announced with
//! `LayoutUpdated` and `NewToolTip`; the state is looked at every `POLL`.
#![allow(dead_code)]

use crate::dbus_wire::{plant, Message, Val, FLAG_NO_REPLY, METHOD_CALL, SIGNAL};
use crate::tray::{command_for, is_rtl, menu_items, texts_for, Command, Texts, ID_SEPARATOR};

pub const ITEM_PATH: &str = "/StatusNotifierItem";
pub const MENU_PATH: &str = "/MenuBar";
pub const SNI_IFACE: &str = "org.kde.StatusNotifierItem";
pub const MENU_IFACE: &str = "com.canonical.dbusmenu";
pub const WATCHER_NAME: &str = "org.kde.StatusNotifierWatcher";
pub const WATCHER_PATH: &str = "/StatusNotifierWatcher";
const PROPS_IFACE: &str = "org.freedesktop.DBus.Properties";
const INTRO_IFACE: &str = "org.freedesktop.DBus.Introspectable";
const PEER_IFACE: &str = "org.freedesktop.DBus.Peer";
const BUS_NAME: &str = "org.freedesktop.DBus";
/// The bus tells us (and nobody else is asked to) when a StatusNotifierWatcher takes or leaves its name.
pub const WATCHER_MATCH: &str = "type='signal',sender='org.freedesktop.DBus',path='/org/freedesktop/DBus',interface='org.freedesktop.DBus',member='NameOwnerChanged',arg0='org.kde.StatusNotifierWatcher'";

/// A planted test bug of round a28 (`BURITI_PLANT_A28_TRAY=<n>`, only under cfg(test), never in the program).
#[cfg(test)]
fn plant28(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A28_TRAY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant28(_n: u32) -> bool {
    false
}

const E_UNKNOWN_METHOD: &str = "org.freedesktop.DBus.Error.UnknownMethod";
const E_UNKNOWN_OBJECT: &str = "org.freedesktop.DBus.Error.UnknownObject";
const E_UNKNOWN_IFACE: &str = "org.freedesktop.DBus.Error.UnknownInterface";
const E_UNKNOWN_PROP: &str = "org.freedesktop.DBus.Error.UnknownProperty";
const E_INVALID_ARGS: &str = "org.freedesktop.DBus.Error.InvalidArgs";
const E_READONLY: &str = "org.freedesktop.DBus.Error.PropertyReadOnly";

/// The menu id of the separator (the root of a dbusmenu is 0, so the separator of `tray::menu_items`, whose id is 0, cannot keep it).
pub const MENU_SEP_ID: i32 = 100;

/// Should the tray be created? (pure: the facts are gathered by the caller)
pub fn should_start(background: bool, no_web: bool, env_no_tray: bool, has_display: bool) -> bool {
    if plant(5) {
        return background && !env_no_tray && has_display;
    }
    background && !no_web && !env_no_tray && has_display
}

/// What the answers depend on: the language, the texts, the state of "Start with the system" and the menu revision.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub lang: &'static str,
    pub texts: Texts,
    pub autostart_on: bool,
    pub revision: u32,
}

impl Model {
    /// English, autostart off (used for the introspection text and by the tests).
    pub fn plain() -> Model {
        Model { lang: "en", texts: texts_for("en"), autostart_on: false, revision: 1 }
    }
}

// ------------------------------------------------------------------------------------------------ the icon

const GREEN: (u8, u8, u8) = (0x2E, 0x7D, 0x32);

/// A round icon in the project green with a white dot in the middle, `size` x `size` pixels, ARGB32 as the StatusNotifierItem wants it:
/// the bytes of each pixel are A, R, G, B (network order); the edge is anti-aliased. The alpha is NOT premultiplied: KDE's own library
/// converts to `QImage::Format_ARGB32` (straight alpha) before sending, so a premultiplied pixmap would get dark edges.
pub fn icon_pixmap(size: u32) -> Vec<u8> {
    let n = size as usize;
    let mut out = Vec::with_capacity(n * n * 4);
    let c = n as f32 / 2.0;
    let r = c - 0.5;
    for y in 0..n {
        for x in 0..n {
            let (dx, dy) = (x as f32 + 0.5 - c, y as f32 + 0.5 - c);
            let d = (dx * dx + dy * dy).sqrt();
            let cover = (r - d + 0.5).clamp(0.0, 1.0);
            let dot = (r * 0.3 - d + 0.5).clamp(0.0, 1.0);
            let scale = if plant28(1) { cover } else { 1.0 };
            let mix = |g: u8| ((g as f32 + (255.0 - g as f32) * dot) * scale).round() as u8;
            out.extend_from_slice(&[(cover * 255.0).round() as u8, mix(GREEN.0), mix(GREEN.1), mix(GREEN.2)]);
        }
    }
    out
}

fn pixmap_val(sizes: &[u32]) -> Val {
    Val::Array("(iiay)".into(), sizes.iter().map(|s| Val::Struct(vec![Val::I32(*s as i32), Val::I32(*s as i32), Val::Array("y".into(), icon_pixmap(*s).into_iter().map(Val::Byte).collect())])).collect())
}

fn dict(props: Vec<(String, Val)>) -> Val {
    Val::Array("{sv}".into(), props.into_iter().map(|(k, v)| Val::Dict(Box::new(Val::Str(k)), Box::new(Val::variant(v)))).collect())
}

fn p(k: &str, v: Val) -> (String, Val) {
    (k.to_string(), v)
}

// ------------------------------------------------------------------------------------------------ properties

/// The properties of `org.kde.StatusNotifierItem`.
pub fn item_props(m: &Model) -> Vec<(String, Val)> {
    let none = || Val::Array("(iiay)".into(), vec![]);
    vec![
        p("Category", Val::s("ApplicationStatus")),
        p("Id", Val::s("buriti")),
        p("Title", Val::s("Buriti")),
        p("Status", Val::s("Active")),
        p("WindowId", Val::I32(0)),
        p("IconThemePath", Val::s("")),
        p("IconName", Val::s("")),
        p("IconPixmap", pixmap_val(&[22, 44])),
        p("OverlayIconName", Val::s("")),
        p("OverlayIconPixmap", none()),
        p("AttentionIconName", Val::s("")),
        p("AttentionIconPixmap", none()),
        p("AttentionMovieName", Val::s("")),
        p("ToolTip", Val::Struct(vec![Val::s(""), none(), Val::s("Buriti"), Val::s(m.texts.tooltip)])),
        p("ItemIsMenu", Val::Bool(false)),
        p("Menu", Val::Path(MENU_PATH.into())),
    ]
}

/// The properties of `com.canonical.dbusmenu` itself.
pub fn menu_root_props(m: &Model) -> Vec<(String, Val)> {
    vec![p("Version", Val::U32(3)), p("TextDirection", Val::s(if is_rtl(m.lang) { "rtl" } else { "ltr" })), p("Status", Val::s("normal")), p("IconThemePath", Val::Array("s".into(), vec![]))]
}

// ------------------------------------------------------------------------------------------------ the menu

/// dbusmenu reads an underscore as a mnemonic marker; a literal underscore is written twice.
pub fn escape_label(s: &str) -> String {
    s.replace('_', "__")
}

struct Item {
    id: i32,
    props: Vec<(String, Val)>,
}

fn items(m: &Model) -> Vec<Item> {
    menu_items(m.autostart_on, &m.texts)
        .into_iter()
        .map(|(id, label, checked)| {
            if id == ID_SEPARATOR {
                Item { id: if plant(7) { 0 } else { MENU_SEP_ID }, props: vec![p("type", Val::s("separator"))] }
            } else {
                let mut props = vec![p("label", Val::Str(escape_label(label))), p("enabled", Val::Bool(true)), p("visible", Val::Bool(true))];
                if id == crate::tray::ID_AUTOSTART {
                    props.push(p("toggle-type", Val::s("checkmark")));
                    props.push(p("toggle-state", Val::I32((checked != plant(6)) as i32)));
                }
                Item { id: id as i32, props }
            }
        })
        .collect()
}

fn node(id: i32, props: Vec<(String, Val)>, children: Vec<Val>) -> Val {
    Val::Struct(vec![Val::I32(id), dict(props), Val::Array("v".into(), children)])
}

fn root_node(m: &Model) -> Val {
    node(0, vec![p("children-display", Val::s("submenu"))], items(m).into_iter().map(|it| Val::variant(node(it.id, it.props, vec![]))).collect())
}

/// The menu action of a click on item `id` (a separator and the root do nothing).
fn click_command(id: i32) -> Option<Command> {
    if id <= 0 || id == MENU_SEP_ID {
        return None;
    }
    command_for(id as u32)
}

// ------------------------------------------------------------------------------------------------ answering calls

type Fail = (&'static str, String);

/// What `dispatch` decided: the messages to send back and the action the owner asked for.
#[derive(Debug, Default)]
pub struct Outcome {
    pub replies: Vec<Message>,
    pub command: Option<Command>,
}

fn arg<'a>(args: &'a [Val], i: usize) -> Result<&'a Val, Fail> {
    args.get(i).ok_or((E_INVALID_ARGS, format!("argument {i} is missing")))
}

fn arg_str(args: &[Val], i: usize) -> Result<&str, Fail> {
    arg(args, i)?.as_str().ok_or((E_INVALID_ARGS, format!("argument {i} is not a string")))
}

fn arg_i32(args: &[Val], i: usize) -> Result<i32, Fail> {
    arg(args, i)?.as_i32().ok_or((E_INVALID_ARGS, format!("argument {i} is not an int32")))
}

fn props_for(m: &Model, path: &str, iface: &str) -> Result<Vec<(String, Val)>, Fail> {
    match (path, iface) {
        (ITEM_PATH, SNI_IFACE) => Ok(item_props(m)),
        (MENU_PATH, MENU_IFACE) => Ok(menu_root_props(m)),
        _ => Err((E_UNKNOWN_IFACE, format!("{path} has no interface {iface}"))),
    }
}

fn introspection(path: &str) -> String {
    const HEAD: &str = "<!DOCTYPE node PUBLIC \"-//freedesktop//DTD D-BUS Object Introspection 1.0//EN\" \"http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd\">\n<node>\n";
    let m = Model::plain();
    let prop_xml = |props: Vec<(String, Val)>| props.iter().map(|(k, v)| format!("    <property name=\"{k}\" type=\"{}\" access=\"read\"/>\n", match v { Val::Variant(i) => i.sig(), other => other.sig() })).collect::<String>();
    let common = "  <interface name=\"org.freedesktop.DBus.Introspectable\">\n    <method name=\"Introspect\"><arg type=\"s\" direction=\"out\"/></method>\n  </interface>\n  <interface name=\"org.freedesktop.DBus.Properties\">\n    <method name=\"Get\"><arg type=\"s\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/><arg type=\"v\" direction=\"out\"/></method>\n    <method name=\"GetAll\"><arg type=\"s\" direction=\"in\"/><arg type=\"a{sv}\" direction=\"out\"/></method>\n  </interface>\n";
    match path {
        ITEM_PATH => format!(
            "{HEAD}  <interface name=\"{SNI_IFACE}\">\n{}    <method name=\"Activate\"><arg type=\"i\" direction=\"in\"/><arg type=\"i\" direction=\"in\"/></method>\n    <method name=\"SecondaryActivate\"><arg type=\"i\" direction=\"in\"/><arg type=\"i\" direction=\"in\"/></method>\n    <method name=\"ContextMenu\"><arg type=\"i\" direction=\"in\"/><arg type=\"i\" direction=\"in\"/></method>\n    <method name=\"Scroll\"><arg type=\"i\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/></method>\n    <method name=\"ProvideXdgActivationToken\"><arg type=\"s\" direction=\"in\"/></method>\n    <signal name=\"NewToolTip\"/>\n  </interface>\n{common}</node>\n",
            prop_xml(item_props(&m))
        ),
        MENU_PATH => format!(
            "{HEAD}  <interface name=\"{MENU_IFACE}\">\n{}    <method name=\"GetLayout\"><arg type=\"i\" direction=\"in\"/><arg type=\"i\" direction=\"in\"/><arg type=\"as\" direction=\"in\"/><arg type=\"u\" direction=\"out\"/><arg type=\"(ia{{sv}}av)\" direction=\"out\"/></method>\n    <method name=\"GetGroupProperties\"><arg type=\"ai\" direction=\"in\"/><arg type=\"as\" direction=\"in\"/><arg type=\"a(ia{{sv}})\" direction=\"out\"/></method>\n    <method name=\"GetProperty\"><arg type=\"i\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/><arg type=\"v\" direction=\"out\"/></method>\n    <method name=\"Event\"><arg type=\"i\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/><arg type=\"v\" direction=\"in\"/><arg type=\"u\" direction=\"in\"/></method>\n    <method name=\"EventGroup\"><arg type=\"a(isvu)\" direction=\"in\"/><arg type=\"ai\" direction=\"out\"/></method>\n    <method name=\"AboutToShow\"><arg type=\"i\" direction=\"in\"/><arg type=\"b\" direction=\"out\"/></method>\n    <method name=\"AboutToShowGroup\"><arg type=\"ai\" direction=\"in\"/><arg type=\"ai\" direction=\"out\"/><arg type=\"ai\" direction=\"out\"/></method>\n    <signal name=\"LayoutUpdated\"><arg type=\"u\"/><arg type=\"i\"/></signal>\n  </interface>\n{common}</node>\n",
            prop_xml(menu_root_props(&m))
        ),
        _ => format!("{HEAD}  <node name=\"StatusNotifierItem\"/>\n  <node name=\"MenuBar\"/>\n</node>\n"),
    }
}

fn menu_method(m: &Model, member: &str, args: &[Val], cmd: &mut Option<Command>) -> Result<Vec<Val>, Fail> {
    match member {
        "GetLayout" => {
            let parent = arg_i32(args, 0)?;
            let layout = if parent == 0 {
                root_node(m)
            } else {
                let it = items(m).into_iter().find(|it| it.id == parent).ok_or((E_INVALID_ARGS, format!("no menu item {parent}")))?;
                node(it.id, it.props, vec![])
            };
            Ok(vec![Val::U32(m.revision), layout])
        }
        "GetGroupProperties" => {
            let ids: Vec<i32> = match arg(args, 0)? {
                Val::Array(_, v) => v.iter().filter_map(|x| x.as_i32()).collect(),
                _ => return Err((E_INVALID_ARGS, "argument 0 is not an array".into())),
            };
            let out = items(m).into_iter().filter(|it| ids.is_empty() || ids.contains(&it.id)).map(|it| Val::Struct(vec![Val::I32(it.id), dict(it.props)])).collect();
            Ok(vec![Val::Array("(ia{sv})".into(), out)])
        }
        "GetProperty" => {
            let id = arg_i32(args, 0)?;
            let name = arg_str(args, 1)?;
            let it = items(m).into_iter().find(|it| it.id == id).ok_or((E_INVALID_ARGS, format!("no menu item {id}")))?;
            let v = it.props.into_iter().find(|(k, _)| k == name).ok_or((E_INVALID_ARGS, format!("no property {name}")))?;
            Ok(vec![Val::variant(v.1)])
        }
        "Event" => {
            let id = arg_i32(args, 0)?;
            if arg_str(args, 1)? == "clicked" {
                *cmd = click_command(id);
            }
            Ok(vec![])
        }
        "EventGroup" => {
            if let Val::Array(_, evs) = arg(args, 0)? {
                for e in evs {
                    if let Val::Struct(f) = e {
                        if f.get(1).and_then(|v| v.as_str()) == Some("clicked") && cmd.is_none() {
                            *cmd = f.first().and_then(|v| v.as_i32()).and_then(click_command);
                        }
                    }
                }
            }
            Ok(vec![Val::Array("i".into(), vec![])])
        }
        "AboutToShow" => Ok(vec![Val::Bool(false)]),
        "AboutToShowGroup" => Ok(vec![Val::Array("i".into(), vec![]), Val::Array("i".into(), vec![])]),
        _ => Err((E_UNKNOWN_METHOD, format!("no method {MENU_IFACE}.{member}"))),
    }
}

fn route(m: &Model, path: &str, iface: &str, member: &str, args: &[Val], cmd: &mut Option<Command>) -> Result<Vec<Val>, Fail> {
    if path != ITEM_PATH && path != MENU_PATH && path != "/" {
        return Err((E_UNKNOWN_OBJECT, format!("no object at {path}")));
    }
    match (iface, member) {
        (PEER_IFACE, "Ping") => Ok(vec![]),
        (INTRO_IFACE, "Introspect") => Ok(vec![Val::Str(introspection(path))]),
        (PROPS_IFACE, "Get") => {
            let (i, n) = (arg_str(args, 0)?, arg_str(args, 1)?);
            let found = props_for(m, path, i)?.into_iter().find(|(k, _)| k == n);
            found.map(|(_, v)| vec![Val::variant(v)]).ok_or((E_UNKNOWN_PROP, format!("no property {n} on {i}")))
        }
        (PROPS_IFACE, "GetAll") => Ok(vec![dict(props_for(m, path, arg_str(args, 0)?)?)]),
        (PROPS_IFACE, "Set") => Err((E_READONLY, "the properties are read only".into())),
        (SNI_IFACE, _) if path == ITEM_PATH => match member {
            "Activate" | "SecondaryActivate" => {
                if !plant(8) {
                    *cmd = Some(Command::Open);
                }
                Ok(vec![])
            }
            // the host draws the dbusmenu itself (`Menu`, `ItemIsMenu` false); ProvideXdgActivationToken is KDE's call before Activate
            "ContextMenu" | "Scroll" | "ProvideXdgActivationToken" => Ok(vec![]),
            _ => Err((E_UNKNOWN_METHOD, format!("no method {SNI_IFACE}.{member}"))),
        },
        (MENU_IFACE, _) if path == MENU_PATH => menu_method(m, member, args, cmd),
        _ => Err((E_UNKNOWN_METHOD, format!("no method {iface}.{member} at {path}"))),
    }
}

fn next_serial(s: &mut u32) -> u32 {
    *s = s.wrapping_add(1).max(1);
    *s
}

/// Answers one incoming message. Only method calls get an answer; a call with the "no reply" flag still runs its action but gets none.
pub fn dispatch(m: &Model, call: &Message, serial: &mut u32) -> Outcome {
    let mut out = Outcome::default();
    if call.mtype != METHOD_CALL {
        return out;
    }
    let (path, iface, member) = (call.path.as_deref().unwrap_or(""), call.iface.as_deref().unwrap_or(""), call.member.as_deref().unwrap_or(""));
    let result = match call.body_vals() {
        Ok(args) => route(m, path, iface, member, &args, &mut out.command),
        Err(e) => Err((E_INVALID_ARGS, format!("cannot read the arguments: {e}"))),
    };
    if call.flags & FLAG_NO_REPLY != 0 {
        return out;
    }
    let s = next_serial(serial);
    out.replies.push(match result {
        Ok(vals) => Message::method_return(s, call, &vals),
        Err((name, text)) => Message::error(s, call, name, &text),
    });
    out
}

/// The signal that tells the host to read the menu again (after a change of the check mark).
pub fn layout_updated(serial: u32, revision: u32) -> Message {
    Message::signal(serial, MENU_PATH, MENU_IFACE, "LayoutUpdated", &[Val::U32(revision), Val::I32(0)])
}

/// The name this process asks the bus for (what the host reads to find the item).
pub fn bus_name(pid: u32) -> String {
    format!("org.kde.StatusNotifierItem-{pid}-1")
}

/// What the host currently shows; a difference from the model is announced with signals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shown {
    pub lang: &'static str,
    pub texts: Texts,
    pub autostart_on: bool,
}

impl Model {
    pub fn shown(&self) -> Shown {
        Shown { lang: self.lang, texts: self.texts, autostart_on: self.autostart_on }
    }
}

/// The signals to send when the model differs from what the host was last told: `LayoutUpdated` (the revision goes up) and, when
/// the tooltip text changed, `NewToolTip`. Nothing when nothing changed.
pub fn update_signals(shown: &mut Shown, m: &Model, revision: &mut u32, serial: &mut u32) -> Vec<Message> {
    let new = m.shown();
    if new == *shown {
        return Vec::new();
    }
    if !plant28(4) {
        *revision += 1;
    }
    let mut out = vec![layout_updated(next_serial(serial), *revision)];
    if new.texts.tooltip != shown.texts.tooltip && !plant28(3) {
        out.push(Message::signal(next_serial(serial), ITEM_PATH, SNI_IFACE, "NewToolTip", &[]));
    }
    *shown = new;
    out
}

/// Is this the bus saying that a (new) StatusNotifierWatcher owns the name? Then the item has to register with it.
pub fn watcher_appeared(msg: &Message) -> bool {
    if msg.mtype != SIGNAL || msg.iface.as_deref() != Some(BUS_NAME) || msg.member.as_deref() != Some("NameOwnerChanged") {
        return false;
    }
    if msg.sender.as_deref() != Some(BUS_NAME) && !plant28(5) {
        return false;
    }
    let Ok(args) = msg.body_vals() else { return false };
    let (Some(name), Some(new_owner)) = (args.first().and_then(Val::as_str), args.get(2).and_then(Val::as_str)) else { return false };
    name == WATCHER_NAME && (!new_owner.is_empty() || plant28(2))
}

/// The registration with the watcher.
pub fn register_call(serial: u32, name: &str) -> Message {
    Message::method_call(serial, WATCHER_NAME, WATCHER_PATH, WATCHER_NAME, "RegisterStatusNotifierItem", &[Val::s(name)])
}

// ------------------------------------------------------------------------------------------------ the socket (Linux only)

/// Starts the tray when the guard allows it. The returned closure stops the thread (the bus then drops the item).
#[cfg(target_os = "linux")]
pub fn start(wants_background: bool, no_web: bool, args: crate::tray::StartArgs) -> Option<Box<dyn FnOnce() + Send>> {
    let has_display = ["DISPLAY", "WAYLAND_DISPLAY"].iter().any(|k| std::env::var_os(k).map_or(false, |v| !v.is_empty()));
    if !should_start(wants_background, no_web, std::env::var_os("BURITI_NO_TRAY").is_some(), has_display) {
        return None;
    }
    io::start(args)
}

#[cfg(target_os = "linux")]
mod io {
    use super::*;
    use crate::dbus_wire::{auth_external_line, parse_bus_address, BusAddr, ERROR, METHOD_RETURN};
    use crate::tray::{current_texts, StartArgs};
    use std::collections::VecDeque;
    use std::io::{ErrorKind, Read, Write};
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    const STEP: Duration = Duration::from_millis(250);
    const SETUP_LIMIT: Duration = Duration::from_secs(5);
    /// How often the language and the autostart state are looked at.
    const POLL: Duration = Duration::from_secs(2);

    struct Conn {
        s: UnixStream,
        buf: Vec<u8>,
        serial: u32,
        /// Calls and signals that arrived while a call of ours was waiting for its answer.
        pending: VecDeque<Message>,
    }

    fn uid() -> Result<u32, String> {
        std::fs::metadata("/proc/self").map(|m| m.uid()).map_err(|e| format!("cannot read the user id: {e}"))
    }

    fn connect(uid: u32) -> Result<UnixStream, String> {
        let addr = std::env::var("DBUS_SESSION_BUS_ADDRESS").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| format!("unix:path=/run/user/{uid}/bus"));
        let addrs = parse_bus_address(&addr);
        if addrs.is_empty() {
            return Err("no usable unix session bus address".into());
        }
        let mut last = String::new();
        for a in addrs {
            let r = match a {
                BusAddr::Path(path) => UnixStream::connect(path),
                BusAddr::Abstract(name) => {
                    use std::os::linux::net::SocketAddrExt;
                    std::os::unix::net::SocketAddr::from_abstract_name(name.as_bytes()).and_then(|sa| UnixStream::connect_addr(&sa))
                }
            };
            match r {
                Ok(s) => return Ok(s),
                Err(e) => last = e.to_string(),
            }
        }
        Err(format!("cannot connect to the session bus: {last}"))
    }

    impl Conn {
        fn open() -> Result<Conn, String> {
            let uid = uid()?;
            let mut s = connect(uid)?;
            s.set_read_timeout(Some(STEP)).map_err(|e| e.to_string())?;
            s.set_write_timeout(Some(SETUP_LIMIT)).map_err(|e| e.to_string())?;
            s.write_all(&auth_external_line(uid)).map_err(|e| format!("authentication: {e}"))?;
            // the answer is one line; read byte by byte so that nothing of the first message is consumed
            let deadline = Instant::now() + SETUP_LIMIT;
            let mut line = Vec::new();
            while !line.ends_with(b"\r\n") {
                if line.len() > 512 || Instant::now() > deadline {
                    return Err("authentication: no answer from the bus".into());
                }
                let mut b = [0u8; 1];
                match s.read(&mut b) {
                    Ok(0) => return Err("authentication: the bus closed the connection".into()),
                    Ok(_) => line.push(b[0]),
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
                    Err(e) => return Err(format!("authentication: {e}")),
                }
            }
            if !line.starts_with(b"OK ") {
                return Err(format!("authentication refused: {}", String::from_utf8_lossy(&line).trim()));
            }
            s.write_all(b"BEGIN\r\n").map_err(|e| format!("authentication: {e}"))?;
            let mut c = Conn { s, buf: Vec::new(), serial: 0, pending: VecDeque::new() };
            c.call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello", &[])?;
            Ok(c)
        }

        fn next(&mut self) -> u32 {
            next_serial(&mut self.serial)
        }

        fn send(&mut self, m: &Message) -> Result<(), String> {
            self.s.write_all(&m.encode()).map_err(|e| e.to_string())
        }

        /// The next complete message; `Ok(None)` when nothing arrived within one step.
        fn read_msg(&mut self) -> Result<Option<Message>, String> {
            loop {
                if let Some((m, n)) = Message::decode(&self.buf)? {
                    self.buf.drain(..n);
                    return Ok(Some(m));
                }
                let mut chunk = [0u8; 4096];
                match self.s.read(&mut chunk) {
                    Ok(0) => return Err("the bus closed the connection".into()),
                    Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => return Ok(None),
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => return Err(e.to_string()),
                }
            }
        }

        /// A method call and its answer (5 s at most). Calls that arrive meanwhile are kept in `pending`.
        fn call(&mut self, dest: &str, path: &str, iface: &str, member: &str, args: &[Val]) -> Result<Message, String> {
            let serial = self.next();
            self.send(&Message::method_call(serial, dest, path, iface, member, args))?;
            let deadline = Instant::now() + SETUP_LIMIT;
            loop {
                match self.read_msg()? {
                    Some(m) if m.reply_serial == Some(serial) && m.mtype == METHOD_RETURN => return Ok(m),
                    Some(m) if m.reply_serial == Some(serial) && m.mtype == ERROR => {
                        let text = m.body_vals().ok().and_then(|v| v.first().and_then(|x| x.as_str().map(str::to_string))).unwrap_or_default();
                        return Err(format!("{member}: {} {}", m.error_name.unwrap_or_default(), text).trim().to_string());
                    }
                    Some(m) if m.mtype == METHOD_CALL || m.mtype == SIGNAL => self.pending.push_back(m),
                    Some(_) => {}
                    None => {
                        if Instant::now() > deadline {
                            return Err(format!("{member}: no answer within 5 seconds"));
                        }
                    }
                }
            }
        }
    }

    fn build_model(paths: &crate::config::Paths, revision: u32) -> Model {
        let (lang, texts) = current_texts(paths);
        let on = !matches!(crate::autostart::report(), Ok(r) if r.status == crate::autostart::Status::Off);
        Model { lang, texts, autostart_on: on, revision }
    }

    /// Runs what the owner chose; true when the autostart state changed (the host must read the menu again).
    fn run_command(cmd: Command, a: &StartArgs) -> bool {
        match cmd {
            Command::Open => {
                crate::cli::boot::open_browser(&a.url);
                false
            }
            Command::ToggleAutostart => {
                let on = matches!(crate::autostart::report(), Ok(r) if r.status != crate::autostart::Status::Off);
                match crate::autostart::apply_and_save(&a.paths, !on) {
                    Ok(_) => true,
                    Err(e) => {
                        eprintln!("Could not change start with the system: {e}");
                        false
                    }
                }
            }
            Command::Quit => {
                a.quit.notify_one();
                false
            }
        }
    }

    fn setup(c: &mut Conn, name: &str) -> Result<(), String> {
        let r = c.call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "RequestName", &[Val::s(name), Val::U32(0)])?;
        match r.body_vals()?.first() {
            Some(Val::U32(1)) => {}
            other => return Err(format!("the bus name {name} was not granted ({other:?})")),
        }
        // listen first, then register: a watcher that appears in between is not missed
        c.call(BUS_NAME, "/org/freedesktop/DBus", BUS_NAME, "AddMatch", &[Val::s(WATCHER_MATCH)])?;
        if let Err(e) = c.call(WATCHER_NAME, WATCHER_PATH, WATCHER_NAME, "RegisterStatusNotifierItem", &[Val::s(name)]) {
            eprintln!("Tray: no tray host yet ({e}); the icon appears if one starts.");
        }
        Ok(())
    }

    /// Sends the signals for what changed since `shown`; false when the bus is gone.
    fn announce(c: &mut Conn, a: &StartArgs, shown: &mut Shown, revision: &mut u32) -> bool {
        let model = build_model(&a.paths, *revision);
        for s in update_signals(shown, &model, revision, &mut c.serial) {
            if let Err(e) = c.send(&s) {
                eprintln!("Tray: cannot write to the bus ({e}); the tray icon is gone.");
                return false;
            }
        }
        true
    }

    fn serve(mut c: Conn, name: String, a: StartArgs, stop: Arc<AtomicBool>) {
        let mut revision = 1u32;
        let mut shown = build_model(&a.paths, revision).shown();
        let mut looked = Instant::now();
        while !stop.load(Ordering::SeqCst) {
            if looked.elapsed() >= POLL {
                looked = Instant::now();
                if !announce(&mut c, &a, &mut shown, &mut revision) {
                    return;
                }
            }
            let msg = match c.pending.pop_front() {
                Some(m) => Some(m),
                None => match c.read_msg() {
                    Ok(m) => m,
                    Err(e) => {
                        eprintln!("Tray: lost the bus connection ({e}); the tray icon is gone.");
                        return;
                    }
                },
            };
            let Some(call) = msg else { continue };
            if watcher_appeared(&call) {
                let mut m = register_call(c.next(), &name);
                m.flags = FLAG_NO_REPLY;
                if let Err(e) = c.send(&m) {
                    eprintln!("Tray: cannot write to the bus ({e}); the tray icon is gone.");
                    return;
                }
            }
            if call.mtype != METHOD_CALL {
                continue;
            }
            let model = build_model(&a.paths, revision);
            let out = dispatch(&model, &call, &mut c.serial);
            for r in &out.replies {
                if let Err(e) = c.send(r) {
                    eprintln!("Tray: cannot write to the bus ({e}); the tray icon is gone.");
                    return;
                }
            }
            if let Some(cmd) = out.command {
                if run_command(cmd, &a) && !announce(&mut c, &a, &mut shown, &mut revision) {
                    return;
                }
            }
        }
    }

    pub fn start(args: StartArgs) -> Option<Box<dyn FnOnce() + Send>> {
        let name = bus_name(std::process::id());
        let mut conn = match Conn::open().and_then(|mut c| setup(&mut c, &name).map(|_| c)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Tray: not available ({e}); continuing without a tray icon.");
                return None;
            }
        };
        conn.s.set_read_timeout(Some(STEP)).ok();
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let join = std::thread::Builder::new().name("tray".into()).spawn(move || serve(conn, name, args, stop2)).ok()?;
        Some(Box::new(move || {
            stop.store(true, Ordering::SeqCst);
            let _ = join.join();
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dbus_wire::{ERROR, METHOD_RETURN};
    use crate::tray::{ID_AUTOSTART, ID_OPEN, ID_QUIT};

    fn model(on: bool) -> Model {
        Model { autostart_on: on, ..Model::plain() }
    }

    /// Sends a call through the wire (encode, decode) so the whole path is exercised, and returns the answer decoded the same way.
    fn ask(m: &Model, path: &str, iface: &str, member: &str, args: &[Val]) -> (Message, Option<Command>) {
        let mut call = Message::method_call(41, "org.kde.StatusNotifierItem-1-1", path, iface, member, args);
        call.sender = Some(":1.9".into());
        let (call, _) = Message::decode(&call.encode()).unwrap().unwrap();
        let mut serial = 100;
        let out = dispatch(m, &call, &mut serial);
        assert_eq!(out.replies.len(), 1);
        assert_eq!(serial, 101);
        let (reply, _) = Message::decode(&out.replies[0].encode()).unwrap().unwrap();
        assert_eq!(reply.reply_serial, Some(41), "the answer names the call it answers");
        assert_eq!(reply.dest.as_deref(), Some(":1.9"));
        (reply, out.command)
    }

    fn ok_vals(m: &Model, path: &str, iface: &str, member: &str, args: &[Val]) -> (Vec<Val>, Option<Command>) {
        let (r, c) = ask(m, path, iface, member, args);
        assert_eq!(r.mtype, METHOD_RETURN, "{member}: {:?}", r.body_vals());
        (r.body_vals().unwrap(), c)
    }

    fn err_name(m: &Model, path: &str, iface: &str, member: &str, args: &[Val]) -> String {
        let (r, _) = ask(m, path, iface, member, args);
        assert_eq!(r.mtype, ERROR);
        r.error_name.unwrap()
    }

    fn children(layout: &Val) -> Vec<(i32, Vec<(String, Val)>)> {
        let Val::Struct(f) = layout else { panic!("layout is not a struct") };
        let Val::Array(_, kids) = &f[2] else { panic!("no children") };
        kids.iter()
            .map(|k| {
                let Val::Variant(inner) = k else { panic!("child is not a variant") };
                let Val::Struct(cf) = &**inner else { panic!("child is not a struct") };
                let Val::Array(_, props) = &cf[1] else { panic!("no props") };
                let props = props
                    .iter()
                    .map(|d| {
                        let Val::Dict(k, v) = d else { panic!("not a dict entry") };
                        let Val::Variant(v) = &**v else { panic!("not a variant") };
                        (k.as_str().unwrap().to_string(), (**v).clone())
                    })
                    .collect();
                (cf[0].as_i32().unwrap(), props)
            })
            .collect()
    }

    fn prop<'a>(props: &'a [(String, Val)], k: &str) -> Option<&'a Val> {
        props.iter().find(|p| p.0 == k).map(|p| &p.1)
    }

    #[test]
    fn the_tray_starts_only_for_a_background_start_with_a_desktop() {
        assert!(should_start(true, false, false, true));
        assert!(!should_start(false, false, false, true), "a normal start keeps no tray");
        assert!(!should_start(true, false, false, false), "no graphical session");
        assert!(!should_start(true, true, false, true), "--no-web has nothing to open");
        assert!(!should_start(true, false, true, true), "BURITI_NO_TRAY");
    }

    #[test]
    fn the_icon_is_a_round_argb_pixmap() {
        for size in [22u32, 44] {
            let px = icon_pixmap(size);
            assert_eq!(px.len(), (size * size * 4) as usize);
            let at = |x: u32, y: u32| {
                let i = ((y * size + x) * 4) as usize;
                (px[i], px[i + 1], px[i + 2], px[i + 3])
            };
            assert_eq!(at(0, 0).0, 0, "the corner is transparent");
            assert_eq!(at(size - 1, size - 1).0, 0);
            let mid = size / 2;
            assert_eq!(at(mid, mid), (255, 255, 255, 255), "the middle is the white dot, opaque");
            // on the horizontal axis at 0.7 of the radius: opaque and exactly the project green, order A R G B
            let x = size / 2 + (size as f32 * 0.35) as u32;
            assert_eq!(at(x, mid), (255, 0x2E, 0x7D, 0x32));
        }
    }

    #[test]
    fn the_pixmap_has_straight_alpha() {
        for size in [22u32, 44] {
            let px = icon_pixmap(size);
            // half covered pixels of the outer edge keep the full project green; only the alpha says how much of the pixel is covered
            let edge: Vec<&[u8]> = px.chunks(4).filter(|p| p[0] > 0 && p[0] < 255).collect();
            assert!(!edge.is_empty());
            for p in edge {
                assert_eq!(&p[1..], &[0x2E, 0x7D, 0x32], "alpha {}", p[0]);
            }
        }
    }

    fn owner_changed(sender: &str, name: &str, old: &str, new: &str) -> Message {
        let mut s = Message::signal(3, "/org/freedesktop/DBus", "org.freedesktop.DBus", "NameOwnerChanged", &[Val::s(name), Val::s(old), Val::s(new)]);
        s.sender = Some(sender.into());
        Message::decode(&s.encode()).unwrap().unwrap().0
    }

    #[test]
    fn a_new_watcher_is_registered_with_and_a_lost_one_is_not() {
        let bus = "org.freedesktop.DBus";
        assert!(watcher_appeared(&owner_changed(bus, WATCHER_NAME, "", ":1.5")), "appeared after the app");
        assert!(watcher_appeared(&owner_changed(bus, WATCHER_NAME, ":1.5", ":1.9")), "replaced");
        assert!(!watcher_appeared(&owner_changed(bus, WATCHER_NAME, ":1.5", "")), "gone");
        assert!(!watcher_appeared(&owner_changed(bus, "org.kde.Other", "", ":1.5")));
        assert!(!watcher_appeared(&owner_changed(":1.66", WATCHER_NAME, "", ":1.5")), "only the bus is believed");
        assert!(!watcher_appeared(&layout_updated(1, 2)));
        assert!(WATCHER_MATCH.contains("member='NameOwnerChanged'") && WATCHER_MATCH.ends_with("arg0='org.kde.StatusNotifierWatcher'"));
        let r = register_call(4, "org.kde.StatusNotifierItem-7-1");
        assert_eq!((r.path.as_deref(), r.dest.as_deref(), r.member.as_deref()), (Some(WATCHER_PATH), Some(WATCHER_NAME), Some("RegisterStatusNotifierItem")));
        assert_eq!(r.body_vals().unwrap(), vec![Val::s("org.kde.StatusNotifierItem-7-1")]);
    }

    #[test]
    fn a_change_of_language_or_autostart_is_announced_once() {
        let mut shown = model(false).shown();
        let (mut rev, mut serial) = (1, 10);
        assert!(update_signals(&mut shown, &model(false), &mut rev, &mut serial).is_empty());
        assert_eq!((rev, serial), (1, 10));
        // the check mark: only the menu
        let out = update_signals(&mut shown, &model(true), &mut rev, &mut serial);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].member.as_deref(), Some("LayoutUpdated"));
        assert_eq!(out[0].body_vals().unwrap(), vec![Val::U32(2), Val::I32(0)]);
        assert!(update_signals(&mut shown, &model(true), &mut rev, &mut serial).is_empty(), "announced once");
        // the language: the menu and the tooltip
        let pt = Model { lang: "pt", texts: texts_for("pt"), ..model(true) };
        let out = update_signals(&mut shown, &pt, &mut rev, &mut serial);
        assert_eq!(out.iter().map(|m| m.member.clone().unwrap()).collect::<Vec<_>>(), vec!["LayoutUpdated", "NewToolTip"]);
        assert_eq!((out[1].path.as_deref(), out[1].iface.as_deref()), (Some(ITEM_PATH), Some(SNI_IFACE)));
        assert!(out[0].serial != out[1].serial);
        assert_eq!(rev, 3);
    }

    #[test]
    fn the_window_id_is_an_int32_and_the_activation_token_call_is_accepted() {
        let m = model(false);
        let (v, _) = ok_vals(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE), Val::s("WindowId")]);
        assert_eq!(v, vec![Val::variant(Val::I32(0))]);
        let (_, cmd) = ok_vals(&m, ITEM_PATH, SNI_IFACE, "ProvideXdgActivationToken", &[Val::s("t")]);
        assert_eq!(cmd, None);
    }

    #[test]
    fn properties_are_answered_by_get_and_get_all() {
        let m = model(false);
        let (v, _) = ok_vals(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE), Val::s("Status")]);
        assert_eq!(v, vec![Val::variant(Val::s("Active"))]);
        let (v, _) = ok_vals(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE), Val::s("Menu")]);
        assert_eq!(v, vec![Val::variant(Val::Path(MENU_PATH.into()))]);
        let (v, _) = ok_vals(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE), Val::s("ToolTip")]);
        let Val::Variant(t) = &v[0] else { panic!() };
        assert_eq!(t.sig(), "(sa(iiay)ss)");
        assert_eq!(**t, Val::Struct(vec![Val::s(""), Val::Array("(iiay)".into(), vec![]), Val::s("Buriti"), Val::s("Buriti is running")]));
        let (v, _) = ok_vals(&m, ITEM_PATH, PROPS_IFACE, "GetAll", &[Val::s(SNI_IFACE)]);
        let Val::Array(esig, entries) = &v[0] else { panic!() };
        assert_eq!(esig, "{sv}");
        let keys: Vec<&str> = entries.iter().map(|e| if let Val::Dict(k, _) = e { k.as_str().unwrap() } else { "?" }).collect();
        for k in ["Category", "Id", "Status", "IconPixmap", "ItemIsMenu", "Menu", "ToolTip", "WindowId"] {
            assert!(keys.contains(&k), "GetAll lacks {k}");
        }
        // the pixmap property: two sizes, each (width, height, bytes) with the right length
        let pix = item_props(&m).into_iter().find(|p| p.0 == "IconPixmap").unwrap().1;
        let Val::Array(_, sizes) = pix else { panic!() };
        assert_eq!(sizes.len(), 2);
        for s in sizes {
            let Val::Struct(f) = s else { panic!() };
            let (w, h) = (f[0].as_i32().unwrap(), f[1].as_i32().unwrap());
            let Val::Array(_, bytes) = &f[2] else { panic!() };
            assert_eq!(bytes.len(), (w * h * 4) as usize);
        }
        // menu root properties, mirrored for a right-to-left language
        let (v, _) = ok_vals(&m, MENU_PATH, PROPS_IFACE, "Get", &[Val::s(MENU_IFACE), Val::s("TextDirection")]);
        assert_eq!(v, vec![Val::variant(Val::s("ltr"))]);
        let ar = Model { lang: "ar", texts: texts_for("ar"), ..m };
        let (v, _) = ok_vals(&ar, MENU_PATH, PROPS_IFACE, "Get", &[Val::s(MENU_IFACE), Val::s("TextDirection")]);
        assert_eq!(v, vec![Val::variant(Val::s("rtl"))]);
    }

    #[test]
    fn wrong_requests_get_the_standard_errors() {
        let m = model(false);
        assert_eq!(err_name(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE), Val::s("Nope")]), E_UNKNOWN_PROP);
        assert_eq!(err_name(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s("x.y"), Val::s("Status")]), E_UNKNOWN_IFACE);
        assert_eq!(err_name(&m, "/elsewhere", PROPS_IFACE, "GetAll", &[Val::s(SNI_IFACE)]), E_UNKNOWN_OBJECT);
        assert_eq!(err_name(&m, ITEM_PATH, SNI_IFACE, "Explode", &[]), E_UNKNOWN_METHOD);
        assert_eq!(err_name(&m, MENU_PATH, MENU_IFACE, "Explode", &[]), E_UNKNOWN_METHOD);
        assert_eq!(err_name(&m, ITEM_PATH, PROPS_IFACE, "Get", &[Val::s(SNI_IFACE)]), E_INVALID_ARGS, "a missing argument");
        assert_eq!(err_name(&m, ITEM_PATH, PROPS_IFACE, "Set", &[Val::s(SNI_IFACE), Val::s("Status"), Val::variant(Val::s("x"))]), E_READONLY);
        assert_eq!(err_name(&m, MENU_PATH, MENU_IFACE, "GetLayout", &[Val::I32(77), Val::I32(-1), Val::Array("s".into(), vec![])]), E_INVALID_ARGS);
        // ping and introspection work
        assert_eq!(ok_vals(&m, ITEM_PATH, PEER_IFACE, "Ping", &[]).0, vec![]);
        let (v, _) = ok_vals(&m, ITEM_PATH, INTRO_IFACE, "Introspect", &[]);
        let xml = v[0].as_str().unwrap();
        assert!(xml.contains("org.kde.StatusNotifierItem") && xml.contains("name=\"Activate\"") && xml.contains("name=\"IconPixmap\" type=\"a(iiay)\""));
        let (v, _) = ok_vals(&m, MENU_PATH, INTRO_IFACE, "Introspect", &[]);
        assert!(v[0].as_str().unwrap().contains("com.canonical.dbusmenu"));
    }

    #[test]
    fn a_click_on_the_icon_opens_the_page() {
        let m = model(false);
        let (v, cmd) = ok_vals(&m, ITEM_PATH, SNI_IFACE, "Activate", &[Val::I32(10), Val::I32(20)]);
        assert!(v.is_empty());
        assert_eq!(cmd, Some(Command::Open));
        // the context menu call is answered and does nothing by itself (the host draws the dbusmenu)
        let (_, cmd) = ok_vals(&m, ITEM_PATH, SNI_IFACE, "ContextMenu", &[Val::I32(0), Val::I32(0)]);
        assert_eq!(cmd, None);
        // a call that wants no answer still acts, and gets none
        let mut call = Message::method_call(5, "x", ITEM_PATH, SNI_IFACE, "Activate", &[Val::I32(0), Val::I32(0)]);
        call.flags = FLAG_NO_REPLY;
        let mut serial = 0;
        let out = dispatch(&m, &call, &mut serial);
        assert!(out.replies.is_empty());
        assert_eq!(out.command, Some(Command::Open));
        assert_eq!(serial, 0);
        // answers and signals are not calls: nothing happens
        let sig = layout_updated(1, 2);
        assert!(dispatch(&m, &sig, &mut serial).replies.is_empty());
    }

    #[test]
    fn the_menu_layout_has_open_the_check_mark_a_separator_and_quit() {
        for on in [false, true] {
            let m = model(on);
            let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetLayout", &[Val::I32(0), Val::I32(-1), Val::Array("s".into(), vec![])]);
            assert_eq!(v[0], Val::U32(1), "the revision");
            let kids = children(&v[1]);
            let en = texts_for("en");
            assert_eq!(kids.len(), 4);
            assert_eq!(prop(&kids[0].1, "label"), Some(&Val::s(en.open)));
            assert_eq!(prop(&kids[1].1, "label"), Some(&Val::s(en.autostart)));
            assert_eq!(prop(&kids[1].1, "toggle-type"), Some(&Val::s("checkmark")));
            assert_eq!(prop(&kids[1].1, "toggle-state"), Some(&Val::I32(on as i32)), "the check mark follows the state (autostart on = {on})");
            assert_eq!(prop(&kids[2].1, "type"), Some(&Val::s("separator")));
            assert_eq!(prop(&kids[3].1, "label"), Some(&Val::s(en.quit)));
            assert_eq!(prop(&kids[0].1, "toggle-type"), None, "only the toggle has a check mark");
            // the ids are unique and none is the root id 0
            let ids: Vec<i32> = kids.iter().map(|k| k.0).collect();
            assert_eq!(ids, vec![ID_OPEN as i32, ID_AUTOSTART as i32, MENU_SEP_ID, ID_QUIT as i32]);
        }
        // a language other than English shows its own texts
        let pt = Model { lang: "pt", texts: texts_for("pt"), ..model(false) };
        let (v, _) = ok_vals(&pt, MENU_PATH, MENU_IFACE, "GetLayout", &[Val::I32(0), Val::I32(1), Val::Array("s".into(), vec![])]);
        assert_eq!(prop(&children(&v[1])[3].1, "label"), Some(&Val::s("Sair")));
        // one item alone, and the group query
        let m = model(true);
        let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetLayout", &[Val::I32(2), Val::I32(0), Val::Array("s".into(), vec![])]);
        let Val::Struct(f) = &v[1] else { panic!() };
        assert_eq!(f[0], Val::I32(2));
        let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetGroupProperties", &[Val::Array("i".into(), vec![Val::I32(3)]), Val::Array("s".into(), vec![])]);
        let Val::Array(_, one) = &v[0] else { panic!() };
        assert_eq!(one.len(), 1);
        let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetGroupProperties", &[Val::Array("i".into(), vec![]), Val::Array("s".into(), vec![])]);
        let Val::Array(_, all) = &v[0] else { panic!() };
        assert_eq!(all.len(), 4, "no ids means every item");
        let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetProperty", &[Val::I32(3), Val::s("label")]);
        assert_eq!(v, vec![Val::variant(Val::s("Quit"))]);
        // the menu is never asked to be refreshed
        assert_eq!(ok_vals(&m, MENU_PATH, MENU_IFACE, "AboutToShow", &[Val::I32(0)]).0, vec![Val::Bool(false)]);
    }

    #[test]
    fn menu_clicks_map_to_the_three_actions() {
        let m = model(false);
        let click = |id: i32, ev: &str| ok_vals(&m, MENU_PATH, MENU_IFACE, "Event", &[Val::I32(id), Val::s(ev), Val::variant(Val::s("")), Val::U32(0)]).1;
        assert_eq!(click(ID_OPEN as i32, "clicked"), Some(Command::Open));
        assert_eq!(click(ID_AUTOSTART as i32, "clicked"), Some(Command::ToggleAutostart));
        assert_eq!(click(ID_QUIT as i32, "clicked"), Some(Command::Quit));
        assert_eq!(click(MENU_SEP_ID, "clicked"), None, "the separator does nothing");
        assert_eq!(click(0, "clicked"), None, "the root does nothing");
        assert_eq!(click(ID_QUIT as i32, "opened"), None, "only a click acts");
        assert_eq!(click(99, "clicked"), None);
        // EventGroup: the first click in the list acts
        let ev = |id: i32, e: &str| Val::Struct(vec![Val::I32(id), Val::s(e), Val::variant(Val::s("")), Val::U32(0)]);
        let (v, cmd) = ok_vals(&m, MENU_PATH, MENU_IFACE, "EventGroup", &[Val::Array("(isvu)".into(), vec![ev(1, "hovered"), ev(ID_QUIT as i32, "clicked")])]);
        assert_eq!(v, vec![Val::Array("i".into(), vec![])]);
        assert_eq!(cmd, Some(Command::Quit));
        let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "AboutToShowGroup", &[Val::Array("i".into(), vec![Val::I32(0)])]);
        assert_eq!(v.len(), 2);
    }

    #[test]
    fn labels_escape_the_mnemonic_marker_and_names_follow_the_pid() {
        assert_eq!(escape_label("Start_with"), "Start__with");
        assert_eq!(escape_label("Quit"), "Quit");
        assert_eq!(bus_name(1234), "org.kde.StatusNotifierItem-1234-1");
        let s = layout_updated(7, 3);
        let (back, _) = Message::decode(&s.encode()).unwrap().unwrap();
        assert_eq!((back.mtype, back.path.as_deref(), back.iface.as_deref(), back.member.as_deref()), (crate::dbus_wire::SIGNAL, Some(MENU_PATH), Some(MENU_IFACE), Some("LayoutUpdated")));
        assert_eq!(back.signature, "ui");
        assert_eq!(back.body_vals().unwrap(), vec![Val::U32(3), Val::I32(0)]);
    }

    #[test]
    fn every_language_menu_fits_the_dbusmenu_labels() {
        for r in crate::tray_texts::TABLE {
            let m = Model { lang: r.0, texts: texts_for(r.0), ..model(false) };
            let (v, _) = ok_vals(&m, MENU_PATH, MENU_IFACE, "GetLayout", &[Val::I32(0), Val::I32(-1), Val::Array("s".into(), vec![])]);
            let kids = children(&v[1]);
            for i in [0usize, 1, 3] {
                let Some(Val::Str(l)) = prop(&kids[i].1, "label") else { panic!("{}: no label", r.0) };
                assert!(!l.is_empty(), "{}: empty label", r.0);
            }
        }
    }
}
