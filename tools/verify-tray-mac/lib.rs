// Verification crate for src/tray_mac.rs (CLAUDE.md, engine principle 4 spirit): type-checks the macOS-only FFI half for the two Mac targets
// on any development machine, with stubs of what tray_mac.rs takes from the rest of the program. Nothing runs; it only checks types.
//
//   rustup target add aarch64-apple-darwin x86_64-apple-darwin
//   rustc --edition 2021 --crate-type lib --emit=metadata --target aarch64-apple-darwin -o NUL lib.rs
//   rustc --edition 2021 --crate-type lib --emit=metadata --target x86_64-apple-darwin  -o NUL lib.rs
//   (must print nothing but warnings; no linker and no C compiler are needed for --emit=metadata)
// The test module of tray_mac.rs is pure and runs in the normal `cargo test` on every system.
#![allow(dead_code, unused_imports)]
// src/tray_mac.rs names the crates `tokio` and `png`: this crate calls itself by both names, so the stubs live at its root.
extern crate self as tokio;
extern crate self as png;
pub mod sync { pub struct Notify; impl Notify { pub fn new() -> Notify { Notify } pub fn notify_one(&self) {} } }
pub enum ColorType { Rgba }
pub enum BitDepth { Eight }
pub struct Encoder<'a>(&'a mut Vec<u8>);
pub struct Writer;
impl<'a> Encoder<'a> {
    pub fn new(w: &'a mut Vec<u8>, _w2: u32, _h: u32) -> Encoder<'a> { Encoder(w) }
    pub fn set_color(&mut self, _c: ColorType) {}
    pub fn set_depth(&mut self, _d: BitDepth) {}
    pub fn write_header(self) -> Result<Writer, ()> { Ok(Writer) }
}
impl Writer { pub fn write_image_data(&mut self, _d: &[u8]) -> Result<(), ()> { Ok(()) } }
pub mod config {
    #[derive(Clone)] pub struct Paths;
    pub struct Settings { pub ui_lang: String }
    impl Paths { pub fn load_settings(&self) -> Settings { Settings { ui_lang: String::new() } } }
}
pub mod cli { pub mod boot { pub fn open_browser(_u: &str) {} } }
pub mod autostart {
    use std::path::PathBuf;
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Status { Off, On, Moved(Option<PathBuf>) }
    pub struct Report { pub status: Status }
    pub fn report() -> Result<Report, String> { Ok(Report { status: Status::Off }) }
    pub fn apply_and_save(_p: &super::config::Paths, _on: bool) -> Result<Report, String> { report() }
}
pub mod tray {
    pub const ID_OPEN: u32 = 1; pub const ID_AUTOSTART: u32 = 2; pub const ID_QUIT: u32 = 3; pub const ID_SEPARATOR: u32 = 0;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct Texts { pub open: &'static str, pub autostart: &'static str, pub quit: &'static str, pub tooltip: &'static str }
    #[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum Command { Open, ToggleAutostart, Quit }
    pub fn command_for(_id: u32) -> Option<Command> { None }
    pub fn menu_items(_on: bool, _tx: &Texts) -> Vec<(u32, &'static str, bool)> { Vec::new() }
    pub fn resolve_lang(_t: &str) -> Option<&'static str> { None }
    pub fn texts_for(_l: &str) -> Texts { Texts { open: "", autostart: "", quit: "", tooltip: "" } }
    pub struct StartArgs { pub url: String, pub paths: super::config::Paths, pub quit: std::sync::Arc<super::sync::Notify> }
    pub struct Handle(Option<Box<dyn FnOnce() + Send>>);
    impl Handle { pub(crate) fn new(f: Box<dyn FnOnce() + Send>) -> Handle { Handle(Some(f)) } }
}
#[path = "../../src/tray_mac.rs"]
pub mod tray_mac;
