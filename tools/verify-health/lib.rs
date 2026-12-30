// Verification crate for the system readers of src/health/ (win.rs, linux.rs, mac.rs): type-checks the half of each that only its own system
// compiles, on any development machine, with a stub of value.rs. Nothing runs; it only checks types.
//
//   rustup target add aarch64-apple-darwin x86_64-apple-darwin x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
//   rustc --edition 2021 --crate-type lib --emit=metadata --target aarch64-apple-darwin -o NUL lib.rs      (and the other three)
//   (must print nothing but warnings; no linker and no C compiler are needed for --emit=metadata)
// The parsers are pure and run in the normal `cargo test` on every system.
#![allow(dead_code, unused_imports)]
pub fn plant(_n: u32) -> bool { false }
pub mod value {
    pub const NOT_HERE: &str = "";
    pub const NOT_REPORTED: &str = "";
    pub const NEEDS_ADMIN: &str = "";
    pub const SECOND: &str = "";
    pub enum Val { Num(f64), Text(String), Flag(bool), No(&'static str) }
    impl Val {
        pub fn of(n: Option<f64>, why: &'static str) -> Val { n.map_or(Val::No(why), Val::Num) }
        pub fn flag_of(b: Option<bool>, why: &'static str) -> Val { b.map_or(Val::No(why), Val::Flag) }
        pub fn text_of(t: Option<&str>, why: &'static str) -> Val { t.map_or(Val::No(why), |t| Val::Text(t.to_string())) }
    }
}
#[path = "../../src/health/linux.rs"]
pub mod linux;
#[path = "../../src/health/mac.rs"]
pub mod mac;
#[path = "../../src/health/win.rs"]
pub mod win;
