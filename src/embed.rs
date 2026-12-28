//! The files of the repository that the program carries inside itself: the page (`web/`) and the rows of the model catalog.
//!
//! Every normal build COMPILES THEM IN (`include_str!`): one executable that needs no file beside it and never reads these from the disk. That matters most
//! for the catalog, where the SHA-256 of every download lives.
//!
//! Development only: with `BURITI_NO_EMBED=1` in the environment of the COMPILE (`build.rs` turns it into the cfg `buriti_no_embed` and refuses it for a
//! release build) nothing of these files is compiled in. The program and its tests then read them from the repository folder at run time, so a
//! change of the page or a new catalog row needs no compile. Such a program says so when it starts. The folder is the one it was compiled from, or
//! `BURITI_REPO_DIR`; the page also follows `BURITI_WEB_DIR` (`webdev.rs`).

/// The text of a repository file (the pieces of the path are joined): `embed_text!("web/", $name)`.
#[cfg(not(buriti_no_embed))]
macro_rules! embed_text {
    ($($piece:literal),+ $(,)?) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $($piece),+))
    };
}
#[cfg(buriti_no_embed)]
macro_rules! embed_text {
    ($($piece:literal),+ $(,)?) => {
        $crate::embed::repo_text(concat!($($piece),+))
    };
}
pub(crate) use embed_text;

/// The bytes of a repository file (the images of the page).
#[cfg(not(buriti_no_embed))]
macro_rules! embed_bytes {
    ($($piece:literal),+ $(,)?) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/", $($piece),+))
    };
}
#[cfg(buriti_no_embed)]
macro_rules! embed_bytes {
    ($($piece:literal),+ $(,)?) => {
        $crate::embed::repo_bytes(concat!($($piece),+))
    };
}
pub(crate) use embed_bytes;

/// A list that is built once, at its first use, and then used like the slice it is: `CATALOG.iter()`, `CATALOG[0]`, `for e in CATALOG`.
/// It holds only the function that gives the slice, so it is `Copy` and can be a plain `static`.
pub struct Rows<T: 'static>(pub fn() -> &'static [T]);

impl<T: 'static> Clone for Rows<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: 'static> Copy for Rows<T> {}

impl<T: 'static> std::ops::Deref for Rows<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        (self.0)()
    }
}

impl<T: 'static> IntoIterator for Rows<T> {
    type Item = &'static T;
    type IntoIter = std::slice::Iter<'static, T>;
    fn into_iter(self) -> Self::IntoIter {
        (self.0)().iter()
    }
}

// ---- reading from the repository: only in a `buriti_no_embed` program and in tests

/// The repository folder of a development program.
#[cfg(any(test, buriti_no_embed))]
pub fn repo_root() -> &'static std::path::Path {
    static ROOT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| std::env::var_os("BURITI_REPO_DIR").filter(|v| !v.is_empty()).unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into()).into())
}

#[cfg(any(test, buriti_no_embed))]
fn read_from(root: &std::path::Path, rel: &str) -> Result<Vec<u8>, String> {
    let p = root.join(rel);
    match std::fs::read(&p) {
        Ok(b) => Ok(b),
        Err(_) if plant(8) => Ok(Vec::new()),
        Err(e) => Err(format!("this development program (BURITI_NO_EMBED) reads {} from the disk and cannot: {e}", p.display())),
    }
}

/// The bytes of a file of the repository, read once and kept for the life of the process. The names are fixed in the code, none comes from a request.
#[cfg(any(test, buriti_no_embed))]
pub fn repo_bytes(rel: &'static str) -> &'static [u8] {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static KEPT: OnceLock<Mutex<HashMap<&'static str, &'static [u8]>>> = OnceLock::new();
    let mut kept = KEPT.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = kept.get(rel).copied() {
        return b;
    }
    let b: &'static [u8] = Box::leak(read_from(repo_root(), rel).unwrap_or_else(|e| panic!("{e}")).into_boxed_slice());
    kept.insert(rel, b);
    b
}

#[cfg(any(test, buriti_no_embed))]
pub fn repo_text(rel: &'static str) -> &'static str {
    std::str::from_utf8(repo_bytes(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
}

/// Test hook `BURITI_PLANT_A69_P5`: 8 = a file that cannot be read counts as empty (1 to 7 are in `catalog/data.rs`).
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A69_P5").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(all(not(test), buriti_no_embed))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    static THREE: Rows<u32> = Rows(|| &[1, 2, 3]);

    fn first_even() -> Option<&'static u32> {
        THREE.iter().find(|n| **n % 2 == 0)
    }

    #[test]
    fn a69_p5_rows_are_used_like_a_slice() {
        assert_eq!((THREE.len(), THREE[2], first_even()), (3, 3, Some(&2)));
        assert_eq!(THREE[1..], [2, 3]);
        assert!(THREE.contains(&3) && !THREE.contains(&4));
        let mut sum = 0;
        for n in THREE {
            sum += n;
        }
        assert_eq!(sum, 6, "and it is still there after a loop: {}", THREE.len());
    }

    #[test]
    fn a69_p5_what_the_macros_give_is_the_file_of_the_repository() {
        for (given, rel) in [(embed_text!("web/", "index.html"), "web/index.html"), (embed_text!("src/catalog/data.json"), "src/catalog/data.json")] {
            assert!(given == repo_text(rel) && given.len() > 1000, "{rel}");
        }
        let png: &[u8] = embed_bytes!("web/images/buriti_icon.png");
        assert!(png == repo_bytes("web/images/buriti_icon.png") && png.starts_with(b"\x89PNG"));
        assert!(std::ptr::eq(repo_bytes("web/images/buriti_icon.png"), repo_bytes("web/images/buriti_icon.png")), "read once");
    }

    #[test]
    fn a69_p5_a_missing_file_is_an_error_that_names_it() {
        let e = read_from(repo_root(), "web/there-is-no-such-file.js").expect_err("never an empty page");
        assert!(e.contains("there-is-no-such-file.js") && e.contains("BURITI_NO_EMBED"), "{e}");
    }
}
