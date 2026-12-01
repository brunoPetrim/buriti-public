//! Text extraction from DOCX (D99), in an isolated CHILD PROCESS of Buriti itself, like PDF (`crate::pdf`).
//!
//! A DOCX is a zip; the body text is `word/document.xml`. Only that one entry is read, with a hard cap on the
//! decompressed bytes (the sizes written in the zip are not trusted), so a zip bomb costs at most `MAX_XML_BYTES`.
//! The XML is scanned by a small non-recursive reader written here: it expands only the five predefined entities and
//! numeric references (a DOCTYPE is skipped, so entity bombs cannot happen). Panic, abort, endless loop or memory
//! exhaustion only kill the child; the server answers with a clear message.
//!
//! TEXT ONLY: headers, footers, footnotes, comments, images and charts are not read; lists lose their numbers; a table
//! becomes one line per row with tabs between cells. Deleted or moved-away text of tracked changes is not included.
//!
//! Child protocol (`buriti --docx-extract`): stdin = DOCX bytes; stdout = text (UTF-8); exit 0 = ok, 20 = password
//! protected (or an old binary `.doc`), 21 = too much text inside, 22 = read error (message on stderr), 23 = bad input.

use std::{
    io::{Cursor, Read, Write},
    path::Path,
    time::Duration,
};

use crate::attach::MAX_FILE_BYTES;
use crate::pdf::ChildEnd;

/// Internal argument that turns the binary into a DOCX extractor (stdin -> stdout).
pub const DOCX_CHILD_ARG: &str = "--docx-extract";
/// Cap of the decompressed `word/document.xml`. A 500-page report is a few MB.
pub const MAX_XML_BYTES: u64 = 32 * 1024 * 1024;
/// A normal document has a few dozen entries.
pub const MAX_ENTRIES: usize = 10_000;

const EXIT_PROTECTED: i32 = 20;
const EXIT_TOO_BIG: i32 = 21;
const EXIT_FAILED: i32 = 22;
const EXIT_BAD_INPUT: i32 = 23;

// Messages with codes (D83).
pub fn msg_protected() -> String {
    crate::errcode::coded("err_attach_docx_locked", &[], "This file is password-protected or is an old .doc file; only unprotected .docx files can be read.")
}
pub fn msg_too_much() -> String {
    let mb = (MAX_XML_BYTES / (1024 * 1024)).to_string();
    crate::errcode::coded("err_attach_docx_huge", &[&mb], format!("The document holds too much data (more than {mb} MB of text and formatting)."))
}
pub fn msg_crash() -> String {
    crate::errcode::coded("err_attach_docx_crash", &[], "The Word document reader failed while processing this file (it may be corrupted or too complex).")
}
pub fn msg_timeout(t: Duration) -> String {
    let secs = t.as_millis().div_ceil(1000).to_string();
    crate::errcode::coded("err_attach_docx_timeout", &[&secs], format!("Reading the document took too long (over {secs} s) and was cancelled."))
}
/// Messages that are already final (they do not get the "Could not read the Word document:" prefix).
pub fn is_final_message(e: &str) -> bool {
    matches!(crate::errcode::code_of(e).as_deref(), Some("err_attach_docx_locked" | "err_attach_docx_huge" | "err_attach_docx_crash" | "err_attach_docx_timeout"))
}

// ------------------------------------------------------------------ core (runs in the child)

#[derive(Debug, PartialEq)]
pub enum CoreErr {
    Protected,
    TooBig,
    Failed(String),
}

pub fn extract_in_process(bytes: &[u8]) -> Result<String, CoreErr> {
    extract_with_limit(bytes, MAX_XML_BYTES)
}

pub fn extract_with_limit(bytes: &[u8], max_xml: u64) -> Result<String, CoreErr> {
    // an encrypted Office file (and an old .doc) is an OLE compound file, not a zip
    if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]) {
        return Err(CoreErr::Protected);
    }
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| CoreErr::Failed(e.to_string()))?;
    if zip.len() > MAX_ENTRIES {
        return Err(CoreErr::Failed("too many entries in the package".into()));
    }
    let entry = match zip.by_name("word/document.xml") {
        Ok(e) => e,
        Err(zip::result::ZipError::FileNotFound) => return Err(CoreErr::Failed("not a Word document (word/document.xml is missing)".into())),
        Err(e) if e.to_string().to_ascii_lowercase().contains("password") => return Err(CoreErr::Protected),
        Err(e) => return Err(CoreErr::Failed(e.to_string())),
    };
    if entry.size() > max_xml {
        return Err(CoreErr::TooBig);
    }
    // the declared size is only a hint: the read itself is capped
    let mut xml = Vec::new();
    entry.take(max_xml + 1).read_to_end(&mut xml).map_err(|e| CoreErr::Failed(e.to_string()))?;
    if xml.len() as u64 > max_xml {
        return Err(CoreErr::TooBig);
    }
    let xml = String::from_utf8(xml).map_err(|_| CoreErr::Failed("the document is not UTF-8".into()))?;
    xml_text(&xml).map_err(CoreErr::Failed)
}

/// Replaces the predefined entities and numeric references; anything else stays as written.
fn push_unescaped(out: &mut String, s: &str) {
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        rest = &rest[p..];
        // a reference is short: look for ';' only nearby
        let end = rest.bytes().take(12).position(|b| b == b';');
        let decoded = end.and_then(|e| {
            let name = &rest[1..e];
            let c = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => name
                    .strip_prefix("#x")
                    .or_else(|| name.strip_prefix("#X"))
                    .map(|h| u32::from_str_radix(h, 16).ok())
                    .unwrap_or_else(|| name.strip_prefix('#').and_then(|d| d.parse().ok()))
                    .and_then(char::from_u32),
            };
            c.map(|c| (c, e))
        });
        match decoded {
            Some((c, e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
}

/// Position just after the `>` that closes the tag starting at `from` (a `>` inside a quoted attribute does not count).
fn tag_end(b: &[u8], from: usize) -> Option<usize> {
    let mut quote = 0u8;
    for (i, &c) in b.iter().enumerate().skip(from) {
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return Some(i + 1);
        }
    }
    None
}

/// The text of a `word/document.xml`. Element names are compared without their namespace prefix.
pub fn xml_text(xml: &str) -> Result<String, String> {
    const BROKEN: &str = "the document XML is broken or cut short";
    let b = xml.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    let mut open = 0usize; // elements not yet closed: a cut file is an error, not a silently shorter text
    let mut seen_body = false;
    let mut in_text = false; // inside <w:t>
    let mut skip: Option<(String, usize)> = None; // element whose content is ignored, and its nesting depth
    let mut tabs_def = 0usize; // inside <w:tabs> (tab STOPS, not tab characters)
    let mut cell = 0usize; // inside table cells
    while i < b.len() {
        if b[i] != b'<' {
            let next = xml[i..].find('<').map(|p| i + p).unwrap_or(b.len());
            if in_text && skip.is_none() {
                push_unescaped(&mut out, &xml[i..next]);
            }
            i = next;
            continue;
        }
        let rest = &xml[i..];
        if let Some(r) = rest.strip_prefix("<!--") {
            i += 4 + r.find("-->").ok_or(BROKEN)? + 3;
            continue;
        }
        if let Some(r) = rest.strip_prefix("<![CDATA[") {
            let e = r.find("]]>").ok_or(BROKEN)?;
            if in_text && skip.is_none() {
                out.push_str(&r[..e]);
            }
            i += 9 + e + 3;
            continue;
        }
        let end = tag_end(b, i + 1).ok_or(BROKEN)?;
        let inner = &xml[i + 1..end - 1];
        i = end;
        if inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        let closing = inner.starts_with('/');
        let empty = !closing && inner.ends_with('/');
        let name = inner.trim_start_matches('/').split(|c: char| c.is_ascii_whitespace() || c == '/').next().unwrap_or("");
        if closing {
            open = open.checked_sub(1).ok_or(BROKEN)?;
        } else if !empty {
            open += 1;
        }
        let local = name.rsplit(':').next().unwrap_or("");
        if let Some((what, depth)) = &mut skip {
            if what == name && !empty {
                if closing {
                    *depth -= 1;
                    if *depth == 0 {
                        skip = None;
                    }
                } else {
                    *depth += 1;
                }
            }
            continue;
        }
        match (local, closing) {
            ("body", false) => seen_body = true,
            // moved-away or deleted text, and the fallback copy of drawings/text boxes (it repeats the same text)
            ("del" | "moveFrom" | "Fallback", false) if !empty => skip = Some((name.to_string(), 1)),
            ("t", false) => in_text = !empty,
            ("t", true) => in_text = false,
            ("tabs", false) if !empty => tabs_def += 1,
            ("tabs", true) => tabs_def = tabs_def.saturating_sub(1),
            ("tab", false) if tabs_def == 0 => out.push('\t'),
            ("br" | "cr", false) => out.push('\n'),
            ("noBreakHyphen", false) => out.push('-'),
            ("tc", false) if !empty => cell += 1,
            ("tc", true) => {
                cell = cell.saturating_sub(1);
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push('\t');
            }
            ("tr", true) => {
                if out.ends_with('\t') {
                    out.pop();
                }
                out.push('\n');
            }
            ("p", true) => out.push(if cell > 0 { ' ' } else { '\n' }),
            ("p", false) if empty && cell == 0 => out.push('\n'),
            _ => {}
        }
    }
    if open != 0 || !seen_body {
        return Err(BROKEN.into());
    }
    out.truncate(out.trim_end().len());
    Ok(out)
}

/// Body of the child process (`buriti --docx-extract`): returns the exit code.
pub fn child_main() -> i32 {
    if let Some(code) = crate::pdf::reader_child_setup() {
        return code;
    }
    let mut buf = Vec::new();
    let max = crate::pdf::child_max_bytes();
    if std::io::stdin().lock().take(max as u64 + 1).read_to_end(&mut buf).is_err() || buf.is_empty() || buf.len() > max {
        eprintln!("invalid input");
        return EXIT_BAD_INPUT;
    }
    match extract_in_process(&buf) {
        Ok(text) => {
            let mut out = std::io::stdout().lock();
            if out.write_all(text.as_bytes()).and_then(|_| out.flush()).is_err() {
                return EXIT_FAILED;
            }
            0
        }
        Err(CoreErr::Protected) => EXIT_PROTECTED,
        Err(CoreErr::TooBig) => EXIT_TOO_BIG,
        Err(CoreErr::Failed(m)) => {
            eprintln!("{m}");
            EXIT_FAILED
        }
    }
}

// --------------------------------------------------------------------- parent (runs in the server)

/// Extracts the text by running this binary again; blocking (the server calls it inside `spawn_blocking`).
pub fn extract_via_child(bytes: &[u8]) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not locate the executable: {e}"))?;
    run_child(&exe, bytes, crate::pdf::timeout_from_env())
}

/// Like `extract_via_child`, for document search: files up to `pdf::INDEX_MAX_BYTES`.
pub fn extract_large_via_child(bytes: &[u8]) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not locate the executable: {e}"))?;
    let (max, timeout) = (crate::pdf::INDEX_MAX_BYTES.to_string(), crate::pdf::timeout_from_env());
    outcome(crate::pdf::run_isolated_with(&exe, &[DOCX_CHILD_ARG, &max], bytes, timeout)?, timeout)
}

pub fn run_child(exe: &Path, bytes: &[u8], timeout: Duration) -> Result<String, String> {
    outcome(crate::pdf::run_isolated(exe, DOCX_CHILD_ARG, bytes, timeout)?, timeout)
}

fn outcome(end: ChildEnd, timeout: Duration) -> Result<String, String> {
    match end {
        ChildEnd::TimedOut => Err(msg_timeout(timeout)),
        // output above the cap: keep what came (the character cut and the "truncated" mark are in `attach`)
        ChildEnd::Capped(out) => Ok(String::from_utf8_lossy(&out).into_owned()),
        ChildEnd::Exited { code: Some(0), out, .. } => Ok(String::from_utf8_lossy(&out).into_owned()),
        ChildEnd::Exited { code: Some(EXIT_PROTECTED), .. } => Err(msg_protected()),
        ChildEnd::Exited { code: Some(EXIT_TOO_BIG), .. } => Err(msg_too_much()),
        ChildEnd::Exited { code: Some(EXIT_FAILED) | Some(EXIT_BAD_INPUT), err, .. } => {
            let m = String::from_utf8_lossy(&err).trim().to_string();
            Err(if m.is_empty() { "unknown failure".to_string() } else { m })
        }
        ChildEnd::Exited { .. } => Err(msg_crash()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::write::SimpleFileOptions;

    fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, data) in entries {
            z.start_file(*name, SimpleFileOptions::default()).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    fn document(body: &str) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" xmlns:mc=\"http://schemas.openxmlformats.org/markup-compatibility/2006\"><w:body>{body}</w:body></w:document>"
        )
    }

    fn docx(body: &str) -> Vec<u8> {
        zip_of(&[("[Content_Types].xml", b"<Types/>"), ("word/document.xml", document(body).as_bytes())])
    }

    fn text(body: &str) -> String {
        extract_in_process(&docx(body)).unwrap()
    }

    #[test]
    fn paragraphs_runs_entities_tabs_and_breaks() {
        let t = text(concat!(
            "<w:p><w:pPr><w:tabs><w:tab w:val=\"left\" w:pos=\"720\"/></w:tabs></w:pPr><w:r><w:t>Hello </w:t></w:r><w:r><w:t xml:space=\"preserve\">world</w:t></w:r></w:p>",
            "<w:p/>",
            "<w:p><w:r><w:t>A &amp; B &lt;c&gt; &quot;d&quot; &apos;e&apos; &#233;&#xE7; &unknown; &</w:t><w:tab/><w:t>x</w:t><w:br/><w:t>y</w:t></w:r></w:p>",
            "<w:p><w:r><w:instrText> PAGE </w:instrText><w:t>fim</w:t></w:r></w:p>",
        ));
        assert_eq!(t, "Hello world\n\nA & B <c> \"d\" 'e' \u{e9}\u{e7} &unknown; &\tx\ny\nfim");
    }

    #[test]
    fn tables_become_rows_with_tabs() {
        let cell = |s: &str| format!("<w:tc><w:p><w:r><w:t>{s}</w:t></w:r></w:p></w:tc>");
        let t = text(&format!("<w:tbl><w:tr>{}{}</w:tr><w:tr>{}{}</w:tr></w:tbl><w:p><w:r><w:t>after</w:t></w:r></w:p>", cell("a1"), cell("b1"), cell("a2"), cell("b2")));
        assert_eq!(t, "a1\tb1\na2\tb2\nafter");
    }

    #[test]
    fn deleted_moved_and_fallback_text_is_left_out() {
        let t = text(concat!(
            "<w:p><w:del w:id=\"1\"><w:r><w:delText>gone</w:delText></w:r><w:r><w:t>also gone</w:t></w:r></w:del>",
            "<w:moveFrom><w:r><w:t>moved away</w:t></w:r></w:moveFrom>",
            "<mc:AlternateContent><mc:Choice><w:r><w:t>box</w:t></w:r></mc:Choice><mc:Fallback><w:r><w:t>box</w:t></w:r></mc:Fallback></mc:AlternateContent>",
            "<w:r><w:t> kept</w:t></w:r></w:p>",
        ));
        assert_eq!(t, "box kept");
    }

    #[test]
    fn attributes_comments_cdata_and_other_prefixes() {
        let t = text("<!-- <w:t>no</w:t> --><w:p w:x=\"a>b<c\"><w:r><w:t a='>'>yes</w:t><w:t><![CDATA[ <raw> ]]></w:t></w:r></w:p>");
        assert_eq!(t, "yes <raw>"); // the end of the text is trimmed
        let other = "<d:document xmlns:d=\"x\"><d:body><d:p><d:r><d:t>prefix</d:t></d:r></d:p></d:body></d:document>";
        assert_eq!(xml_text(other).unwrap(), "prefix");
    }

    #[test]
    fn broken_xml_is_an_error_not_a_shorter_text() {
        let whole = document("<w:p><w:r><w:t>one two three</w:t></w:r></w:p>");
        assert!(xml_text(&whole).is_ok());
        // every cut that removes at least the last closing tag is refused, and none panics
        for cut in 0..whole.len() - 1 {
            if whole.is_char_boundary(cut) {
                assert!(xml_text(&whole[..cut]).is_err(), "cut at {cut}");
            }
        }
        for bad in ["", "plain text", "<w:document></w:document>", "</w:p>", "<<<<>>>>", "<w:body><w:p", "<!-- ", "<![CDATA[ "] {
            assert!(xml_text(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn doctype_entities_are_not_expanded() {
        let xml = "<?xml version=\"1.0\"?><!DOCTYPE x [<!ENTITY a \"aaaaaaaaaa\">]><w:body><w:p><w:r><w:t>&a;</w:t></w:r></w:p></w:body>";
        // whatever the DOCTYPE declares, the reference stays as written (or the file is refused): never expanded
        if let Ok(t) = xml_text(xml) {
            assert!(!t.contains("aaaaaaaaaa"), "{t}");
        }
    }

    #[test]
    fn zip_bomb_is_stopped_at_the_cap() {
        let big = document(&format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "a".repeat(3 << 20)));
        let z = zip_of(&[("word/document.xml", big.as_bytes())]);
        assert!(z.len() < 100_000, "the bomb has to be small ({} bytes)", z.len());
        assert_eq!(extract_with_limit(&z, 1 << 20), Err(CoreErr::TooBig));
        // at exactly the size of the document it passes
        assert!(extract_with_limit(&z, big.len() as u64).is_ok());
        assert_eq!(extract_with_limit(&z, big.len() as u64 - 1), Err(CoreErr::TooBig));
    }

    #[test]
    fn a_lying_size_in_the_zip_does_not_get_past_the_cap() {
        let big = document(&format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "a".repeat(2 << 20)));
        let mut z = zip_of(&[("word/document.xml", big.as_bytes())]);
        // write a small uncompressed size in the local header (offset 22) and in the central directory (offset 24)
        let central = z.windows(4).rposition(|w| w == b"PK\x01\x02").unwrap();
        for off in [22, central + 24] {
            z[off..off + 4].copy_from_slice(&100u32.to_le_bytes());
        }
        let r = extract_with_limit(&z, 1 << 20);
        assert!(r.is_err(), "the declared size must not be trusted: got {:?} bytes of text", r.map(|t| t.len()));
    }

    #[test]
    fn not_a_docx() {
        assert_eq!(extract_in_process(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1]), Err(CoreErr::Protected));
        assert!(matches!(extract_in_process(b"hello"), Err(CoreErr::Failed(_))));
        assert!(matches!(extract_in_process(&zip_of(&[("xl/workbook.xml", b"<x/>")])), Err(CoreErr::Failed(m)) if m.contains("word/document.xml")));
        assert!(matches!(extract_in_process(&zip_of(&[("word/document.xml", &[0xFF, 0xFE, 0x3C, 0x00])])), Err(CoreErr::Failed(_))));
        // damaged archive
        let mut z = docx("<w:p><w:r><w:t>x</w:t></w:r></w:p>");
        let half = z.len() / 2;
        z.truncate(half);
        assert!(extract_in_process(&z).is_err());
    }

    #[test]
    fn many_nested_tags_do_not_overflow_the_stack() {
        let n = 200_000;
        let body = format!("{}<w:t>deep</w:t>{}", "<w:x>".repeat(n), "</w:x>".repeat(n));
        assert_eq!(text(&body), "deep");
    }

    #[test]
    fn final_messages() {
        for m in [msg_protected(), msg_too_much(), msg_crash(), msg_timeout(Duration::from_secs(20))] {
            assert!(is_final_message(&m), "{m}");
        }
        assert!(!is_final_message("boom"));
    }
}
