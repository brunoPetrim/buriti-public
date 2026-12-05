//! Scanned PDFs (D157): read the page image that a scanner or a phone app embedded, so a vision model can read it.
//!
//! A scan is usually a PDF whose every page is ONE image (JPEG from a phone or a scanner, or Flate-compressed gray/RGB
//! pixels) and has no text layer. This module does NOT render pages (no rasterisation of vector text, fonts or
//! overlays); it takes the largest image XObject of the requested page:
//! - a JPEG (`DCTDecode`) is forwarded byte for byte after its header is checked (the browser decodes it, as for every
//!   image of the chat: the server never decodes JPEG or PNG, D58);
//! - raw or Flate gray (1, 2, 4, 8 bits) and RGB (8 bits) pixels are wrapped in a small PNG;
//! - anything else (CCITT, JBIG2, JPEG 2000, indexed, CMYK, 16 bits, masks) gives a clear error.
//!
//! Like the text reader it runs in an isolated child process (`buriti --pdf-page <n>`): a malformed PDF can panic
//! `lopdf` and the release profile aborts. Protocol: stdin = the PDF, stdout = one header line
//! `OK\t<mime>\t<width>\t<height>\t<rotate>\t<page>\t<pages>\t<images>\t<len>\n` followed by `len` bytes; exit codes 20 to 23
//! as in `crate::pdf`, 25 = no such page, 26 = no image, 27 = unsupported format, 28 = too large.
//! Sizes that the file claims are never trusted: pixels and bytes are checked BEFORE anything is decompressed.

use std::{
    io::{Read, Write},
    time::Duration,
};

use lopdf::{Document, Object};

use crate::{
    attach::MAX_FILE_BYTES,
    pdf::{self, CoreErr, MAX_DECOMPRESSED, MAX_PDF_PAGES},
};

/// Internal argument that turns the binary into the scanned-page reader (stdin -> stdout).
pub const SCAN_CHILD_ARG: &str = "--pdf-page";
/// Most pixels of a page image (a 600 dpi A4 page is 35 million). The browser decodes it, so this bounds ITS memory too.
pub const MAX_PIXELS: u64 = 40_000_000;
/// Longest side of a page image.
pub const MAX_SIDE: i64 = 30_000;
/// Largest image sent to the browser (below the child's output cap, `pdf::PDF_OUT_CAP`).
pub const MAX_OUT_BYTES: usize = 7 * 1024 * 1024;

const EXIT_NO_PAGE: i32 = 25;
const EXIT_NO_IMAGE: i32 = 26;
const EXIT_UNSUPPORTED: i32 = 27;
const EXIT_TOO_BIG: i32 = 28;

#[derive(Debug, PartialEq)]
pub enum ScanErr {
    Encrypted,
    TooManyPages(usize),
    NoSuchPage { page: usize, pages: usize },
    NoImage,
    /// the format of the page image cannot be read (what it is, in English)
    Unsupported(String),
    TooBig,
    Failed(String),
}

/// A page image ready for the browser.
#[derive(Debug, PartialEq)]
pub struct PageImage {
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
    /// the page's `/Rotate` (0, 90, 180 or 270): the PDF viewer would turn the page by this much, clockwise
    pub rotate: u32,
    pub page: usize,
    pub pages: usize,
    /// how many images the page has (the largest was taken; more than 1 = mixed page)
    pub images: usize,
    pub data: Vec<u8>,
}

fn as_int(o: &Object) -> Option<i64> {
    match o {
        Object::Integer(i) => Some(*i),
        Object::Real(r) if r.fract() == 0.0 => Some(*r as i64),
        _ => None,
    }
}

fn as_num(o: &Object) -> Option<f32> {
    match o {
        Object::Integer(i) => Some(*i as f32),
        Object::Real(r) => Some(*r),
        _ => None,
    }
}

/// The page's `/Rotate`, inherited through the page tree (bounded walk), normalised to 0/90/180/270.
fn page_rotate(doc: &Document, page_id: lopdf::ObjectId) -> u32 {
    let mut id = page_id;
    for _ in 0..32 {
        let Ok(d) = doc.get_dictionary(id) else { return 0 };
        if let Ok(o) = d.get(b"Rotate") {
            let v = doc.dereference(o).ok().and_then(|(_, o)| as_int(o)).unwrap_or(0).rem_euclid(360);
            return if v % 90 == 0 { v as u32 } else { 0 };
        }
        match d.get(b"Parent").and_then(Object::as_reference) {
            Ok(p) => id = p,
            Err(_) => return 0,
        }
    }
    0
}

/// Reads the dimensions of a baseline or progressive 8-bit JPEG from its header: `(width, height, components)`.
/// Everything else (lossless, arithmetic, 12 bits) is `Unsupported`: browsers do not decode it either.
pub fn jpeg_info(b: &[u8]) -> Result<(u32, u32, u8), ScanErr> {
    let bad = |m: &str| ScanErr::Failed(format!("invalid JPEG: {m}"));
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 {
        return Err(bad("no start marker"));
    }
    let mut i = 2;
    while i + 4 <= b.len() {
        if b[i] != 0xFF {
            return Err(bad("marker expected"));
        }
        let m = b[i + 1];
        if m == 0xFF {
            i += 1; // fill byte
            continue;
        }
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            i += 2; // markers without a length
            continue;
        }
        let len = ((b[i + 2] as usize) << 8) | b[i + 3] as usize;
        if len < 2 {
            return Err(bad("segment length"));
        }
        match m {
            0xC0..=0xC2 => {
                if len < 8 || i + 2 + len > b.len() {
                    return Err(bad("short frame header"));
                }
                let s = &b[i + 4..];
                let (prec, h, w, n) = (s[0], ((s[1] as u32) << 8) | s[2] as u32, ((s[3] as u32) << 8) | s[4] as u32, s[5]);
                if prec != 8 {
                    return Err(ScanErr::Unsupported(format!("JPEG with {prec} bits")));
                }
                if w == 0 || h == 0 || !(n == 1 || n == 3 || n == 4) || len < 8 + 3 * n as usize {
                    return Err(bad("frame header"));
                }
                return Ok((w, h, n));
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return Err(ScanErr::Unsupported("JPEG lossless or arithmetic coding".into())),
            0xDA | 0xD9 => return Err(bad("no frame header before the scan")),
            _ => i += 2 + len,
        }
    }
    Err(bad("no frame header"))
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let mut crc_in = kind.to_vec();
    crc_in.extend_from_slice(body);
    out.extend_from_slice(&crc_in);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

/// Wraps `rows` (`h` rows of `row_bytes` bytes, no padding between them) in a PNG of 1/2/4/8-bit gray (`ncomp` 1) or
/// 8-bit RGB (`ncomp` 3). `invert` flips every byte (a `/Decode [1 0]` gray image). Refuses to grow past `MAX_OUT_BYTES`.
pub fn png_from_raw(w: u32, h: u32, ncomp: u8, bpc: u8, rows: &[u8], invert: bool) -> Result<Vec<u8>, ScanErr> {
    use flate2::{write::ZlibEncoder, Compression};
    let row_bytes = (w as usize * ncomp as usize * bpc as usize).div_ceil(8);
    if rows.len() < row_bytes * h as usize {
        return Err(ScanErr::Failed("image data is shorter than its size".into()));
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let mut line = vec![0u8; row_bytes + 1]; // filter type 0 + the row
    for r in 0..h as usize {
        let src = &rows[r * row_bytes..(r + 1) * row_bytes];
        if invert {
            for (d, s) in line[1..].iter_mut().zip(src) {
                *d = !*s;
            }
        } else {
            line[1..].copy_from_slice(src);
        }
        enc.write_all(&line).map_err(|e| ScanErr::Failed(e.to_string()))?;
        if r % 64 == 0 && enc.get_ref().len() > MAX_OUT_BYTES {
            return Err(ScanErr::TooBig);
        }
    }
    let z = enc.finish().map_err(|e| ScanErr::Failed(e.to_string()))?;
    if z.len() > MAX_OUT_BYTES {
        return Err(ScanErr::TooBig);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[bpc, if ncomp == 3 { 2 } else { 0 }, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Number of colour components of the image's `/ColorSpace` (1 gray, 3 RGB); `Unsupported` for the rest.
fn components(doc: &Document, dict: &lopdf::Dictionary) -> Result<u8, ScanErr> {
    let cs = dict.get(b"ColorSpace").map_err(|_| ScanErr::Unsupported("no colour space".into()))?;
    let (_, cs) = doc.dereference(cs).map_err(|e| ScanErr::Failed(e.to_string()))?;
    let name_n = |n: &[u8]| -> Result<u8, ScanErr> {
        match n {
            b"DeviceGray" | b"G" | b"CalGray" => Ok(1),
            b"DeviceRGB" | b"RGB" | b"CalRGB" => Ok(3),
            other => Err(ScanErr::Unsupported(format!("colour space {}", String::from_utf8_lossy(other)))),
        }
    };
    match cs {
        Object::Name(n) => name_n(n),
        Object::Array(a) => match a.first() {
            Some(Object::Name(n)) if n == b"ICCBased" => {
                let n = a
                    .get(1)
                    .and_then(|o| doc.dereference(o).ok())
                    .and_then(|(_, o)| o.as_stream().ok())
                    .and_then(|s| s.dict.get(b"N").ok().and_then(as_int));
                match n {
                    Some(1) => Ok(1),
                    Some(3) => Ok(3),
                    _ => Err(ScanErr::Unsupported("ICC colour space with other than 1 or 3 components".into())),
                }
            }
            Some(Object::Name(n)) => name_n(n),
            _ => Err(ScanErr::Unsupported("colour space".into())),
        },
        _ => Err(ScanErr::Unsupported("colour space".into())),
    }
}

/// `/Decode`: `Ok(false)` = default, `Ok(true)` = inverted gray, anything else unsupported.
fn decode_invert(doc: &Document, dict: &lopdf::Dictionary, ncomp: Option<u8>) -> Result<bool, ScanErr> {
    let Ok(d) = dict.get(b"Decode") else { return Ok(false) };
    let (_, d) = doc.dereference(d).map_err(|e| ScanErr::Failed(e.to_string()))?;
    let Object::Array(a) = d else { return Err(ScanErr::Unsupported("Decode".into())) };
    let v: Vec<f32> = a.iter().filter_map(as_num).collect();
    if v.len() != a.len() {
        return Err(ScanErr::Unsupported("Decode".into()));
    }
    let default = v.chunks(2).all(|p| p == [0.0, 1.0]);
    if default {
        return Ok(false);
    }
    if ncomp == Some(1) && v == [1.0, 0.0] {
        return Ok(true);
    }
    Err(ScanErr::Unsupported("Decode array".into()))
}

/// The image of page number `page` (1-based).
pub fn page_image(bytes: &[u8], page: usize) -> Result<PageImage, ScanErr> {
    let (doc, nums) = pdf::load_checked(bytes, MAX_PDF_PAGES).map_err(|e| match e {
        CoreErr::Encrypted => ScanErr::Encrypted,
        CoreErr::TooManyPages(n) => ScanErr::TooManyPages(n),
        CoreErr::Failed(m) => ScanErr::Failed(m),
    })?;
    let pages = nums.len();
    if page == 0 || page > pages {
        return Err(ScanErr::NoSuchPage { page, pages });
    }
    let page_id = *doc.get_pages().get(&nums[page - 1]).ok_or_else(|| ScanErr::Failed("page tree".into()))?;
    let imgs = doc.get_page_images(page_id).map_err(|e| ScanErr::Failed(e.to_string()))?;
    // largest by the area the file CLAIMS; the real size is checked below, before anything is decoded
    let img = imgs.iter().max_by_key(|i| (i.width.max(0) as i128) * (i.height.max(0) as i128)).ok_or(ScanErr::NoImage)?;
    let dict = img.origin_dict;
    if matches!(dict.get(b"ImageMask"), Ok(Object::Boolean(true))) {
        return Err(ScanErr::Unsupported("image mask".into()));
    }
    let (w, h) = (img.width, img.height);
    if w <= 0 || h <= 0 || w > MAX_SIDE || h > MAX_SIDE || (w as u64) * (h as u64) > MAX_PIXELS {
        return Err(ScanErr::TooBig);
    }
    let rotate = page_rotate(&doc, page_id);
    let filters = img.filters.clone().unwrap_or_default();
    let mk = |mime: &'static str, width: u32, height: u32, data: Vec<u8>| PageImage { mime, width, height, rotate, page, pages, images: imgs.len(), data };
    match filters.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["DCTDecode"] | ["DCT"] => {
            let (jw, jh, n) = jpeg_info(img.content)?;
            if jw as i64 != w || jh as i64 != h {
                return Err(ScanErr::Failed("the JPEG size differs from the one the PDF declares".into()));
            }
            if n == 4 {
                return Err(ScanErr::Unsupported("CMYK JPEG".into()));
            }
            if decode_invert(&doc, dict, None)? {
                return Err(ScanErr::Unsupported("Decode array".into()));
            }
            if img.content.len() > MAX_OUT_BYTES {
                return Err(ScanErr::TooBig);
            }
            Ok(mk("image/jpeg", jw, jh, img.content.to_vec()))
        }
        [] | ["FlateDecode"] | ["Fl"] => {
            let n = components(&doc, dict)?;
            let bpc = dict.get(b"BitsPerComponent").ok().and_then(as_int).unwrap_or(8);
            let ok_bpc = if n == 1 { matches!(bpc, 1 | 2 | 4 | 8) } else { bpc == 8 };
            if !ok_bpc {
                return Err(ScanErr::Unsupported(format!("{bpc} bits per component")));
            }
            let invert = decode_invert(&doc, dict, Some(n))?;
            let row = (w as u64 * n as u64 * bpc as u64).div_ceil(8);
            let expected = row * h as u64;
            if expected > MAX_DECOMPRESSED as u64 {
                return Err(ScanErr::TooBig);
            }
            let stream = doc.get_object(img.id).ok().and_then(|o| o.as_stream().ok()).ok_or_else(|| ScanErr::Failed("image stream".into()))?;
            // the cap is what the declared size needs (plus slack), never the 64 MB general one
            let raw = stream.decompressed_content_with_limit(expected as usize + 65_536).map_err(|e| ScanErr::Failed(e.to_string()))?;
            if (raw.len() as u64) < expected {
                return Err(ScanErr::Failed("image data is shorter than its size".into()));
            }
            Ok(mk("image/png", w as u32, h as u32, png_from_raw(w as u32, h as u32, n, bpc as u8, &raw, invert)?))
        }
        other => Err(ScanErr::Unsupported(other.join("+"))),
    }
}

// ------------------------------------------------------------------ child

fn encode_ok(p: &PageImage) -> Vec<u8> {
    let mut out = format!("OK\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", p.mime, p.width, p.height, p.rotate, p.page, p.pages, p.images, p.data.len()).into_bytes();
    out.extend_from_slice(&p.data);
    out
}

/// Body of the child process (`buriti --pdf-page <n>`): the exit code.
pub fn child_main() -> i32 {
    if let Some(code) = pdf::reader_child_setup() {
        return code;
    }
    let page = std::env::args().nth(2).and_then(|a| a.parse::<usize>().ok()).unwrap_or(0);
    let mut buf = Vec::new();
    if std::io::stdin().lock().take(MAX_FILE_BYTES as u64 + 1).read_to_end(&mut buf).is_err() || buf.is_empty() || buf.len() > MAX_FILE_BYTES {
        eprintln!("invalid input");
        return 23;
    }
    match page_image(&buf, page) {
        Ok(p) => {
            let mut out = std::io::stdout().lock();
            if out.write_all(&encode_ok(&p)).and_then(|_| out.flush()).is_err() {
                return 22;
            }
            0
        }
        Err(ScanErr::Encrypted) => 20,
        Err(ScanErr::TooManyPages(n)) => {
            eprintln!("{n} pages");
            21
        }
        Err(ScanErr::Failed(m)) => {
            eprintln!("{m}");
            22
        }
        Err(ScanErr::NoSuchPage { page, pages }) => {
            eprintln!("{page}/{pages}");
            EXIT_NO_PAGE
        }
        Err(ScanErr::NoImage) => EXIT_NO_IMAGE,
        Err(ScanErr::Unsupported(m)) => {
            eprintln!("{m}");
            EXIT_UNSUPPORTED
        }
        Err(ScanErr::TooBig) => EXIT_TOO_BIG,
    }
}

// ------------------------------------------------------------------ parent

pub fn msg_no_image() -> String {
    crate::errcode::coded("err_attach_scan_noimage", &[], "This PDF page has no embedded image that can be read as a scan.")
}
pub fn msg_format(what: &str) -> String {
    crate::errcode::coded("err_attach_scan_format", &[what], format!("The scanned page uses an image format that is not supported ({what}). JPEG and gray or RGB Flate images are supported."))
}
pub fn msg_big() -> String {
    crate::errcode::coded("err_attach_scan_big", &[], "The image of this scanned page is too large to read.")
}
pub fn msg_page(page: &str, pages: &str) -> String {
    crate::errcode::coded("err_attach_scan_page", &[page, pages], format!("The PDF has no page {page} (it has {pages})."))
}

/// Parses what the child wrote (`OK` header + bytes).
pub fn parse_child_output(out: &[u8]) -> Result<PageImage, String> {
    let bad = || "unexpected output from the PDF page reader".to_string();
    let nl = out.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let head = std::str::from_utf8(&out[..nl]).map_err(|_| bad())?;
    let f: Vec<&str> = head.split('\t').collect();
    if f.len() != 9 || f[0] != "OK" {
        return Err(bad());
    }
    let mime = match f[1] {
        "image/jpeg" => "image/jpeg",
        "image/png" => "image/png",
        _ => return Err(bad()),
    };
    let n = |i: usize| f[i].parse::<usize>().map_err(|_| bad());
    let len = n(8)?;
    let data = &out[nl + 1..];
    if data.len() != len {
        return Err(bad());
    }
    Ok(PageImage { mime, width: n(2)? as u32, height: n(3)? as u32, rotate: n(4)? as u32, page: n(5)?, pages: n(6)?, images: n(7)?, data: data.to_vec() })
}

pub fn outcome(end: pdf::ChildEnd, timeout: Duration) -> Result<PageImage, String> {
    match end {
        pdf::ChildEnd::TimedOut => Err(pdf::msg_timeout(timeout)),
        pdf::ChildEnd::Capped(_) => Err(msg_big()),
        pdf::ChildEnd::Exited { code, out, err } => match code {
            Some(0) => parse_child_output(&out),
            Some(20) => Err(pdf::msg_encrypted()),
            Some(21) => Err(pdf::msg_pages()),
            Some(EXIT_NO_PAGE) => {
                let e = String::from_utf8_lossy(&err).trim().to_string();
                let (p, n) = e.split_once('/').unwrap_or(("?", "?"));
                Err(msg_page(p, n))
            }
            Some(EXIT_NO_IMAGE) => Err(msg_no_image()),
            Some(EXIT_UNSUPPORTED) => Err(msg_format(String::from_utf8_lossy(&err).trim())),
            Some(EXIT_TOO_BIG) => Err(msg_big()),
            Some(22) | Some(23) => {
                let m = String::from_utf8_lossy(&err).trim().to_string();
                Err(if m.is_empty() { "unknown failure".to_string() } else { m })
            }
            _ => Err(pdf::msg_crash()),
        },
    }
}

/// Runs the child on a PDF (blocking; the server calls it inside `spawn_blocking`).
pub fn scan_via_child(bytes: &[u8], page: usize) -> Result<PageImage, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not locate the executable: {e}"))?;
    let timeout = pdf::timeout_from_env();
    let p = page.to_string();
    outcome(pdf::run_isolated_with(&exe, &[SCAN_CHILD_ARG, &p], bytes, timeout)?, timeout)
}

// ------------------------------------------------------------------ HTTP

#[derive(serde::Deserialize)]
pub struct PageQuery {
    pub page: Option<usize>,
}

/// `POST /api/attach/pdf-page?page=N`: raw PDF body (up to 5 MB); answers with the page image itself
/// (`Content-Type` image/jpeg or image/png) and its facts in `X-Buriti-Pdf-*` headers. Nothing is written to disk.
pub async fn attach_pdf_page(
    axum::extract::Query(q): axum::extract::Query<PageQuery>,
    body: axum::body::Body,
) -> Result<axum::response::Response, (axum::http::StatusCode, String)> {
    use axum::http::{header, StatusCode};
    let bytes = axum::body::to_bytes(body, MAX_FILE_BYTES + 1).await.map_err(|_| (StatusCode::BAD_REQUEST, crate::attach::too_big()))?;
    if bytes.len() > MAX_FILE_BYTES {
        return Err((StatusCode::BAD_REQUEST, crate::attach::too_big()));
    }
    if !bytes[..bytes.len().min(1024)].windows(5).any(|w| w == b"%PDF-") {
        return Err((StatusCode::BAD_REQUEST, crate::errcode::coded("err_attach_notpdf", &[], "The file does not look like a PDF.")));
    }
    let page = q.page.unwrap_or(1);
    let r = tokio::task::spawn_blocking(move || scan_via_child(&bytes, page))
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "PDF page reader: internal failure".to_string()))?;
    let p = r.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    axum::response::Response::builder()
        .header(header::CONTENT_TYPE, p.mime)
        .header(header::CACHE_CONTROL, "no-store")
        .header("X-Buriti-Pdf-Page", p.page)
        .header("X-Buriti-Pdf-Pages", p.pages)
        .header("X-Buriti-Pdf-Rotate", p.rotate)
        .header("X-Buriti-Pdf-Images", p.images)
        .header("X-Buriti-Pdf-Width", p.width)
        .header("X-Buriti-Pdf-Height", p.height)
        .body(axum::body::Body::from(p.data))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[cfg(test)]
#[path = "pdf_scan_tests.rs"]
mod tests;
