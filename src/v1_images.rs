//! Images in `POST /v1/chat/completions` and `/v1/responses` (D103): `image_url` content parts holding a base64 data URL
//! with a PNG or a JPEG. Remote URLs are refused: this server never fetches anything.
//!
//! The chat page decodes and tiles in the browser (`image.rs`); here the server has to do it, and an image is untrusted
//! DATA. The decoders (`png`, `zune-jpeg`) therefore run in a CHILD PROCESS of Buriti itself, like the PDF and DOCX
//! readers (`crate::pdf`), so a panic or an abort (the release build aborts on panic) cannot take the server down. Memory
//! is bounded before anything is decoded: the file size, then the width, the height and the pixel count read from the
//! header.
//!
//! The child also builds the tiles the engine takes, the same way `prepareImage` in `web/index.html` does (white
//! background, a grid of slices of the stretched image, then the overview), so its output has a known size. The resampling
//! filter is a triangle filter written here; the browser's differs, so the pixels are close but not identical.
//!
//! Child protocol (`buriti --image-decode`): stdin = `tile`, `max_grid`, `overview_only`, `factor`, `min_pixels`,
//! `max_pixels` (u32 LE each), then the image file; stdout = `gx`, `gy` (u32 LE), then the tiles. With `factor` > 0 the
//! model takes one picture at its own size (Qwen3-VL): the output is `width`, `height`, then that one picture; exit 0 = ok, 22 = cannot decode (message on stderr), 23 = bad
//! input.

use std::io::{Cursor, Read, Write};

use serde_json::Value;

use crate::{
    image::{ChatImage, FitRule, MAX_FILE_BYTES, VisionCaps},
    pdf::ChildEnd,
};

/// Internal argument that turns the binary into an image decoder (stdin -> stdout).
pub const IMAGE_CHILD_ARG: &str = "--image-decode";
/// Largest side accepted, in pixels.
pub const MAX_SIDE: usize = 12_000;
/// Largest pixel count accepted: 24 megapixels are 72 MB of RGB (96 MB of RGBA while a PNG is decoded).
pub const MAX_PIXELS: usize = 24_000_000;
const MAX_TILE: usize = 2048;
const MAX_GRID: usize = 8;
const MAX_FACTOR: usize = 256;
const MAX_FIT_PIXELS: usize = 4096 * 4096;
pub(crate) const HEADER: usize = 24;
/// Bit of the third header word: one picture at an exact size (cover resize + centre crop; the starting frame of image-to-video).
pub(crate) const FLAG_EXACT: usize = 2;
/// Bit of the third header word: the whole picture at its own size (`[w u32][h u32][RGB]`), no resize (the image tools, a56). The file may be
/// up to `FULL_FILE_BYTES` for this mode only.
pub(crate) const FLAG_FULL: usize = 4;
/// Largest file the child reads in the `FLAG_FULL` mode (the chat modes keep `MAX_FILE_BYTES`).
pub(crate) const FULL_FILE_BYTES: usize = 25 * 1024 * 1024;

const EXIT_FAILED: i32 = 22;
const EXIT_BAD_INPUT: i32 = 23;

/// Images of one `/v1` request (A21-S26; the Ollama-style `/api/chat` keeps its limit of one, `image::MAX_IMAGES_PER_REQUEST`). Each
/// image costs context and decoding time, so the limit is small and the refusal says it. Several in ONE message are allowed: the
/// prompt gets one `<__media__>` marker per image (`native::vision::prompt::mark_messages`).
pub const MAX_V1_IMAGES: usize = 4;

/// Planted defects of the `/v1` images (tests only; always false in the program): 1 = the limit is one too high, 2 = `place_images`
/// does not point the image at its message, 3 = the sentinel is left in the text.
#[cfg(test)]
pub(crate) fn plant_img(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A21_IMAGES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant_img(_n: u32) -> bool {
    false
}

/// One image of the request, still as the file the client sent.
#[derive(Debug)]
pub struct RawImage {
    /// index of the message it belongs to
    pub msg: usize,
    pub data: Vec<u8>,
    /// `detail: "low"`: only the overview tile
    pub overview_only: bool,
}

const PNG_SIG: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The file of a `data:image/(png|jpeg);base64,...` URL.
pub fn parse_data_url(url: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("`image_url.url` must be a base64 data URL (data:image/png;base64,... or data:image/jpeg;base64,...). Remote URLs are not accepted: this server does not fetch anything.".into());
    };
    let (meta, b64) = rest.split_once(',').ok_or("Invalid data URL: no comma.")?;
    let mime = meta.strip_suffix(";base64").ok_or("The image data URL must be base64 encoded (`;base64,`).")?.to_ascii_lowercase();
    let sig: &[u8] = match mime.as_str() {
        "image/png" => PNG_SIG,
        "image/jpeg" | "image/jpg" => &[0xFF, 0xD8, 0xFF],
        _ => return Err("Only PNG and JPEG images are accepted.".into()),
    };
    let too_big = || format!("The image is too large (limit of {} MB per file).", MAX_FILE_BYTES / (1024 * 1024));
    // checked on the text, before decoding
    if b64.len() > MAX_FILE_BYTES.div_ceil(3) * 4 {
        return Err(too_big());
    }
    if b64.is_empty() || b64.len() % 4 != 0 {
        return Err("The image is not valid base64 (wrong length).".into());
    }
    let pad = b64.bytes().rev().take(2).take_while(|&c| c == b'=').count();
    let data = crate::image::b64_decode_exact(b64, b64.len() / 4 * 3 - pad).map_err(|_| "The image is not valid base64.".to_string())?;
    if data.len() > MAX_FILE_BYTES {
        return Err(too_big());
    }
    if !data.starts_with(sig) {
        return Err(format!("The content is not a {mime} file."));
    }
    Ok(data)
}

/// Takes the `image_url` parts out of `messages` (the other parts stay, and are checked by the usual message parser).
/// `msg` is the index in `messages`.
pub fn take_images(body: &mut Value) -> Result<Vec<RawImage>, String> {
    take_images_tagged(body, false)
}

/// The text that stands for image `k` in the message while `tools::plan` renders the messages (A21-S26): U+E000 on both sides, so it
/// cannot be typed by accident and no template changes it.
fn sentinel(k: usize) -> String {
    format!("\u{E000}buriti-image-{k}\u{E000}")
}

/// `take_images`; with `tag` each image part becomes a text part with the sentinel of its number instead of disappearing, so that
/// `place_images` can find, in the messages a tool template produced, the one that holds each image.
pub fn take_images_tagged(body: &mut Value, tag: bool) -> Result<Vec<RawImage>, String> {
    let mut out: Vec<RawImage> = Vec::new();
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else { return Ok(out) };
    for (mi, m) in messages.iter_mut().enumerate() {
        let user = m.get("role").and_then(Value::as_str) == Some("user");
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else { continue };
        let is_image = |p: &Value| p.get("type").and_then(Value::as_str) == Some("image_url");
        for p in parts.iter().filter(|p| is_image(p)) {
            if !user {
                return Err("Images are only accepted in user messages.".into());
            }
            if out.len() >= MAX_V1_IMAGES + usize::from(plant_img(1)) {
                return Err(format!("Only {MAX_V1_IMAGES} images per request are supported; remove the earlier images from the history."));
            }
            let iu = p.get("image_url").and_then(Value::as_object).ok_or("An `image_url` part needs the object `image_url` with a `url`.")?;
            if let Some(k) = iu.keys().find(|k| !matches!(k.as_str(), "url" | "detail")) {
                return Err(format!("`image_url.{k}` is not supported."));
            }
            let overview_only = match iu.get("detail").filter(|d| !d.is_null()).map(Value::as_str) {
                None | Some(Some("auto" | "high")) => false,
                Some(Some("low")) => true,
                _ => return Err("`image_url.detail` must be `auto`, `low` or `high`.".into()),
            };
            let url = iu.get("url").and_then(Value::as_str).ok_or("`image_url.url` is missing.")?;
            out.push(RawImage { msg: mi, data: parse_data_url(url)?, overview_only });
        }
        if tag {
            let first = out.len() - parts.iter().filter(|p| is_image(p)).count();
            let mut k = first;
            for p in parts.iter_mut().filter(|p| is_image(p)) {
                *p = serde_json::json!({ "type": "text", "text": sentinel(k) });
                k += 1;
            }
        } else {
            parts.retain(|p| !is_image(p));
        }
    }
    Ok(out)
}

/// After `tools::plan`: finds the sentinel of each image in the rendered `messages`, turns it into the mark of `media_order` (the picture stays where
/// it was written), and points the image at that message
/// (a tool template may merge, move or add messages, so the index of the request is no longer the right one). A sentinel that is
/// missing or appears twice is an error, never a guess.
pub fn place_images(messages: &mut [crate::engine::ChatMsg], images: &mut [RawImage]) -> Result<(), String> {
    for m in messages.iter_mut() {
        m.content = crate::media_order::scrub(&m.content); // a typed mark is not a picture
    }
    for (k, im) in images.iter_mut().enumerate() {
        let s = sentinel(k);
        let mut hits = messages.iter().enumerate().filter(|(_, m)| m.content.contains(&s)).map(|(i, m)| (i, m.content.matches(&s).count()));
        let (at, n) = hits.next().ok_or("The chat template of this model dropped an image of the request; send the images in a user message.")?;
        if n != 1 || hits.next().is_some() {
            return Err("An image placeholder appears more than once in the prompt; remove it from the text.".into());
        }
        if messages[at].role != "user" {
            return Err("Images are only accepted in user messages.".into());
        }
        if !plant_img(3) {
            messages[at].content = messages[at].content.replace(&s, crate::media_order::IMAGE);
        }
        if !plant_img(2) {
            im.msg = at;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ decoding (runs in the child)

#[derive(Debug)]
pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

fn check_size(w: usize, h: usize) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("the image is empty".into());
    }
    if w > MAX_SIDE || h > MAX_SIDE || w.saturating_mul(h) > MAX_PIXELS {
        return Err(format!("the image is {w} x {h} pixels; the limit is {} megapixels and {MAX_SIDE} pixels per side", MAX_PIXELS / 1_000_000));
    }
    Ok(())
}

/// Blends a pixel with alpha over white, as the page's canvas does.
fn over_white(c: u8, a: u8) -> u8 {
    ((c as u32 * a as u32 + 255 * (255 - a as u32) + 127) / 255) as u8
}

fn decode_png(data: &[u8]) -> Result<Rgb, String> {
    let err = |e: png::DecodingError| format!("not a readable PNG ({e})");
    let mut dec = png::Decoder::new_with_limits(Cursor::new(data), png::Limits { bytes: 64 * 1024 * 1024 });
    dec.set_ignore_text_chunk(true);
    dec.set_ignore_iccp_chunk(true);
    let info = dec.read_header_info().map_err(err)?;
    check_size(info.width as usize, info.height as usize)?; // before any pixel buffer
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(err)?;
    if reader.info().animation_control.is_some() {
        return Err("animated PNG is not supported".into());
    }
    let exif = reader.info().exif_metadata.as_ref().map(|e| e.to_vec());
    let mut buf = vec![0; reader.output_buffer_size().ok_or("the PNG is too large")?];
    let out = reader.next_frame(&mut buf).map_err(err)?;
    buf.truncate(out.buffer_size());
    let (w, h) = (out.width as usize, out.height as usize);
    let rgb: Vec<u8> = match out.color_type {
        png::ColorType::Rgb => buf,
        png::ColorType::Rgba => buf.chunks_exact(4).flat_map(|p| [over_white(p[0], p[3]), over_white(p[1], p[3]), over_white(p[2], p[3])]).collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&v| [v, v, v]).collect(),
        png::ColorType::GrayscaleAlpha => buf.chunks_exact(2).flat_map(|p| [over_white(p[0], p[1]); 3]).collect(),
        png::ColorType::Indexed => return Err("the PNG palette could not be expanded".into()),
    };
    if rgb.len() != w * h * 3 {
        return Err("not a readable PNG (unexpected size)".into());
    }
    Ok(orient(Rgb { w, h, data: rgb }, exif.as_deref().map_or(1, orientation)))
}

fn decode_jpeg(data: &[u8]) -> Result<Rgb, String> {
    use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let err = |e: zune_jpeg::errors::DecodeErrors| format!("not a readable JPEG ({e:?})");
    // strict: a cut or corrupt file is an error, not a half-grey picture
    let opts = DecoderOptions::default().set_strict_mode(true).set_max_width(MAX_SIDE).set_max_height(MAX_SIDE).jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), opts);
    dec.decode_headers().map_err(err)?;
    let info = dec.info().ok_or("not a readable JPEG (no header)")?;
    let (w, h) = (info.width as usize, info.height as usize);
    check_size(w, h)?; // before any pixel buffer
    if !matches!(dec.input_colorspace(), Some(ColorSpace::YCbCr | ColorSpace::Luma | ColorSpace::RGB)) {
        return Err("only RGB and grayscale JPEG are supported (not CMYK)".into());
    }
    let exif = dec.exif().cloned();
    let pixels = dec.decode().map_err(err)?;
    if pixels.len() != w * h * 3 {
        return Err("not a readable JPEG (unexpected size)".into());
    }
    Ok(orient(Rgb { w, h, data: pixels }, exif.as_deref().map_or(1, orientation)))
}

pub fn decode(data: &[u8]) -> Result<Rgb, String> {
    if data.starts_with(PNG_SIG) {
        decode_png(data)
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(data)
    } else {
        Err("only PNG and JPEG are supported".into())
    }
}

/// The EXIF orientation tag (1..=8) of an EXIF block; 1 when there is none or it cannot be read.
fn orientation(exif: &[u8]) -> u8 {
    let t = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let le = match t.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return 1,
    };
    let u16at = |o: usize| t.get(o..o.checked_add(2)?).map(|b| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let u32at = |o: usize| t.get(o..o.checked_add(4)?).map(|b| if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) });
    let Some(ifd) = u32at(4).map(|v| v as usize) else { return 1 };
    let n = u16at(ifd).unwrap_or(0) as usize;
    (0..n.min(256))
        .filter_map(|i| ifd.checked_add(2 + 12 * i))
        .find(|&e| u16at(e) == Some(0x0112))
        .and_then(|e| u16at(e + 8))
        .filter(|v| (1..=8).contains(v))
        .map_or(1, |v| v as u8)
}

/// Applies an EXIF orientation (browsers do it by default, so the chat page does too).
fn orient(img: Rgb, o: u8) -> Rgb {
    if o <= 1 || o > 8 {
        return img;
    }
    let (w, h) = (img.w, img.h);
    let (nw, nh) = if o >= 5 { (h, w) } else { (w, h) };
    let mut data = vec![0u8; img.data.len()];
    for y in 0..nh {
        for x in 0..nw {
            let (sx, sy) = match o {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let (d, s) = ((y * nw + x) * 3, (sy * w + sx) * 3);
            data[d..d + 3].copy_from_slice(&img.data[s..s + 3]);
        }
    }
    Rgb { w: nw, h: nh, data }
}

// ------------------------------------------------------------------ resizing and tiles

/// For each output position: the first input index and the (normalised) weights of a triangle filter.
fn weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    let support = scale.max(1.0);
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = (center - support).floor().max(0.0) as usize;
            let hi = ((center + support).ceil() as usize).min(src);
            let mut w: Vec<f32> = (lo..hi).map(|k| (1.0 - ((k as f64 + 0.5 - center) / support).abs()).max(0.0) as f32).collect();
            let sum: f32 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= sum);
            (lo, w)
        })
        .collect()
}

/// Separable triangle-filter resize of an RGB image (area-weighted when shrinking, bilinear when enlarging).
pub fn resize(src: &Rgb, dw: usize, dh: usize) -> Rgb {
    let (wx, wy) = (weights(src.w, dw), weights(src.h, dh));
    let mut mid = vec![0u8; dw * src.h * 3];
    for (row, out) in src.data.chunks_exact(src.w * 3).zip(mid.chunks_exact_mut(dw * 3)) {
        for (px, (lo, w)) in out.chunks_exact_mut(3).zip(&wx) {
            let mut acc = [0.0f32; 3];
            for (k, &c) in w.iter().enumerate() {
                let p = &row[(lo + k) * 3..(lo + k) * 3 + 3];
                for j in 0..3 {
                    acc[j] += c * p[j] as f32;
                }
            }
            for j in 0..3 {
                px[j] = (acc[j] + 0.5) as u8;
            }
        }
    }
    let stride = dw * 3;
    let mut data = vec![0u8; stride * dh];
    let mut acc = vec![0.0f32; stride];
    for (out, (lo, w)) in data.chunks_exact_mut(stride).zip(&wy) {
        acc.iter_mut().for_each(|v| *v = 0.0);
        for (k, &c) in w.iter().enumerate() {
            for (a, &p) in acc.iter_mut().zip(&mid[(lo + k) * stride..(lo + k + 1) * stride]) {
                *a += c * p as f32;
            }
        }
        for (o, &a) in out.iter_mut().zip(&acc) {
            *o = (a + 0.5) as u8;
        }
    }
    Rgb { w: dw, h: dh, data }
}

/// The grid of slices and the tiles (slices row by row, then the overview), as `prepareImage` in the chat page.
pub fn make_tiles(img: &Rgb, tile: usize, max_grid: usize, overview_only: bool) -> ((usize, usize), Vec<Vec<u8>>) {
    let big = img.w.max(img.h) > tile && !overview_only && max_grid > 0;
    let (gx, gy) = if big { (max_grid.min(img.w.div_ceil(tile)), max_grid.min(img.h.div_ceil(tile))) } else { (0, 0) };
    let mut tiles = Vec::with_capacity(gx * gy + 1);
    if big {
        let r = resize(img, gx * tile, gy * tile);
        for y in 0..gy {
            for x in 0..gx {
                let mut t = Vec::with_capacity(tile * tile * 3);
                for row in 0..tile {
                    let at = ((y * tile + row) * r.w + x * tile) * 3;
                    t.extend_from_slice(&r.data[at..at + tile * 3]);
                }
                tiles.push(t);
            }
        }
    }
    tiles.push(resize(img, tile, tile).data);
    ((gx, gy), tiles)
}

/// The child's whole job: request bytes in, answer bytes out.
pub fn child_run(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() < HEADER {
        return Err("short input".into());
    }
    let at = |o: usize| u32::from_le_bytes([input[o], input[o + 1], input[o + 2], input[o + 3]]) as usize;
    let (tile, max_grid, overview_only, turn) = (at(0), at(4), at(8) & 1 != 0, (at(8) >> 8) as u8);
    if at(8) & FLAG_EXACT != 0 {
        return crate::videogen::first_frame::child_exact(&input[HEADER..], at(0), at(4));
    }
    if at(8) & FLAG_FULL != 0 {
        let img = decode(&input[HEADER..])?;
        let mut out = Vec::with_capacity(8 + img.data.len());
        out.extend_from_slice(&(img.w as u32).to_le_bytes());
        out.extend_from_slice(&(img.h as u32).to_le_bytes());
        out.extend(img.data);
        return Ok(out);
    }
    let rule = FitRule { factor: at(12), min_pixels: at(16), max_pixels: at(20) };
    if rule.factor > 0 {
        if rule.factor > MAX_FACTOR || rule.max_pixels > MAX_FIT_PIXELS || rule.min_pixels > rule.max_pixels || rule.max_pixels < rule.factor * rule.factor {
            return Err("unsupported image size rule".into());
        }
        let img = orient(decode(&input[HEADER..])?, turn);
        let (w, h) = rule.fit(img.w, img.h);
        if !rule.accepts(w, h) {
            return Err("this image shape cannot be resized for the model".into());
        }
        let mut out = Vec::with_capacity(8 + w * h * 3);
        out.extend_from_slice(&(w as u32).to_le_bytes());
        out.extend_from_slice(&(h as u32).to_le_bytes());
        out.extend(resize(&img, w, h).data);
        return Ok(out);
    }
    if tile == 0 || tile > MAX_TILE || max_grid > MAX_GRID {
        return Err("unsupported tile size or grid".into());
    }
    let t_dec = std::time::Instant::now();
    let img = orient(decode(&input[HEADER..])?, turn);
    let dec_s = t_dec.elapsed().as_secs_f32();
    let t_tile = std::time::Instant::now();
    // factor == 0: the slot of `min_pixels` carries `longest_edge` (0 = none), so the header and the old callers do not change
    let longest_edge = at(16);
    let ((gx, gy), tiles) = if longest_edge > 0 {
        if longest_edge < tile || longest_edge > MAX_TILE * 4 {
            return Err("unsupported longest edge".into());
        }
        let ((gx, gy), mut t) = crate::native::vision::lanczos::idefics3_tiles(&img.data, img.w, img.h, tile, longest_edge)?;
        if gx > max_grid || gy > max_grid {
            return Err("unsupported tile grid".into());
        }
        if overview_only {
            t = vec![t.pop().unwrap_or_default()];
            ((0, 0), t)
        } else {
            ((gx, gy), t)
        }
    } else {
        make_tiles(&img, tile, max_grid, overview_only)
    };
    if std::env::var_os("BURITI_DIAG").is_some() {
        // the parent prints the child's stderr when it exits normally (the child's own start-up is in the parent's round trip)
        eprintln!("decode {dec_s:.3}s ({}x{}), tiles {:.3}s", img.w, img.h, t_tile.elapsed().as_secs_f32());
    }
    let mut out = Vec::with_capacity(8 + tiles.len() * tile * tile * 3);
    out.extend_from_slice(&(gx as u32).to_le_bytes());
    out.extend_from_slice(&(gy as u32).to_le_bytes());
    for t in tiles {
        out.extend(t);
    }
    Ok(out)
}

/// Body of the child process (`buriti --image-decode`): returns the exit code.
pub fn child_main() -> i32 {
    if let Some(code) = crate::pdf::reader_child_setup() {
        return code;
    }
    let max = HEADER + FULL_FILE_BYTES;
    let mut buf = Vec::new();
    // the larger file is accepted only in the FLAG_FULL mode (the third header word); every other mode keeps MAX_FILE_BYTES
    let full = |b: &[u8]| b.len() >= HEADER && u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize & FLAG_FULL != 0;
    if std::io::stdin().lock().take(max as u64 + 1).read_to_end(&mut buf).is_err() || buf.len() <= HEADER || buf.len() > max || (buf.len() > HEADER + MAX_FILE_BYTES && !full(&buf)) {
        eprintln!("invalid input");
        return EXIT_BAD_INPUT;
    }
    match child_run(&buf) {
        Ok(out) => {
            let mut so = std::io::stdout().lock();
            if so.write_all(&out).and_then(|_| so.flush()).is_err() {
                return EXIT_FAILED;
            }
            0
        }
        Err(e) => {
            eprintln!("{e}");
            EXIT_FAILED
        }
    }
}

// ------------------------------------------------------------------ parent

pub(crate) fn run_decoder(input: &[u8], out_cap: usize) -> Result<Vec<u8>, String> {
    // the test harness is not the Buriti binary, so unit tests decode in process (the real child: tests/image_child.rs)
    if cfg!(test) {
        let _ = out_cap;
        return child_run(input);
    }
    const FAILED: &str = "the image decoder failed (the file may be corrupted or too complex)";
    let exe = std::env::current_exe().map_err(|e| format!("cannot find the executable: {e}"))?;
    let t_child = std::time::Instant::now();
    let ended = crate::pdf::run_isolated_capped(&exe, IMAGE_CHILD_ARG, input, crate::pdf::timeout_from_env(), out_cap)?;
    if std::env::var_os("BURITI_DIAG").is_some() {
        if let ChildEnd::Exited { code: Some(0), err, .. } = &ended {
            eprintln!("[v1] diag image child: round trip {:.2}s, inside the child: {}", t_child.elapsed().as_secs_f32(), String::from_utf8_lossy(err).trim());
        }
    }
    match ended {
        ChildEnd::Exited { code: Some(0), out, .. } => Ok(out),
        ChildEnd::Exited { code: Some(EXIT_FAILED), err, .. } => Err(String::from_utf8_lossy(&err).trim().chars().take(300).collect()),
        ChildEnd::Exited { .. } | ChildEnd::Capped(_) => Err(FAILED.into()),
        ChildEnd::TimedOut => Err("decoding the image took too long and was cancelled".into()),
    }
}

/// Decodes and tiles one image for an engine with `caps`. Blocking (call it inside `spawn_blocking`).
pub fn to_chat_image(raw: &RawImage, caps: VisionCaps) -> Result<ChatImage, String> {
    to_chat_image_turned(raw, caps, 0)
}

/// Like `to_chat_image`, turning the picture `rotate` degrees clockwise first (the `/Rotate` of a scanned PDF page).
pub fn to_chat_image_turned(raw: &RawImage, caps: VisionCaps, rotate: u32) -> Result<ChatImage, String> {
    let size = caps.tile * caps.tile * 3;
    let max_out = match caps.fit {
        Some(r) => 8 + r.max_pixels * 3,
        None => 8 + (caps.max_grid * caps.max_grid + 1) * size,
    };
    let rule = caps.fit.map_or([0, caps.longest_edge, 0], |r| [r.factor, r.min_pixels, r.max_pixels]);
    let mut input = Vec::with_capacity(HEADER + raw.data.len());
    // the third word: bit 0 = overview only, bits 8 and up = the EXIF orientation that makes the turn
    let turn: usize = match rotate { 90 => 6, 180 => 3, 270 => 8, _ => 0 };
    for v in [caps.tile, caps.max_grid, raw.overview_only as usize | (turn << 8)].into_iter().chain(rule) {
        input.extend_from_slice(&(v as u32).to_le_bytes());
    }
    input.extend_from_slice(&raw.data);
    // one byte above the largest answer, so that a full answer is not mistaken for a cut one
    let out = run_decoder(&input, max_out + 1).map_err(|e| format!("Cannot read the image: {e}."))?;
    let bad = || "Cannot read the image: the decoder gave an unexpected answer.".to_string();
    if out.len() < 8 {
        return Err(bad());
    }
    let at = |o: usize| u32::from_le_bytes([out[o], out[o + 1], out[o + 2], out[o + 3]]) as usize;
    let (gx, gy) = (at(0), at(4));
    if let Some(r) = caps.fit {
        // here the two numbers are the width and the height of the one picture
        if !r.accepts(gx, gy) || out.len() != 8 + gx * gy * 3 {
            return Err(bad());
        }
        return Ok(ChatImage { msg: raw.msg, grid: (0, 0), tiles: vec![out[8..].to_vec()], size: Some((gx, gy)) });
    }
    let n = if gx > 0 && gy > 0 { gx * gy + 1 } else { 1 };
    if gx > caps.max_grid || gy > caps.max_grid || out.len() != 8 + n * size {
        return Err(bad());
    }
    Ok(ChatImage { msg: raw.msg, grid: (gx, gy), tiles: out[8..].chunks_exact(size).map(<[u8]>::to_vec).collect(), size: None })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub fn png_bytes(w: u32, h: u32, color: png::ColorType, depth: png::BitDepth, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, w, h);
            e.set_color(color);
            e.set_depth(depth);
            e.write_header().unwrap().write_image_data(data).unwrap();
        }
        out
    }

    /// A baseline grayscale JPEG of `bw × bh` flat 8x8 blocks (only DC coefficients, quantisation 1).
    pub fn gray_jpeg(bw: usize, bh: usize, level: impl Fn(usize, usize) -> u8, exif_orientation: Option<u16>) -> Vec<u8> {
        let mut j = vec![0xFF, 0xD8];
        let seg = |j: &mut Vec<u8>, marker: u8, body: &[u8]| {
            j.extend_from_slice(&[0xFF, marker]);
            j.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
            j.extend_from_slice(body);
        };
        if let Some(o) = exif_orientation {
            let mut e = b"Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
            e.extend_from_slice(&o.to_be_bytes());
            e.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
            seg(&mut j, 0xE1, &e);
        }
        let mut q = vec![0u8];
        q.extend([1u8; 64]);
        seg(&mut j, 0xDB, &q);
        let (w, h) = ((bw * 8) as u16, (bh * 8) as u16);
        let mut sof = vec![8];
        sof.extend_from_slice(&h.to_be_bytes());
        sof.extend_from_slice(&w.to_be_bytes());
        sof.extend_from_slice(&[1, 1, 0x11, 0]);
        seg(&mut j, 0xC0, &sof);
        // DC table: categories 0..=11, all with 4-bit codes; AC table: only end-of-block, 1 bit
        let mut dc = vec![0x00, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        dc.extend(0..12u8);
        seg(&mut j, 0xC4, &dc);
        seg(&mut j, 0xC4, &[0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        seg(&mut j, 0xDA, &[1, 1, 0x00, 0, 63, 0]);
        let (mut acc, mut n, mut prev) = (0u32, 0u32, 0i32);
        let put = |j: &mut Vec<u8>, acc: &mut u32, n: &mut u32, code: u32, len: u32| {
            for i in (0..len).rev() {
                *acc = (*acc << 1) | ((code >> i) & 1);
                *n += 1;
                if *n == 8 {
                    j.push(*acc as u8);
                    if *acc == 0xFF {
                        j.push(0);
                    }
                    *acc = 0;
                    *n = 0;
                }
            }
        };
        for by in 0..bh {
            for bx in 0..bw {
                let v = (level(bx, by) as i32 - 128) * 8;
                let diff = v - prev;
                prev = v;
                let cat = 32 - diff.unsigned_abs().leading_zeros();
                put(&mut j, &mut acc, &mut n, cat, 4);
                let bits = if diff >= 0 { diff as u32 } else { (diff - 1) as u32 & ((1 << cat) - 1) };
                put(&mut j, &mut acc, &mut n, bits, cat);
                put(&mut j, &mut acc, &mut n, 0, 1);
            }
        }
        while n != 0 {
            put(&mut j, &mut acc, &mut n, 1, 1);
        }
        j.extend_from_slice(&[0xFF, 0xD9]);
        j
    }

    pub fn data_url(mime: &str, file: &[u8]) -> String {
        format!("data:{mime};base64,{}", crate::audio::b64_encode(file))
    }

    #[test]
    fn data_urls_only_png_and_jpeg_and_nothing_remote() {
        let png = png_bytes(2, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(parse_data_url(&data_url("image/png", &png)).unwrap(), png);
        let err = |u: &str| parse_data_url(u).unwrap_err();
        for remote in ["http://example.com/a.png", "https://example.com/a.png", "file:///etc/passwd", "a.png"] {
            assert!(err(remote).contains("does not fetch"), "{remote}");
        }
        assert!(err(&data_url("image/gif", b"GIF89a")).contains("PNG and JPEG"));
        assert!(err(&data_url("image/jpeg", &png)).contains("not a image/jpeg"));
        assert!(err("data:image/png,rawtext").contains("base64"));
        assert!(err("data:image/png;base64,abc").contains("base64"));
        assert!(err("data:image/png;base64,****").contains("base64"));
        let huge = format!("data:image/png;base64,{}", "A".repeat(MAX_FILE_BYTES.div_ceil(3) * 4 + 4));
        assert!(err(&huge).contains("too large"));
    }

    #[test]
    fn image_parts_are_taken_out_and_the_rest_stays() {
        let url = data_url("image/png", &png_bytes(1, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3]));
        let img = json!({ "type": "image_url", "image_url": { "url": url } });
        let mut body = json!({ "messages": [{ "role": "system", "content": "s" }, { "role": "user", "content": [{ "type": "text", "text": "what" }, img] }] });
        let r = take_images(&mut body).unwrap();
        assert_eq!((r.len(), r[0].msg, r[0].overview_only), (1, 1, false));
        assert_eq!(body["messages"][1]["content"], json!([{ "type": "text", "text": "what" }]));
        let one = |part: Value, role: &str| take_images(&mut json!({ "messages": [{ "role": role, "content": [part] }] }));
        assert!(one(json!({ "type": "image_url", "image_url": { "url": url, "detail": "low" } }), "user").unwrap()[0].overview_only);
        assert!(one(img.clone(), "assistant").unwrap_err().contains("user messages"));
        assert!(one(json!({ "type": "image_url", "image_url": { "url": url, "detail": "ultra" } }), "user").unwrap_err().contains("detail"));
        assert!(one(json!({ "type": "image_url", "image_url": { "url": url, "file_id": "x" } }), "user").unwrap_err().contains("file_id"));
        assert!(one(json!({ "type": "image_url", "image_url": url }), "user").unwrap_err().contains("object"));
        // A21-S26: up to MAX_V1_IMAGES, in one message or several, in the order sent; one more is refused
        let mut two = json!({ "messages": [{ "role": "user", "content": [img.clone(), img.clone()] }, { "role": "user", "content": [img.clone()] }] });
        let r = take_images(&mut two).unwrap();
        assert_eq!(r.iter().map(|i| i.msg).collect::<Vec<_>>(), vec![0, 0, 1]);
        assert_eq!(two["messages"][0]["content"], json!([]));
        let mut many = json!({ "messages": [{ "role": "user", "content": vec![img.clone(); MAX_V1_IMAGES] }] });
        assert_eq!(take_images(&mut many).unwrap().len(), MAX_V1_IMAGES);
        let mut over = json!({ "messages": [{ "role": "user", "content": vec![img.clone(); MAX_V1_IMAGES + 1] }] });
        assert!(take_images(&mut over).unwrap_err().contains("per request"));
    }

    /// A21-S26: with `tag` the image parts stay as sentinels; `place_images` finds them in the rendered messages (merged or moved),
    /// turns them into marks and re-points the images. Planted: `BURITI_PLANT_A21_IMAGES=2` (not re-pointed) and `=3` (sentinel left).
    #[test]
    fn tagged_images_are_placed_after_rendering() {
        use crate::engine::ChatMsg;
        let url = data_url("image/png", &png_bytes(1, 1, png::ColorType::Rgb, png::BitDepth::Eight, &[1, 2, 3]));
        let img = json!({ "type": "image_url", "image_url": { "url": url } });
        let mut body = json!({ "messages": [{ "role": "user", "content": [img.clone(), { "type": "text", "text": "a" }] }, { "role": "assistant", "content": "x" }, { "role": "user", "content": [{ "type": "text", "text": "b" }, img.clone()] }] });
        let mut raw = take_images_tagged(&mut body, true).unwrap();
        assert_eq!(raw.iter().map(|i| i.msg).collect::<Vec<_>>(), vec![0, 2]);
        let text = |i: usize| crate::openai::content_text(&body["messages"][i]["content"]).unwrap();
        assert_eq!((text(0), text(2)), (format!("{}a", sentinel(0)), format!("b{}", sentinel(1))));
        // a template that moved things: a system message first, the second picture's turn at index 2 -> 1 after a merge
        let mut rendered = vec![ChatMsg { role: "system".into(), content: "s".into() }, ChatMsg { role: "user".into(), content: text(0) }, ChatMsg { role: "user".into(), content: text(2) }];
        place_images(&mut rendered, &mut raw).unwrap();
        assert_eq!(raw.iter().map(|i| i.msg).collect::<Vec<_>>(), vec![1, 2]);
        let mark = crate::media_order::IMAGE;
        assert_eq!((&rendered[1].content, &rendered[2].content), (&format!("{mark}a"), &format!("b{mark}")), "each where it was written");
        // lost, duplicated, or in a message that is not the user's: refused
        let mut lost = vec![ChatMsg { role: "user".into(), content: "a".into() }];
        assert!(place_images(&mut lost, &mut take_images_tagged(&mut json!({ "messages": [{ "role": "user", "content": [img.clone()] }] }), true).unwrap()).unwrap_err().contains("dropped"));
        let mut twice = vec![ChatMsg { role: "user".into(), content: format!("{0}{0}", sentinel(0)) }];
        assert!(place_images(&mut twice, &mut take_images_tagged(&mut json!({ "messages": [{ "role": "user", "content": [img.clone()] }] }), true).unwrap()).unwrap_err().contains("more than once"));
        let mut sys = vec![ChatMsg { role: "system".into(), content: sentinel(0) }];
        assert!(place_images(&mut sys, &mut take_images_tagged(&mut json!({ "messages": [{ "role": "user", "content": [img] }] }), true).unwrap()).unwrap_err().contains("user messages"));
    }

    #[test]
    fn png_color_types_become_rgb_over_white() {
        use png::{BitDepth as D, ColorType as C};
        let px = |c, d, data: &[u8]| decode(&png_bytes(1, 1, c, d, data)).unwrap().data;
        assert_eq!(px(C::Rgb, D::Eight, &[10, 20, 30]), [10, 20, 30]);
        assert_eq!(px(C::Rgba, D::Eight, &[10, 20, 30, 255]), [10, 20, 30]);
        assert_eq!(px(C::Rgba, D::Eight, &[0, 0, 0, 0]), [255, 255, 255]);
        assert_eq!(px(C::Rgba, D::Eight, &[0, 100, 255, 128]), [127, 177, 255]);
        assert_eq!(px(C::Grayscale, D::Eight, &[77]), [77, 77, 77]);
        assert_eq!(px(C::GrayscaleAlpha, D::Eight, &[0, 0]), [255, 255, 255]);
        assert_eq!(px(C::Rgb, D::Sixteen, &[10, 99, 20, 99, 30, 99]), [10, 20, 30]);
        assert_eq!(px(C::Grayscale, D::One, &[0x80]), [255, 255, 255]);
    }

    #[test]
    fn jpeg_decodes_and_follows_the_exif_orientation() {
        // 16x8: left block dark, right block light
        let level = |x: usize, _: usize| if x == 0 { 40 } else { 200 };
        let img = decode(&gray_jpeg(2, 1, level, None)).unwrap();
        assert_eq!((img.w, img.h), (16, 8));
        let at = |i: &Rgb, x: usize, y: usize| i.data[(y * i.w + x) * 3];
        assert_eq!((at(&img, 0, 0), at(&img, 15, 7)), (40, 200));
        // orientation 6 = rotate 90 degrees clockwise: the left side ends up on top
        let r = decode(&gray_jpeg(2, 1, level, Some(6))).unwrap();
        assert_eq!((r.w, r.h), (8, 16));
        assert_eq!((at(&r, 0, 0), at(&r, 7, 15)), (40, 200));
        let r = decode(&gray_jpeg(2, 1, level, Some(8))).unwrap();
        assert_eq!((at(&r, 0, 0), at(&r, 7, 15)), (200, 40));
        let r = decode(&gray_jpeg(2, 1, level, Some(3))).unwrap();
        assert_eq!((r.w, at(&r, 0, 0), at(&r, 15, 0)), (16, 200, 40));
    }

    #[test]
    fn broken_and_oversized_files_are_errors() {
        let good = png_bytes(64, 64, png::ColorType::Rgb, png::BitDepth::Eight, &[7; 64 * 64 * 3]);
        assert!(decode(&good).is_ok());
        assert!(decode(&good[..good.len() / 2]).is_err(), "cut PNG");
        let jpg = gray_jpeg(16, 16, |x, y| (x * 13 + y * 7) as u8, None);
        assert!(decode(&jpg).is_ok());
        assert!(decode(&jpg[..jpg.len() - 40]).is_err(), "cut JPEG");
        assert!(decode(b"\x89PNG\r\n\x1a\njunk").is_err());
        assert!(decode(&[0xFF, 0xD8, 0xFF, 0x00, 1, 2, 3]).is_err());
        assert!(decode(b"BM....").is_err());
        // a bomb: the header alone says 11000 x 11000 (121 megapixels); refused before the pixels are touched
        let mut bomb = png_bytes(1, 1, png::ColorType::Grayscale, png::BitDepth::Eight, &[0]);
        bomb[16..20].copy_from_slice(&11000u32.to_be_bytes());
        bomb[20..24].copy_from_slice(&11000u32.to_be_bytes());
        let crc = {
            let mut h = flate2::Crc::new();
            h.update(&bomb[12..29]);
            h.sum()
        };
        bomb[29..33].copy_from_slice(&crc.to_be_bytes());
        assert!(decode(&bomb).err().unwrap().contains("megapixels"));
        let mut wide = gray_jpeg(1, 1, |_, _| 0, None);
        let sof = wide.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
        wide[sof + 5..sof + 9].copy_from_slice(&[0x2A, 0xF8, 0x2A, 0xF8]); // 11000 x 11000
        assert!(decode(&wide).err().unwrap().contains("megapixels"));
    }

    #[test]
    fn resize_keeps_flat_colors_and_averages_when_shrinking() {
        let flat = Rgb { w: 7, h: 5, data: [10u8, 100, 250].repeat(35) };
        for (w, h) in [(3, 2), (20, 11), (7, 5)] {
            assert_eq!(resize(&flat, w, h).data, [10u8, 100, 250].repeat(w * h), "{w}x{h}");
        }
        // black/white columns shrunk 8 times: every pixel is mid grey, not one of the two
        let stripes = Rgb { w: 64, h: 1, data: (0..64).flat_map(|x| [if x % 2 == 0 { 0 } else { 255 }; 3]).collect() };
        assert!(resize(&stripes, 8, 1).data[3..21].iter().all(|&v| (118..=138).contains(&v)));
    }

    #[test]
    fn tiles_follow_the_page() {
        // 12x5 with tiles of 4: grid min(3, ceil(12/4)) x min(3, ceil(5/4)) = 3 x 2; each column of tiles its own color
        let img = Rgb { w: 12, h: 5, data: (0..5).flat_map(|_| (0..12).flat_map(|x| [(x / 4 * 100) as u8; 3])).collect() };
        let (grid, t) = make_tiles(&img, 4, 3, false);
        assert_eq!((grid, t.len()), ((3, 2), 7));
        assert!(t.iter().all(|t| t.len() == 4 * 4 * 3));
        // slices row by row: columns 0, 1, 2 of the first row have different colors, and the second row repeats them
        assert!(t[0][0] < t[1][3 * 1] && t[1][3 * 1] < t[2][3 * 3]);
        assert_eq!(t[0], t[3]);
        assert_eq!(make_tiles(&img, 4, 3, true).0, (0, 0));
        assert_eq!(make_tiles(&img, 4, 3, true).1.len(), 1);
        assert_eq!(make_tiles(&img, 16, 3, false).0, (0, 0), "an image that fits in one tile has no slices");
        // the same through the child's byte protocol and the engine contract
        let png = png_bytes(12, 5, png::ColorType::Rgb, png::BitDepth::Eight, &img.data);
        let rule = FitRule { factor: 4, min_pixels: 16, max_pixels: 64 };
        let fit = to_chat_image(&RawImage { msg: 1, data: png.clone(), overview_only: false }, VisionCaps { tile: 4, per_tile: 1, max_grid: 0, longest_edge: 0, fit: Some(rule) }).unwrap();
        let (w, h) = fit.size.unwrap();
        assert!(rule.accepts(w, h), "{w}x{h}");
        assert_eq!((fit.msg, fit.grid, fit.tiles.len(), fit.tiles[0].len()), (1, (0, 0), 1, w * h * 3));
        let c = to_chat_image(&RawImage { msg: 2, data: png, overview_only: false }, VisionCaps { tile: 4, per_tile: 1, max_grid: 3, longest_edge: 0, fit: None }).unwrap();
        assert_eq!((c.msg, c.grid, c.tiles), (2, (3, 2), t));
        assert!(to_chat_image(&RawImage { msg: 0, data: b"junk".to_vec(), overview_only: false }, VisionCaps { tile: 4, per_tile: 1, max_grid: 3, longest_edge: 0, fit: None }).unwrap_err().contains("Cannot read"));
    }
}
