//! Tests of the scanned-PDF reader (D157). The PDFs are built here with `lopdf`; no third-party file is used.

use std::io::{Read, Write};

use lopdf::{dictionary, Dictionary, Document, Object, Stream};

use super::*;

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// An image XObject. `filter` = the /Filter name (or none); `content` is already in that filter's form.
fn image(w: i64, h: i64, cs: Object, bpc: i64, filter: Option<&str>, content: Vec<u8>) -> Stream {
    let mut d = dictionary! { "Type" => "XObject", "Subtype" => "Image", "Width" => w, "Height" => h, "ColorSpace" => cs, "BitsPerComponent" => bpc };
    if let Some(f) = filter {
        d.set("Filter", Object::Name(f.as_bytes().to_vec()));
    }
    Stream::new(d, content)
}

fn gray() -> Object {
    Object::Name(b"DeviceGray".to_vec())
}
fn rgb() -> Object {
    Object::Name(b"DeviceRGB".to_vec())
}

/// A PDF with one page per item; each page holds the given images. `rotate` is written on every page when set.
fn build(pages: Vec<Vec<Stream>>, rotate: Option<i64>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut kids: Vec<Object> = Vec::new();
    let n = pages.len();
    for imgs in pages {
        let mut xo = Dictionary::new();
        for (i, s) in imgs.into_iter().enumerate() {
            let id = doc.add_object(s);
            xo.set(format!("Im{i}"), id);
        }
        let mut page = dictionary! { "Type" => "Page", "Parent" => pages_id, "Resources" => dictionary! { "XObject" => xo }, "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()] };
        if let Some(r) = rotate {
            page.set("Rotate", r);
        }
        kids.push(doc.add_object(page).into());
    }
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => n as i64 }));
    let cat = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", cat);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

/// A tiny but structurally valid JPEG header: SOI, an APP0 segment, SOF0 and EOI (the reader checks only the header).
fn fake_jpeg(w: u16, h: u16, comps: u8, prec: u8) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00];
    let len = 8 + 3 * comps as u16;
    v.extend_from_slice(&[0xFF, 0xC0, (len >> 8) as u8, len as u8, prec, (h >> 8) as u8, h as u8, (w >> 8) as u8, w as u8, comps]);
    for c in 0..comps {
        v.extend_from_slice(&[c + 1, 0x11, 0]);
    }
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

/// Decodes a PNG written by `png_from_raw` back to (w, h, bit depth, colour type, rows without filter bytes).
fn read_png(p: &[u8]) -> (u32, u32, u8, u8, Vec<u8>) {
    assert_eq!(&p[..8], b"\x89PNG\r\n\x1a\n");
    let mut i = 8;
    let (mut w, mut h, mut bd, mut ct) = (0, 0, 0, 0);
    let mut idat = Vec::new();
    while i < p.len() {
        let len = u32::from_be_bytes(p[i..i + 4].try_into().unwrap()) as usize;
        let kind = &p[i + 4..i + 8];
        let body = &p[i + 8..i + 8 + len];
        let crc = u32::from_be_bytes(p[i + 8 + len..i + 12 + len].try_into().unwrap());
        assert_eq!(crc, crc32(&p[i + 4..i + 8 + len]), "crc of {:?}", String::from_utf8_lossy(kind));
        match kind {
            b"IHDR" => {
                w = u32::from_be_bytes(body[0..4].try_into().unwrap());
                h = u32::from_be_bytes(body[4..8].try_into().unwrap());
                bd = body[8];
                ct = body[9];
            }
            b"IDAT" => idat.extend_from_slice(body),
            _ => {}
        }
        i += 12 + len;
    }
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(&idat[..]).read_to_end(&mut raw).unwrap();
    let ncomp = if ct == 2 { 3 } else { 1 };
    let row = (w as usize * ncomp * bd as usize).div_ceil(8);
    let mut rows = Vec::new();
    for r in 0..h as usize {
        assert_eq!(raw[r * (row + 1)], 0, "filter byte");
        rows.extend_from_slice(&raw[r * (row + 1) + 1..(r + 1) * (row + 1)]);
    }
    (w, h, bd, ct, rows)
}

fn pixels(n: usize, seed: u8) -> Vec<u8> {
    (0..n).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect()
}

#[test]
fn crc32_known_value() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn jpeg_is_forwarded_byte_for_byte() {
    let j = fake_jpeg(64, 48, 3, 8);
    let pdf = build(vec![vec![image(64, 48, rgb(), 8, Some("DCTDecode"), j.clone())]], None);
    let p = page_image(&pdf, 1).unwrap();
    assert_eq!((p.mime, p.width, p.height, p.page, p.pages, p.images, p.rotate), ("image/jpeg", 64, 48, 1, 1, 1, 0));
    assert_eq!(p.data, j);
}

#[test]
fn flate_gray_8_bits_becomes_a_png_with_the_same_pixels() {
    let px = pixels(37 * 23, 3);
    let pdf = build(vec![vec![image(37, 23, gray(), 8, Some("FlateDecode"), zlib(&px))]], None);
    let p = page_image(&pdf, 1).unwrap();
    assert_eq!(p.mime, "image/png");
    let (w, h, bd, ct, rows) = read_png(&p.data);
    assert_eq!((w, h, bd, ct), (37, 23, 8, 0));
    assert_eq!(rows, px);
}

#[test]
fn flate_rgb_and_unfiltered_images() {
    let px = pixels(10 * 9 * 3, 9);
    let pdf = build(vec![vec![image(10, 9, rgb(), 8, Some("FlateDecode"), zlib(&px))], vec![image(10, 9, rgb(), 8, None, px.clone())]], None);
    for page in 1..=2 {
        let p = page_image(&pdf, page).unwrap();
        let (w, h, bd, ct, rows) = read_png(&p.data);
        assert_eq!((w, h, bd, ct), (10, 9, 8, 2), "page {page}");
        assert_eq!(rows, px, "page {page}");
    }
}

#[test]
fn one_bit_gray_keeps_its_packed_rows_and_decode_inverts() {
    // 10 pixels wide = 2 bytes per row (6 padding bits), 5 rows
    let rows: Vec<u8> = (0..10).map(|i| (i * 37) as u8).collect();
    let pdf = build(vec![vec![image(10, 5, gray(), 1, Some("FlateDecode"), zlib(&rows))]], None);
    let (w, h, bd, ct, got) = read_png(&page_image(&pdf, 1).unwrap().data);
    assert_eq!((w, h, bd, ct), (10, 5, 1, 0));
    assert_eq!(got, rows);
    let mut inv = image(10, 5, gray(), 1, Some("FlateDecode"), zlib(&rows));
    inv.dict.set("Decode", vec![Object::Integer(1), Object::Integer(0)]);
    let (_, _, _, _, got) = read_png(&page_image(&build(vec![vec![inv]], None), 1).unwrap().data);
    assert_eq!(got, rows.iter().map(|b| !b).collect::<Vec<u8>>());
}

#[test]
fn pages_come_back_in_document_order() {
    let pages: Vec<Vec<Stream>> = [10u8, 20, 30].iter().map(|&v| vec![image(4, 4, gray(), 8, Some("FlateDecode"), zlib(&[v; 16]))]).collect();
    let pdf = build(pages, None);
    for (n, v) in [(1usize, 10u8), (2, 20), (3, 30)] {
        let p = page_image(&pdf, n).unwrap();
        assert_eq!((p.page, p.pages), (n, 3));
        assert_eq!(read_png(&p.data).4, vec![v; 16], "page {n}");
    }
}

#[test]
fn the_largest_image_wins_and_the_page_is_flagged_as_mixed() {
    let small = image(4, 4, gray(), 8, Some("FlateDecode"), zlib(&[1; 16]));
    let big = image(8, 8, gray(), 8, Some("FlateDecode"), zlib(&[2; 64]));
    let p = page_image(&build(vec![vec![small, big]], None), 1).unwrap();
    assert_eq!((p.width, p.images), (8, 2));
    assert_eq!(read_png(&p.data).4, vec![2; 64]);
}

#[test]
fn page_rotation_is_reported() {
    let one = || vec![vec![image(4, 4, gray(), 8, None, vec![0; 16])]];
    assert_eq!(page_image(&build(one(), Some(90)), 1).unwrap().rotate, 90);
    assert_eq!(page_image(&build(one(), Some(-90)), 1).unwrap().rotate, 270);
    assert_eq!(page_image(&build(one(), Some(45)), 1).unwrap().rotate, 0);
    assert_eq!(page_image(&build(one(), None), 1).unwrap().rotate, 0);
}

#[test]
fn errors_are_specific() {
    let pdf = build(vec![vec![], vec![image(4, 4, gray(), 8, Some("CCITTFaxDecode"), vec![0; 8])], vec![image(4, 4, gray(), 8, Some("JBIG2Decode"), vec![0; 8])]], None);
    assert_eq!(page_image(&pdf, 1), Err(ScanErr::NoImage));
    assert_eq!(page_image(&pdf, 2), Err(ScanErr::Unsupported("CCITTFaxDecode".into())));
    assert_eq!(page_image(&pdf, 3), Err(ScanErr::Unsupported("JBIG2Decode".into())));
    assert_eq!(page_image(&pdf, 0), Err(ScanErr::NoSuchPage { page: 0, pages: 3 }));
    assert_eq!(page_image(&pdf, 4), Err(ScanErr::NoSuchPage { page: 4, pages: 3 }));
    let cmyk = Object::Name(b"DeviceCMYK".to_vec());
    let r = page_image(&build(vec![vec![image(4, 4, cmyk, 8, None, vec![0; 64])]], None), 1);
    assert!(matches!(r, Err(ScanErr::Unsupported(ref m)) if m.contains("DeviceCMYK")), "{r:?}");
    let r = page_image(&build(vec![vec![image(4, 4, rgb(), 16, None, vec![0; 96])]], None), 1);
    assert!(matches!(r, Err(ScanErr::Unsupported(_))), "{r:?}");
    let mut mask = image(4, 4, gray(), 1, None, vec![0; 4]);
    mask.dict.set("ImageMask", true);
    assert!(matches!(page_image(&build(vec![vec![mask]], None), 1), Err(ScanErr::Unsupported(_))));
    let j4 = fake_jpeg(4, 4, 4, 8);
    assert!(matches!(page_image(&build(vec![vec![image(4, 4, rgb(), 8, Some("DCTDecode"), j4)]], None), 1), Err(ScanErr::Unsupported(_))));
    let j12 = fake_jpeg(4, 4, 3, 12);
    assert!(matches!(page_image(&build(vec![vec![image(4, 4, rgb(), 8, Some("DCTDecode"), j12)]], None), 1), Err(ScanErr::Unsupported(_))));
}

#[test]
fn a_page_without_images_in_a_text_pdf_is_no_image() {
    // the text PDF of crate::pdf's tests has no XObject at all
    let pdf = build(vec![vec![]], None);
    assert_eq!(page_image(&pdf, 1), Err(ScanErr::NoImage));
}

#[test]
fn sizes_the_file_claims_are_not_trusted() {
    // 1. a huge claim with tiny data: refused before anything is decoded (the claim would need 900 MB)
    let r = page_image(&build(vec![vec![image(30_000, 30_000, gray(), 8, Some("FlateDecode"), zlib(&[0; 16]))]], None), 1);
    assert_eq!(r, Err(ScanErr::TooBig));
    // 2. a side over the limit
    assert_eq!(page_image(&build(vec![vec![image(40_000, 2, gray(), 8, None, vec![0; 8])]], None), 1), Err(ScanErr::TooBig));
    // 3. under the pixel limit but the data is short: an error, not an allocation of the claimed size
    let r = page_image(&build(vec![vec![image(6000, 6000, gray(), 8, Some("FlateDecode"), zlib(&[0; 16]))]], None), 1);
    assert!(matches!(r, Err(ScanErr::Failed(_))), "{r:?}");
    // 4. a decompression bomb: the stream inflates to 100 MB but the declared size needs 100 bytes
    let bomb = zlib(&vec![0u8; 100 << 20]);
    let r = page_image(&build(vec![vec![image(10, 10, gray(), 8, Some("FlateDecode"), bomb)]], None), 1);
    assert!(matches!(r, Err(ScanErr::Failed(_))), "{r:?}");
    // 5. the JPEG says something else than the dictionary
    let r = page_image(&build(vec![vec![image(100, 100, rgb(), 8, Some("DCTDecode"), fake_jpeg(10, 10, 3, 8))]], None), 1);
    assert!(matches!(r, Err(ScanErr::Failed(_))), "{r:?}");
    // 6. negative and zero sizes
    assert_eq!(page_image(&build(vec![vec![image(-5, 10, gray(), 8, None, vec![0; 8])]], None), 1), Err(ScanErr::TooBig));
}

#[test]
fn a_png_that_does_not_fit_the_output_limit_is_too_big() {
    // incompressible noise, 8 MB of RGB (xorshift)
    let (w, h) = (1500usize, 1800usize);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let noise: Vec<u8> = (0..w * h * 3)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect();
    assert_eq!(png_from_raw(w as u32, h as u32, 3, 8, &noise, false), Err(ScanErr::TooBig));
}

#[test]
fn jpeg_header_parser_rejects_garbage() {
    assert!(jpeg_info(b"").is_err());
    assert!(jpeg_info(b"not a jpeg").is_err());
    assert!(jpeg_info(&[0xFF, 0xD8, 0xFF, 0xDA, 0, 2]).is_err()); // scan before any frame header
    assert!(jpeg_info(&[0xFF, 0xD8, 0xFF, 0xE0, 0, 1]).is_err()); // impossible length
    let mut cut = fake_jpeg(8, 8, 3, 8);
    cut.truncate(14);
    assert!(jpeg_info(&cut).is_err());
    assert_eq!(jpeg_info(&fake_jpeg(8, 9, 1, 8)).unwrap(), (8, 9, 1));
}

#[test]
fn child_output_round_trips_and_rejects_corruption() {
    let p = PageImage { mime: "image/png", width: 3, height: 2, rotate: 90, page: 2, pages: 5, images: 1, data: vec![1, 2, 3, 10, 0] };
    let enc = encode_ok(&p);
    assert_eq!(parse_child_output(&enc).unwrap(), p);
    let mut short = enc.clone();
    short.pop();
    assert!(parse_child_output(&short).is_err());
    assert!(parse_child_output(b"OK\timage/gif\t1\t1\t0\t1\t1\t1\t0\n").is_err());
    assert!(parse_child_output(b"garbage").is_err());
}

#[test]
fn errors_reach_the_screen_with_codes() {
    use crate::errcode::code_of;
    let ok = |s: String, c: &str| assert_eq!(code_of(&s).as_deref(), Some(c), "{s}");
    ok(msg_no_image(), "err_attach_scan_noimage");
    ok(msg_format("CCITTFaxDecode"), "err_attach_scan_format");
    ok(msg_big(), "err_attach_scan_big");
    ok(msg_page("4", "3"), "err_attach_scan_page");
    let e = outcome(pdf::ChildEnd::Exited { code: Some(EXIT_NO_PAGE), out: vec![], err: b"4/3".to_vec() }, Duration::from_secs(1)).unwrap_err();
    assert_eq!(crate::errcode::parse(&e).unwrap().1, vec!["4", "3"]);
    let e = outcome(pdf::ChildEnd::Exited { code: Some(EXIT_UNSUPPORTED), out: vec![], err: b"JBIG2Decode\n".to_vec() }, Duration::from_secs(1)).unwrap_err();
    assert_eq!(crate::errcode::parse(&e).unwrap().1, vec!["JBIG2Decode"]);
    assert_eq!(code_of(&outcome(pdf::ChildEnd::Exited { code: Some(134), out: vec![], err: vec![] }, Duration::from_secs(1)).unwrap_err()).as_deref(), Some("err_attach_crash"));
}

/// Real-model check, step 1 (ignored): puts raw RGB pixels (`BURITI_TEST_RGB`, `BURITI_TEST_W` x `BURITI_TEST_H`) in a
/// scanned PDF as a Flate image, reads the page back through `page_image`, checks the pixels survived byte for byte and
/// writes them to `BURITI_TEST_OUT_RGB`. Step 2 feeds that file to `dump_qwenvl_logits` (`BURITI_TEST_RGB`).
#[test]
#[ignore]
fn scan_pdf_round_trip_for_the_real_model() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let px = std::fs::read(var("BURITI_TEST_RGB")).unwrap();
    let (w, h): (i64, i64) = (var("BURITI_TEST_W").parse().unwrap(), var("BURITI_TEST_H").parse().unwrap());
    assert_eq!(px.len() as i64, w * h * 3);
    let pdf = build(vec![vec![image(w, h, rgb(), 8, Some("FlateDecode"), zlib(&px))]], None);
    let p = page_image(&pdf, 1).unwrap();
    let (pw, ph, bd, ct, rows) = read_png(&p.data);
    assert_eq!((pw as i64, ph as i64, bd, ct), (w, h, 8, 2));
    assert_eq!(rows, px);
    std::fs::write(var("BURITI_TEST_OUT_RGB"), &rows).unwrap();
    std::fs::write(var("BURITI_TEST_OUT_PDF"), &pdf).unwrap();
    println!("PDF {} bytes, PNG {} bytes", pdf.len(), p.data.len());
}
