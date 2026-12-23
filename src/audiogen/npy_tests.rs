//! Tests of the `.npy` / `.npz` reader and of the voices (names start with `a40_tts_`: the filter of the plants family).
//! The files are built by the tests; the real voice packs are only read by the `#[ignore]` test at the end.

use super::npy::{parse_npy_f32, read_npz, NpyArray, MAX_NPZ_ENTRIES};
use super::voices::{Voice, VoiceSet, STYLE_DIM};

/// A `.npy` file of format 1.0, header padded to a multiple of 64 bytes as NumPy does.
pub(super) fn npy_bytes(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let shape_txt = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_txt}, }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A `.npy` file with an arbitrary header text and a format version (2 and 3 have a 4-byte header length).
fn npy_with_header(version: u8, header: &str, data: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x93NUMPY");
    out.push(version);
    out.push(0);
    if version == 1 {
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    } else {
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(header.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// A stored (uncompressed) zip of `.npy` entries, like `numpy.savez`.
pub(super) fn npz_bytes(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    use std::io::Write;
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (n, d) in entries {
        z.start_file(*n, opt).unwrap();
        z.write_all(d).unwrap();
    }
    z.finish().unwrap().into_inner()
}

/// A voice of `rows` rows where every value of row `r` is `base + r`.
pub(super) fn voice_with_rows(key: &str, rows: usize, base: f32) -> Voice {
    let mut data = Vec::with_capacity(rows * STYLE_DIM);
    for r in 0..rows {
        data.extend(std::iter::repeat(base + r as f32).take(STYLE_DIM));
    }
    Voice::from_array(key, NpyArray { shape: vec![rows, STYLE_DIM], data }).unwrap()
}

/// A folder for a test, empty, removed and made again.
pub(super) fn tmp_dir(name: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-a40-tts-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn a40_tts_npy_round_trip_and_the_three_format_versions() {
    let a = npy_bytes(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);
    let r = parse_npy_f32(&a).unwrap();
    assert_eq!(r.shape, vec![2, 3]);
    assert_eq!(r.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);
    // a 1-D tuple with its trailing comma, and a scalar with the empty tuple
    assert_eq!(parse_npy_f32(&npy_bytes(&[3], &[7.0, 8.0, 9.0])).unwrap().shape, vec![3]);
    let s = parse_npy_f32(&npy_bytes(&[], &[0.25])).unwrap();
    assert_eq!(s.shape, Vec::<usize>::new());
    assert_eq!(s.data, vec![0.25f32]);
    // versions 2 and 3 carry a 4-byte header length
    let h = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
    for v in [2u8, 3u8] {
        let r = parse_npy_f32(&npy_with_header(v, h, &[1.5, -2.5])).unwrap();
        assert_eq!((r.shape, r.data), (vec![2], vec![1.5, -2.5]), "version {v}");
    }
    // double quotes around the descr are accepted too (some writers use them)
    let h2 = "{\"descr\": \"<f4\", 'fortran_order': False, 'shape': (1,), }\n";
    assert_eq!(parse_npy_f32(&npy_with_header(1, h2, &[3.0])).unwrap().data, vec![3.0]);
}

#[test]
fn a40_tts_npy_refuses_what_it_does_not_read() {
    let ok_header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }\n";
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("big-endian float32", npy_with_header(1, "{'descr': '>f4', 'fortran_order': False, 'shape': (1,), }\n", &[1.0])),
        ("float64", npy_with_header(1, "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }\n", &[1.0])),
        ("fortran order", npy_with_header(1, "{'descr': '<f4', 'fortran_order': True, 'shape': (1,), }\n", &[1.0])),
        ("five dimensions", npy_with_header(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 1, 1, 1), }\n", &[1.0])),
        ("a shape that overflows", npy_with_header(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (4294967296, 4294967296), }\n", &[])),
        ("a shape over the size limit", npy_with_header(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (100000000,), }\n", &[])),
        ("no descr", npy_with_header(1, "{'fortran_order': False, 'shape': (1,), }\n", &[1.0])),
        ("no shape", npy_with_header(1, "{'descr': '<f4', 'fortran_order': False, }\n", &[1.0])),
        ("a shape that is not numbers", npy_with_header(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (a, b), }\n", &[1.0])),
        ("too little data", npy_with_header(1, ok_header, &[1.0])),
        ("unknown version", npy_with_header(9, ok_header, &[1.0, 2.0])),
        ("no magic", b"NUMPY\x01\x00\x10\x00{'descr'".to_vec()),
        ("empty", Vec::new()),
        ("header longer than the file", {
            let mut v = npy_with_header(1, ok_header, &[1.0, 2.0]);
            v[8] = 0xFF;
            v[9] = 0xFF;
            v
        }),
    ];
    for (what, bytes) in cases {
        assert!(parse_npy_f32(&bytes).is_err(), "{what} must be refused");
    }
}

/// A longer data block than the shape says is a damaged file (plant 17: the check is `>=`).
pub(super) fn check_npy_length_checked() {
    let mut v = npy_bytes(&[2], &[1.0, 2.0]);
    v.extend_from_slice(&[0, 0, 0, 0]);
    assert!(parse_npy_f32(&v).is_err(), "four extra bytes after the data must be refused");
    let mut ok = npy_bytes(&[2], &[1.0, 2.0]);
    assert!(parse_npy_f32(&ok).is_ok());
    ok.pop();
    assert!(parse_npy_f32(&ok).is_err(), "a cut data block must be refused");
}

#[test]
fn a40_tts_npy_data_must_be_as_long_as_the_shape() {
    check_npy_length_checked();
}

#[test]
fn a40_tts_npy_never_panics_on_a_cut_or_flipped_file() {
    let good = npy_bytes(&[2, 4], &[0.5; 8]);
    for n in 0..good.len() {
        let _ = parse_npy_f32(&good[..n]); // Err or Ok, never a panic
    }
    for i in 0..good.len() {
        let mut b = good.clone();
        b[i] ^= 0xFF;
        let _ = parse_npy_f32(&b);
        b[i] = 0;
        let _ = parse_npy_f32(&b);
    }
    // the whole file is fine
    assert!(parse_npy_f32(&good).is_ok());
}

#[test]
fn a40_tts_npz_reads_the_entries_by_name() {
    let z = npz_bytes(&[("ana.npy", npy_bytes(&[1, 2], &[1.0, 2.0])), ("bia.npy", npy_bytes(&[2], &[3.0, 4.0]))]);
    let r = read_npz(&z).unwrap();
    assert_eq!(r.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), vec!["ana", "bia"]);
    assert_eq!(r[0].1.data, vec![1.0, 2.0]);
    assert_eq!(r[1].1.shape, vec![2]);
}

#[test]
fn a40_tts_npz_refuses_bad_packs_without_a_panic() {
    assert!(read_npz(b"not a zip at all").is_err());
    assert!(read_npz(&[]).is_err());
    // an entry that is not an .npy, an unsafe name, a broken array
    assert!(read_npz(&npz_bytes(&[("readme.txt", b"hi".to_vec())])).is_err());
    assert!(read_npz(&npz_bytes(&[("../evil.npy", npy_bytes(&[1], &[1.0]))])).is_err());
    assert!(read_npz(&npz_bytes(&[("sub/x.npy", npy_bytes(&[1], &[1.0]))])).is_err());
    assert!(read_npz(&npz_bytes(&[("bad.npy", b"junk".to_vec())])).is_err());
    // too many entries
    let many: Vec<(String, Vec<u8>)> = (0..MAX_NPZ_ENTRIES + 1).map(|i| (format!("v{i}.npy"), npy_bytes(&[1], &[1.0]))).collect();
    let refs: Vec<(&str, Vec<u8>)> = many.iter().map(|(n, d)| (n.as_str(), d.clone())).collect();
    assert!(read_npz(&npz_bytes(&refs)).is_err());
    // every cut of a good pack is an error or a pack, never a panic
    let good = npz_bytes(&[("a.npy", npy_bytes(&[2], &[1.0, 2.0]))]);
    for n in 0..good.len() {
        let _ = read_npz(&good[..n]);
    }
}

#[test]
fn a40_tts_a_voice_must_have_the_shape_rows_by_256_and_finite_values() {
    let ok = NpyArray { shape: vec![3, STYLE_DIM], data: vec![0.5; 3 * STYLE_DIM] };
    assert_eq!(Voice::from_array("x", ok.clone()).unwrap().rows(), 3);
    assert!(Voice::from_array("x", NpyArray { shape: vec![3, 128], data: vec![0.0; 3 * 128] }).is_err());
    assert!(Voice::from_array("x", NpyArray { shape: vec![STYLE_DIM], data: vec![0.0; STYLE_DIM] }).is_err());
    assert!(Voice::from_array("x", NpyArray { shape: vec![0, STYLE_DIM], data: vec![] }).is_err());
    let mut nan = ok.clone();
    nan.data[5] = f32::NAN;
    assert!(Voice::from_array("x", nan).is_err());
    let mut inf = ok;
    inf.data[0] = f32::INFINITY;
    assert!(Voice::from_array("x", inf).is_err());
    // raw float32 files (Kokoro and Canora): 510 x 256 x 4 = 522,240 bytes
    let raw = vec![0u8; 510 * STYLE_DIM * 4];
    assert_eq!(Voice::from_raw_f32_le("pf", &raw).unwrap().rows(), 510);
    assert!(Voice::from_raw_f32_le("pf", &raw[..100]).is_err());
    assert!(Voice::from_raw_f32_le("pf", &[]).is_err());
}

/// The row is `token_count - 1`, at most the last one (plant 1: `token_count`).
pub(super) fn check_row_index() {
    let v = voice_with_rows("x", 510, 0.0);
    assert_eq!(v.style_row(1)[0], 0.0, "one token is row 0");
    assert_eq!(v.style_row(7)[0], 6.0);
    assert_eq!(v.style_row(510)[0], 509.0, "510 tokens are the last row");
    assert_eq!(v.style_row(511)[0], 509.0, "more tokens than rows use the last row");
    assert_eq!(v.style_row(700)[0], 509.0);
    assert_eq!(v.style_row(0)[0], 0.0, "no tokens (impossible, but no panic) are row 0");
    assert_eq!(v.style_row(7).len(), STYLE_DIM);
    let short = voice_with_rows("y", 6, 100.0);
    assert_eq!(short.style_row(3)[0], 102.0);
    assert_eq!(short.style_row(50)[0], 105.0, "a pack with 6 rows is clamped at 6");
}

#[test]
fn a40_tts_the_style_row_follows_the_token_count_and_stops_at_the_last_row() {
    check_row_index();
}

#[test]
fn a40_tts_a_voice_pack_is_read_from_npz_bytes_and_looked_up_in_any_case() {
    let rows = 4usize;
    let data: Vec<f32> = (0..rows * STYLE_DIM).map(|i| i as f32).collect();
    let z = npz_bytes(&[("Ana.npy", npy_bytes(&[rows, STYLE_DIM], &data)), ("bia.npy", npy_bytes(&[rows, STYLE_DIM], &data))]);
    let set = VoiceSet::from_npz_bytes(&z).unwrap();
    assert_eq!(set.len(), 2);
    assert_eq!(set.keys(), vec!["Ana", "bia"]);
    assert_eq!(set.get("ANA").unwrap().key(), "Ana");
    assert_eq!(set.get("bia").unwrap().rows(), rows);
    assert!(set.get("nobody").is_none());
    assert_eq!(set.other_than("ana").unwrap().key(), "bia");
    // a pack with a bad voice is refused as a whole; an empty pack too
    let bad = npz_bytes(&[("ana.npy", npy_bytes(&[2, 3], &[0.0; 6]))]);
    assert!(VoiceSet::from_npz_bytes(&bad).is_err());
    assert!(VoiceSet::from_npz_bytes(&npz_bytes(&[])).is_err());
}

#[test]
fn a40_tts_a_voice_file_is_read_from_disk() {
    let dir = tmp_dir("voices");
    let data = vec![0.25f32; STYLE_DIM];
    std::fs::write(dir.join("voices_pt.npz"), npz_bytes(&[("ana.npy", npy_bytes(&[1, STYLE_DIM], &data))])).unwrap();
    let set = VoiceSet::load(&dir.join("voices_pt.npz")).unwrap();
    assert_eq!(set.first().unwrap().style_row(1)[0], 0.25);
    assert!(VoiceSet::load(&dir.join("missing.npz")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Real voice packs (the downloaded Kitten files): `BURITI_TEST_TTS_DIR=<folder holding kitten2nano/voices_pt.npz>`.
#[test]
#[ignore = "needs the real Kitten voices file: set BURITI_TEST_TTS_DIR to the folder that holds kitten2nano/voices_pt.npz"]
fn a40_tts_real_voices_file_reads_and_has_the_documented_shape() {
    let Ok(dir) = std::env::var("BURITI_TEST_TTS_DIR") else {
        return;
    };
    let set = VoiceSet::load(&std::path::Path::new(&dir).join("kitten2nano").join("voices_pt.npz")).unwrap();
    assert_eq!(set.len(), 4, "the Nano Portuguese pack has four voices");
    for k in set.keys() {
        assert_eq!(set.get(k).unwrap().rows(), 510, "{k}");
    }
}
