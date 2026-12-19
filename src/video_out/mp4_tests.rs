//! Tests of the MP4 muxer: an independent box parser walks the output; sizes and offsets are compared with hand-computed numbers.
//! Planted defects (`BURITI_PLANT_A23_VIDEOOUT`): 4 `stco` off by the mdat header, 5 no `stss`, 10 temporal delimiter kept in the samples.

use super::mp4::*;
use super::*;

/// A parsed box: type, payload range (absolute offsets in the file).
#[derive(Clone, Debug)]
struct B {
    kind: String,
    start: usize,
    payload: usize,
    end: usize,
}

fn u32at(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

/// Boxes between `from` and `to`; every size must be at least 8 and stay inside the range, and the boxes must tile it exactly.
fn boxes(d: &[u8], from: usize, to: usize) -> Result<Vec<B>, String> {
    let mut v = Vec::new();
    let mut p = from;
    while p < to {
        if p + 8 > to {
            return Err("truncated box header".into());
        }
        let size = u32at(d, p) as usize;
        if size < 8 || p + size > to {
            return Err(format!("bad box size {size} at {p}"));
        }
        v.push(B { kind: String::from_utf8_lossy(&d[p + 4..p + 8]).to_string(), start: p, payload: p + 8, end: p + size });
        p += size;
    }
    Ok(v)
}

fn child(d: &[u8], parent: &B, kind: &str) -> Option<B> {
    boxes(d, parent.payload, parent.end).ok()?.into_iter().find(|b| b.kind == kind)
}

fn top(d: &[u8]) -> Vec<B> {
    boxes(d, 0, d.len()).unwrap()
}

/// A valid sequence header OBU of 12 bytes: header 0x0A (type 1, has size), size 10, ten payload bytes.
fn seq12() -> Vec<u8> {
    let mut v = vec![0x0A, 10];
    v.extend_from_slice(&[0x00, 0x00, 0x00, 0x0C, 0x04, 0x00, 0x01, 0x02, 0x03, 0x04]);
    v
}

/// The three units of the hand computed case: (TD + frame of 3 bytes), (frame of 2 bytes), (TD + frame of 1 byte).
fn three_units() -> Vec<Av1Unit> {
    vec![
        Av1Unit { data: vec![0x12, 0x00, 0x32, 0x03, 0xA1, 0xA2, 0xA3], keyframe: true },
        Av1Unit { data: vec![0x32, 0x02, 0xB1, 0xB2], keyframe: false },
        Av1Unit { data: vec![0x12, 0x00, 0x32, 0x01, 0xC1], keyframe: true },
    ]
}

#[test]
fn hand_computed_layout_of_a_three_sample_file() {
    let out = mux_av1(&three_units(), 480, 256, 24, &seq12()).unwrap();
    // sizes: ftyp 32, moov 595 + S(12) + 4*keyframes(2) + 4*samples(3) = 627, mdat 8 + 5 + 4 + 3 = 20
    assert_eq!(out.len(), 32 + 627 + 20);
    let t = top(&out);
    assert_eq!(t.iter().map(|b| b.kind.as_str()).collect::<Vec<_>>(), vec!["ftyp", "moov", "mdat"]);
    assert_eq!((t[0].end - t[0].start, t[1].end - t[1].start, t[2].end - t[2].start), (32, 627, 20));
    // ftyp: major isom, minor 0x200, compatible isom iso2 av01 mp41
    assert_eq!(&out[8..32], b"isom\0\0\x02\0isomiso2av01mp41");
    // moov before mdat = faststart; the children and their hand computed sizes
    let moov = &t[1];
    let kids: Vec<(String, usize)> = boxes(&out, moov.payload, moov.end).unwrap().iter().map(|b| (b.kind.clone(), b.end - b.start)).collect();
    assert_eq!(kids, vec![("mvhd".to_string(), 108), ("trak".to_string(), 511)]);
    let trak = child(&out, moov, "trak").unwrap();
    let tk: Vec<(String, usize)> = boxes(&out, trak.payload, trak.end).unwrap().iter().map(|b| (b.kind.clone(), b.end - b.start)).collect();
    assert_eq!(tk, vec![("tkhd".to_string(), 92), ("mdia".to_string(), 411)]);
    let mdia = child(&out, &trak, "mdia").unwrap();
    let md: Vec<(String, usize)> = boxes(&out, mdia.payload, mdia.end).unwrap().iter().map(|b| (b.kind.clone(), b.end - b.start)).collect();
    assert_eq!(md, vec![("mdhd".to_string(), 32), ("hdlr".to_string(), 45), ("minf".to_string(), 326)]);
    let minf = child(&out, &mdia, "minf").unwrap();
    let mf: Vec<(String, usize)> = boxes(&out, minf.payload, minf.end).unwrap().iter().map(|b| (b.kind.clone(), b.end - b.start)).collect();
    assert_eq!(mf, vec![("vmhd".to_string(), 20), ("dinf".to_string(), 36), ("stbl".to_string(), 262)]);
    let stbl = child(&out, &minf, "stbl").unwrap();
    let sb: Vec<(String, usize)> = boxes(&out, stbl.payload, stbl.end).unwrap().iter().map(|b| (b.kind.clone(), b.end - b.start)).collect();
    assert_eq!(
        sb,
        vec![("stsd".to_string(), 126), ("stts".to_string(), 24), ("stss".to_string(), 24), ("stsc".to_string(), 28), ("stsz".to_string(), 32), ("stco".to_string(), 20)]
    );
}

#[test]
fn tables_and_offsets_match_the_samples() {
    let out = mux_av1(&three_units(), 480, 256, 24, &seq12()).unwrap();
    let t = top(&out);
    let moov = &t[1];
    let trak = child(&out, moov, "trak").unwrap();
    let mdia = child(&out, &trak, "mdia").unwrap();
    let stbl = child(&out, &child(&out, &mdia, "minf").unwrap(), "stbl").unwrap();
    // mvhd: timescale 1000, duration 3 frames at 24 fps = 125 ms
    let mvhd = child(&out, moov, "mvhd").unwrap();
    assert_eq!(u32at(&out, mvhd.payload + 12), 1000);
    assert_eq!(u32at(&out, mvhd.payload + 16), 125);
    // tkhd: duration 125, width and height as 16.16 fixed point
    let tkhd = child(&out, &trak, "tkhd").unwrap();
    assert_eq!(u32at(&out, tkhd.payload), 3);
    assert_eq!(u32at(&out, tkhd.payload + 20), 125);
    assert_eq!(u32at(&out, tkhd.end - 8), 480 << 16);
    assert_eq!(u32at(&out, tkhd.end - 4), 256 << 16);
    // mdhd: media timescale = fps, duration = 3 ticks
    let mdhd = child(&out, &mdia, "mdhd").unwrap();
    assert_eq!(u32at(&out, mdhd.payload + 12), 24);
    assert_eq!(u32at(&out, mdhd.payload + 16), 3);
    // stts: one entry, 3 samples of 1 tick
    let stts = child(&out, &stbl, "stts").unwrap();
    assert_eq!([u32at(&out, stts.payload + 4), u32at(&out, stts.payload + 8), u32at(&out, stts.payload + 12)], [1, 3, 1]);
    // stss: samples 1 and 3 (1-based)
    let stss = child(&out, &stbl, "stss").expect("stss missing");
    assert_eq!([u32at(&out, stss.payload + 4), u32at(&out, stss.payload + 8), u32at(&out, stss.payload + 12)], [2, 1, 3]);
    // stsc: first chunk 1, 3 samples per chunk, description 1
    let stsc = child(&out, &stbl, "stsc").unwrap();
    assert_eq!([u32at(&out, stsc.payload + 4), u32at(&out, stsc.payload + 8), u32at(&out, stsc.payload + 12), u32at(&out, stsc.payload + 16)], [1, 1, 3, 1]);
    // stsz: variable sizes without the temporal delimiters: 5, 4, 3
    let stsz = child(&out, &stbl, "stsz").unwrap();
    assert_eq!([u32at(&out, stsz.payload + 4), u32at(&out, stsz.payload + 8), u32at(&out, stsz.payload + 12), u32at(&out, stsz.payload + 16), u32at(&out, stsz.payload + 20)], [0, 3, 5, 4, 3]);
    // stco: one chunk at ftyp 32 + moov 627 + mdat header 8 = 667, and that is where the samples are
    let stco = child(&out, &stbl, "stco").unwrap();
    assert_eq!(u32at(&out, stco.payload + 4), 1);
    assert_eq!(u32at(&out, stco.payload + 8), 667);
    assert_eq!(&out[667..679], &[0x32, 0x03, 0xA1, 0xA2, 0xA3, 0x32, 0x02, 0xB1, 0xB2, 0x32, 0x01, 0xC1]);
    assert_eq!(t[2].payload, 667);
}

#[test]
fn sample_entry_and_av1c_carry_the_size_and_the_sequence_header() {
    let out = mux_av1(&three_units(), 480, 256, 24, &seq12()).unwrap();
    let t = top(&out);
    let trak = child(&out, &t[1], "trak").unwrap();
    let mdia = child(&out, &trak, "mdia").unwrap();
    let stbl = child(&out, &child(&out, &mdia, "minf").unwrap(), "stbl").unwrap();
    let stsd = child(&out, &stbl, "stsd").unwrap();
    assert_eq!(u32at(&out, stsd.payload + 4), 1);
    let e = boxes(&out, stsd.payload + 8, stsd.end).unwrap();
    assert_eq!(e.len(), 1);
    assert_eq!(e[0].kind, "av01");
    assert_eq!(e[0].end - e[0].start, 8 + 78 + 24);
    let p = e[0].payload;
    assert_eq!(&out[p..p + 6], &[0; 6]);
    assert_eq!(&out[p + 6..p + 8], &[0, 1]); // data reference index
    assert_eq!(&out[p + 24..p + 28], &[0x01, 0xE0, 0x01, 0x00]); // 480 x 256
    assert_eq!(&out[p + 28..p + 36], &[0, 0x48, 0, 0, 0, 0x48, 0, 0]); // 72 dpi
    assert_eq!(&out[p + 40..p + 42], &[0, 1]); // frame count
    assert_eq!(&out[p + 74..p + 78], &[0, 24, 0xFF, 0xFF]); // depth, pre-defined -1
    let c = boxes(&out, p + 78, e[0].end).unwrap();
    assert_eq!(c[0].kind, "av1C");
    assert_eq!(c[0].end - c[0].start, 24);
    // marker+version, profile 0 + level 8, 4:2:0, no delay; then the sequence header OBU as given
    assert_eq!(&out[c[0].payload..c[0].payload + 4], &[0x81, 0x08, 0x0C, 0x00]);
    assert_eq!(&out[c[0].payload + 4..c[0].end], &seq12()[..]);
}

#[test]
fn key_frames_list_and_a_long_clip() {
    // 81 samples, key frames at 1, 41 and 81; each frame OBU carries its index so the byte positions can be checked
    let units: Vec<Av1Unit> = (0..81u32)
        .map(|i| Av1Unit { data: vec![0x32, 0x02, i as u8, 0x55], keyframe: i % 40 == 0 })
        .collect();
    let out = mux_av1(&units, 832, 480, 16, &seq12()).unwrap();
    let t = top(&out);
    // moov = 595 + 12 + 4*3 + 4*81
    assert_eq!(t[1].end - t[1].start, 595 + 12 + 12 + 324);
    let trak = child(&out, &t[1], "trak").unwrap();
    let mdia = child(&out, &trak, "mdia").unwrap();
    let stbl = child(&out, &child(&out, &mdia, "minf").unwrap(), "stbl").unwrap();
    let stss = child(&out, &stbl, "stss").unwrap();
    assert_eq!([u32at(&out, stss.payload + 4), u32at(&out, stss.payload + 8), u32at(&out, stss.payload + 12), u32at(&out, stss.payload + 16)], [3, 1, 41, 81]);
    let stsz = child(&out, &stbl, "stsz").unwrap();
    assert_eq!(u32at(&out, stsz.payload + 8), 81);
    // walk the samples through stco and stsz: sample k starts at offset + 4k and holds index k
    let off = u32at(&out, child(&out, &stbl, "stco").unwrap().payload + 8) as usize;
    assert_eq!(off, t[2].payload);
    for k in 0..81usize {
        assert_eq!(u32at(&out, stsz.payload + 12 + 4 * k), 4);
        assert_eq!(&out[off + 4 * k..off + 4 * k + 4], &[0x32, 0x02, k as u8, 0x55]);
    }
    assert_eq!(off + 81 * 4, out.len());
    // media duration: 81 ticks at 16 per second; movie duration (81 * 1000 + 8) / 16 = 5063 ms
    let mdhd = child(&out, &mdia, "mdhd").unwrap();
    assert_eq!(u32at(&out, mdhd.payload + 16), 81);
    assert_eq!(u32at(&out, child(&out, &t[1], "mvhd").unwrap().payload + 16), 5063);
}

#[test]
fn malformed_input_is_refused() {
    let ok = three_units();
    let sh = seq12();
    fn m(u: &[Av1Unit], w: u32, h: u32, fps: u32, s: &[u8]) -> Result<Vec<u8>, String> {
        mux_av1(u, w, h, fps, s)
    }
    assert!(m(&[], 480, 256, 24, &sh).unwrap_err().contains("no frames"));
    assert!(m(&ok, 480, 256, 0, &sh).is_err());
    assert!(m(&ok, 480, 256, 241, &sh).is_err());
    assert!(m(&ok, 0, 256, 24, &sh).is_err());
    assert!(m(&ok, 480, 65536, 24, &sh).is_err());
    // sequence header: empty, not a sequence header OBU (type 6), two OBUs, size field missing, truncated
    assert!(m(&ok, 480, 256, 24, &[]).is_err());
    assert!(m(&ok, 480, 256, 24, &[0x32, 0x01, 0x00]).is_err());
    let mut two = sh.clone();
    two.extend_from_slice(&sh);
    assert!(m(&ok, 480, 256, 24, &two).is_err());
    assert!(m(&ok, 480, 256, 24, &[0x08, 0x00]).is_err());
    assert!(m(&ok, 480, 256, 24, &sh[..8]).is_err());
    // the first sample must be a key frame
    let mut nokey = ok.clone();
    nokey[0].keyframe = false;
    assert!(m(&nokey, 480, 256, 24, &sh).unwrap_err().contains("key frame"));
    // unit defects: empty, only a temporal delimiter, forbidden bit, no size field, size past the end, trailing byte, delimiter in the middle,
    // delimiter with a payload
    let bad: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x12, 0x00],
        vec![0xB2, 0x00],
        vec![0x30, 0x01, 0x00],
        vec![0x32, 0x05, 0x00],
        vec![0x32, 0x01, 0x00, 0x77],
        vec![0x32, 0x01, 0x00, 0x12, 0x00],
        vec![0x12, 0x01, 0x00, 0x32, 0x01, 0x00],
        vec![0x32, 0x80],
    ];
    for (i, d) in bad.into_iter().enumerate() {
        let mut u = ok.clone();
        u[1] = Av1Unit { data: d, keyframe: false };
        assert!(m(&u, 480, 256, 24, &sh).is_err(), "bad unit {i}");
    }
    // a bad av1C description
    let cfg = Av1Config { profile: 8, ..Av1Config::default() };
    assert!(mux_av1_cfg(&ok, 480, 256, 24, &sh, &cfg).is_err());
}

#[test]
fn the_parser_itself_refuses_a_corrupted_box_size() {
    let out = mux_av1(&three_units(), 480, 256, 24, &seq12()).unwrap();
    let mut bad = out.clone();
    bad[32 + 3] = bad[32 + 3].wrapping_add(1); // moov size 627 -> 628
    assert!(boxes(&bad, 0, bad.len()).is_err());
    assert!(boxes(&out[..out.len() - 1], 0, out.len() - 1).is_err());
}

#[test]
fn an_extended_obu_header_and_a_two_byte_size_are_parsed() {
    // OBU with the extension byte (0x36 = type 6, extension flag, size flag) and a 130 byte payload (size 0x82 0x01)
    let mut d = vec![0x36, 0x00, 0x82, 0x01];
    d.extend(std::iter::repeat(0x7E).take(130));
    let u = vec![Av1Unit { data: d.clone(), keyframe: true }];
    let out = mux_av1(&u, 64, 64, 8, &seq12()).unwrap();
    assert_eq!(&out[out.len() - d.len()..], &d[..]);
}
