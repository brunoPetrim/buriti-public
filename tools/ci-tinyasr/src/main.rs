//! Asks the TinyASR library for what Buriti's own engine is compared with (.github/workflows/compare-tinyasr.yml):
//!   buriti-ci-tinyasr <model.tzf> <clip.wav> <language> <beam> [file for the encoder output]
//! It prints one line `TINYASR-UPSTREAM {json}`. The encoder output is written as `TASRENC1`, u32 frames, u32 width, f32
//! little endian, the same layout as the test `a74_tasr_real_file` of Buriti writes.
//! The kernels of the library are chosen by its own variables (TINYASR_KERNEL, TINYASR_INT8), set by tools/ci-tinyasr.js.

use std::{env, fs, process::exit};

/// The samples of a 16 kHz mono 16-bit PCM file, each divided by 32768 (what Buriti's own reader gives).
fn wav(path: &str) -> Result<Vec<f32>, String> {
    let b = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{path}: not a WAV file"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (mut at, mut format_ok) = (12usize, false);
    while at + 8 <= b.len() {
        let n = u32_at(at + 4) as usize;
        let end = (at + 8).saturating_add(n).min(b.len());
        match &b[at..at + 4] {
            b"fmt " => {
                if end - (at + 8) < 16 {
                    return Err(format!("{path}: the format chunk is too short"));
                }
                let f = at + 8;
                format_ok = u16_at(f) == 1 && u16_at(f + 2) == 1 && u32_at(f + 4) == 16_000 && u16_at(f + 14) == 16;
            }
            b"data" => {
                if !format_ok {
                    return Err(format!("{path}: not 16 kHz mono 16-bit PCM"));
                }
                return Ok(b[at + 8..end].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect());
            }
            _ => {}
        }
        at = end + (n & 1);
    }
    Err(format!("{path}: no samples"))
}

fn json_text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn run(a: &[String]) -> Result<(), String> {
    let tzf = fs::read(&a[1]).map_err(|e| format!("{}: {e}", a[1]))?;
    let audio = wav(&a[2])?;
    let beam: usize = a[4].parse().map_err(|_| format!("the beam is not a number: {}", a[4]))?;
    let o = tinyasr::buriti_probe::run(&tzf, &audio, &a[3], beam)?;
    if let Some(p) = a.get(5) {
        let mut b = b"TASRENC1".to_vec();
        b.extend((o.frames as u32).to_le_bytes());
        b.extend((o.width as u32).to_le_bytes());
        o.enc.iter().for_each(|v| b.extend(v.to_le_bytes()));
        fs::write(p, b).map_err(|e| format!("{p}: {e}"))?;
    }
    let pieces: Vec<String> = o.pieces.iter().map(|p| json_text(p)).collect();
    println!(
        "TINYASR-UPSTREAM {{\"library_version\":{},\"language\":{},\"beam\":{},\"samples\":{},\"frames\":{},\"width\":{},\"tokens\":{:?},\"token_frames\":{:?},\"pieces\":[{}],\"text\":{}}}",
        o.version,
        json_text(&o.language),
        beam,
        audio.len(),
        o.frames,
        o.width,
        o.tokens,
        o.token_frames,
        pieces.join(","),
        json_text(&o.text)
    );
    Ok(())
}

fn main() {
    let a: Vec<String> = env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: buriti-ci-tinyasr <model.tzf> <clip.wav> <language> <beam> [file for the encoder output]");
        exit(2);
    }
    if let Err(e) = run(&a) {
        eprintln!("buriti-ci-tinyasr: {e}");
        exit(1);
    }
}
