//! Tests of the isolated image decoder (D103): they run the real BINARY (`buriti --image-decode`), like `docx_child.rs`,
//! because the unit tests decode in process. Every process started here has a time limit and is killed by its own PID.

use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const EXE: &str = env!("CARGO_BIN_EXE_buriti");

fn png(w: u32, h: u32, value: u8) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut e = png::Encoder::new(&mut out, w, h);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(&vec![value; (w * h * 3) as usize]).unwrap();
    }
    out
}

fn request(tile: u32, max_grid: u32, file: &[u8]) -> Vec<u8> {
    let mut v: Vec<u8> = [tile, max_grid, 0, 0, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    v.extend_from_slice(file);
    v
}

/// Runs the child with `input` on stdin; (exit code, or None if the watchdog of the test killed it; stdout).
fn run_child(input: &[u8], env: &[(&str, &str)], limit: Duration) -> (Option<i32>, Vec<u8>) {
    let mut cmd = Command::new(EXE);
    cmd.arg("--image-decode").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let start = Instant::now();
    let mut child = cmd.spawn().expect("spawn");
    let mut stdin = child.stdin.take().unwrap();
    let data = input.to_vec();
    let w = thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let mut so = child.stdout.take().unwrap();
    let r = thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.by_ref().take(16 << 20).read_to_end(&mut v);
        v
    });
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    let _ = w.join();
    (status.and_then(|s| s.code()), r.join().unwrap())
}

#[test]
fn the_child_returns_the_tiles() {
    let (code, out) = run_child(&request(8, 2, &png(20, 12, 90)), &[], Duration::from_secs(30));
    assert_eq!(code, Some(0));
    // grid 2 x 2, four slices and the overview of 8 x 8 x 3 bytes each
    assert_eq!(out.len(), 8 + 5 * 192);
    assert_eq!(&out[..8], &[2, 0, 0, 0, 2, 0, 0, 0]);
    assert!(out[8..].iter().all(|&b| b == 90));
}

#[test]
fn the_child_refuses_junk_and_bad_requests() {
    for (input, expect) in [
        (request(8, 2, b"not an image"), 22),
        (request(8, 2, &png(20, 12, 1)[..40]), 22),
        (request(0, 2, &png(2, 2, 1)), 22),
        (request(8, 99, &png(2, 2, 1)), 22),
        (vec![1, 2, 3], 23),
        (request(8, 2, &vec![0; 6 << 20]), 23),
    ] {
        let (code, out) = run_child(&input, &[], Duration::from_secs(30));
        assert_eq!(code, Some(expect), "{} bytes", input.len());
        assert!(out.is_empty());
    }
}

#[test]
fn a_stuck_child_ends_by_itself() {
    let env = [("BURITI_TEST_PDF_CHILD", "hang"), ("BURITI_TEST_PDF_CHILD_DEADLINE_MS", "500")];
    let (code, _) = run_child(&request(8, 2, &png(2, 2, 1)), &env, Duration::from_secs(20));
    assert_eq!(code, Some(24), "the watchdog of the child, not of the test");
}
