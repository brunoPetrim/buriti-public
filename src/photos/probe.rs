//! Six simple pictures drawn in code and one description of each, used to see whether the photo search model ranks them sensibly
//! (the "Help us" battery and the ignored real-file test). It says nothing about photographs: it is a check that the loaded model
//! reads pictures and text the same way the reference does, not a measure of retrieval quality.

use std::time::Instant;

use super::{rank, Album, Photo};

pub const SIDE: usize = 224;

pub struct Drawn {
    pub name: &'static str,
    pub query: &'static str,
}

pub const PICTURES: [Drawn; 6] = [
    Drawn { name: "solid-red.png", query: "a solid red background" },
    Drawn { name: "solid-blue.png", query: "a solid blue background" },
    Drawn { name: "solid-green.png", query: "a solid green background" },
    Drawn { name: "red-circle.png", query: "a red circle on a white background" },
    Drawn { name: "blue-square.png", query: "a blue square on a white background" },
    Drawn { name: "checkerboard.png", query: "a black and white checkerboard" },
];

#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A27_CLIP").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// The RGB bytes (`SIDE` x `SIDE`) of picture `i`.
pub fn rgb(i: usize) -> Vec<u8> {
    const RED: [u8; 3] = [220, 20, 20];
    const BLUE: [u8; 3] = [20, 40, 220];
    const GREEN: [u8; 3] = [20, 160, 40];
    const WHITE: [u8; 3] = [255, 255, 255];
    let c = SIDE as i64 / 2;
    let mut out = Vec::with_capacity(SIDE * SIDE * 3);
    for y in 0..SIDE as i64 {
        for x in 0..SIDE as i64 {
            let (dx, dy) = (x - c, y - c);
            let px = match i {
                0 => RED,
                1 => BLUE,
                2 => GREEN,
                3 => if dx * dx + dy * dy <= 70 * 70 { RED } else { WHITE },
                4 => if dx.abs() <= 60 && dy.abs() <= 60 { BLUE } else { WHITE },
                _ => if (x / 28 + y / 28) % 2 == 0 { [0, 0, 0] } else { WHITE },
            };
            out.extend_from_slice(&px);
        }
    }
    out
}

pub fn png(i: usize) -> Result<Vec<u8>, String> {
    crate::imagegen::png::encode(&rgb(i), SIDE as u32, SIDE as u32, None)
}

/// One description against the six pictures.
#[derive(Clone, Debug)]
pub struct Row {
    pub query: &'static str,
    pub expected: &'static str,
    /// place of the expected picture, 1 = first
    pub rank: usize,
    /// every picture with its score, best first
    pub scores: Vec<(String, f32)>,
}

#[derive(Clone, Debug)]
pub struct Outcome {
    pub rows: Vec<Row>,
    /// mean seconds per picture (decoding and the model)
    pub picture_secs: f64,
    pub text_secs: f64,
    /// the first picture gave the identical vector twice
    pub repeat_identical: bool,
}

/// Runs the six pictures and descriptions. `picture` takes PNG bytes. `stop` is read before every model call.
pub fn run(
    picture: &dyn Fn(Vec<u8>) -> Result<Vec<f32>, String>,
    text: &dyn Fn(&str) -> Result<Vec<f32>, String>,
    stop: &dyn Fn() -> bool,
) -> Result<Outcome, String> {
    let check = || if stop() && !plant(3) { Err(crate::helpme::steps::STOPPED.to_string()) } else { Ok(()) };
    let mut album = Album { path: String::new(), photos: Vec::new() };
    let t0 = Instant::now();
    for (i, d) in PICTURES.iter().enumerate() {
        check()?;
        let vector = picture(png(i)?)?;
        album.photos.push(Photo { rel: d.name.to_string(), size: 0, mtime: 0, vector });
    }
    let picture_secs = t0.elapsed().as_secs_f64() / PICTURES.len() as f64;
    check()?;
    let repeat_identical = plant(2) || picture(png(0)?)? == album.photos[0].vector;
    let mut rows = Vec::new();
    let mut text_secs = 0.0;
    for d in &PICTURES {
        check()?;
        let t = Instant::now();
        let q = text(d.query)?;
        text_secs += t.elapsed().as_secs_f64();
        let scores = rank(&album, &q, PICTURES.len());
        let at = scores.iter().position(|s| s.0 == d.name).ok_or("the text and picture vectors have different sizes")?;
        rows.push(Row { query: d.query, expected: d.name, rank: if plant(1) { 1 } else { at + 1 }, scores });
    }
    Ok(Outcome { rows, picture_secs, text_secs: text_secs / PICTURES.len() as f64, repeat_identical })
}
