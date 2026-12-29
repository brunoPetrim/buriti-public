//! The pieces one by one, against values worked out by hand or a direct (slow) reference written here.

use super::cluster::{centroids, cluster, nearest, normalise};
use super::fbank::{fbank, frame_count, remove_mean, FRAME, SHIFT};
use super::join::{join, label, Line, Piece};
use super::segment::{masks, window_count, CLASSES, FRAMES, STEP, WINDOW};
use super::turns::{build, frame_time, Turn};

/// A small generator, so that the tests need no crate and always see the same numbers.
pub(super) fn noise(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

// ------------------------------------------------------------------------------------------------ features

/// The same features with a plain Fourier sum in f64, written from the definition.
fn slow_fbank(audio: &[i16]) -> Vec<f64> {
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(8000.0));
    let d = (hi - lo) / 81.0;
    let mut out = Vec::new();
    let mut at = 0;
    while at + 400 <= audio.len() {
        let x: Vec<f64> = audio[at..at + 400].iter().map(|&s| f64::from(s)).collect();
        let mean = x.iter().sum::<f64>() / 400.0;
        let x: Vec<f64> = x.iter().map(|v| v - mean).collect();
        let y: Vec<f64> = (0..400)
            .map(|i| {
                let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / 399.0).cos();
                (x[i] - 0.97 * if i == 0 { x[0] } else { x[i - 1] }) * w
            })
            .collect();
        let power: Vec<f64> = (0..256)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, v) in y.iter().enumerate() {
                    let a = 2.0 * std::f64::consts::PI * (k * i % 512) as f64 / 512.0;
                    re += v * a.cos();
                    im -= v * a.sin();
                }
                re * re + im * im
            })
            .collect();
        for b in 0..80 {
            let (l, c, r) = (lo + b as f64 * d, lo + (b + 1) as f64 * d, lo + (b + 2) as f64 * d);
            let e: f64 = power
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let m = mel(k as f64 * 31.25);
                    let w = if m <= l || m >= r { 0.0 } else if m <= c { (m - l) / (c - l) } else { (r - m) / (r - c) };
                    w * p
                })
                .sum();
            out.push(e.max(f64::from(f32::EPSILON)).ln());
        }
        at += 160;
    }
    out
}

#[test]
fn a70_diar_features_match_a_direct_reference() {
    let mut r = noise(5);
    let audio: Vec<i16> = (0..1300).map(|i| ((i as f64 * 0.21).sin() * 6000.0 + r() * 1500.0 + 300.0) as i16).collect();
    let (got, want) = (fbank(&audio), slow_fbank(&audio));
    assert_eq!((frame_count(1300), got.len()), (6, 480));
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!((f64::from(*a) - b).abs() < 2e-2, "frame {} band {}: {a} instead of {b}", i / 80, i % 80);
    }
}

#[test]
fn a70_diar_only_whole_frames_count_and_the_mean_goes() {
    assert_eq!((frame_count(0), frame_count(FRAME - 1), frame_count(FRAME), frame_count(FRAME + SHIFT)), (0, 0, 1, 2));
    assert_eq!(frame_count(WINDOW), 998);
    let quiet = fbank(&[0i16; 400]);
    assert!(quiet.iter().all(|v| (v - f32::EPSILON.ln()).abs() < 1e-5), "silence is the floor, not minus infinity");
    let mut f: Vec<f32> = (0..240).map(|i| i as f32).collect();
    remove_mean(&mut f);
    assert_eq!((f[0], f[80], f[160], f[239]), (-80.0, 0.0, 80.0, 80.0));
    remove_mean(&mut []);
}

// ------------------------------------------------------------------------------------------------ segmentation

#[test]
fn a70_diar_windows_cover_the_whole_recording() {
    assert_eq!((window_count(0), window_count(WINDOW), window_count(WINDOW + 1), window_count(WINDOW + STEP), window_count(WINDOW + STEP + 1)), (1, 1, 2, 2, 3));
}

#[test]
fn a70_diar_the_seven_classes_are_sets_of_speakers() {
    // one row per class, the class with the largest score wins
    let mut scores = vec![-9.0f32; CLASSES * CLASSES];
    for c in 0..CLASSES {
        scores[c * CLASSES + c] = -0.1;
    }
    // nobody, 1, 2, 3, 1 and 2, 1 and 3, 2 and 3
    assert_eq!(masks(&scores), vec![0b000, 0b001, 0b010, 0b100, 0b011, 0b101, 0b110]);
}

// ------------------------------------------------------------------------------------------------ clustering

fn at(deg: f64) -> Vec<f32> {
    let a = deg.to_radians();
    vec![a.cos() as f32, a.sin() as f32]
}

fn names(v: &[Vec<f32>], threshold: f32, want: Option<usize>, most: usize) -> Vec<usize> {
    let s: Vec<&[f32]> = v.iter().map(Vec::as_slice).collect();
    cluster(&s, threshold, want, most)
}

#[test]
fn a70_diar_the_farthest_members_decide() {
    // distances: 0-40 0.23, 40-65 0.09, 0-65 0.58. The last two join; the first is too far from the member at 65 degrees
    let v = [at(0.0), at(40.0), at(65.0)];
    assert_eq!(names(&v, 0.5, None, 20), vec![0, 1, 1]);
    assert_eq!(names(&v, 0.6, None, 20), vec![0, 0, 0]);
    assert_eq!(names(&v, 0.05, None, 20), vec![0, 1, 2]);
    assert_eq!(names(&v, 0.5, Some(1), 20), vec![0, 0, 0]);
    assert_eq!(names(&v, 0.5, Some(3), 20), vec![0, 1, 2]);
    assert_eq!(names(&v, 0.5, Some(9), 20), vec![0, 1, 2], "more people than vectors");
    assert_eq!(names(&v, 0.05, None, 2), vec![0, 1, 1], "never more than the limit");
    assert_eq!(names(&[], 0.5, None, 20), Vec::<usize>::new());
    assert_eq!(names(&[at(3.0)], 0.5, None, 20), vec![0]);
}

/// Complete linkage by its definition: join the two nearest groups until none is near enough.
fn slow_cluster(v: &[Vec<f32>], threshold: f32) -> Vec<usize> {
    let dist = |a: usize, b: usize| 1.0 - v[a].iter().zip(&v[b]).map(|(x, y)| x * y).sum::<f32>();
    let mut groups: Vec<Vec<usize>> = (0..v.len()).map(|i| vec![i]).collect();
    loop {
        let mut best = (0, 0, f32::INFINITY);
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                let far = groups[i].iter().flat_map(|&a| groups[j].iter().map(move |&b| (a, b))).map(|(a, b)| dist(a, b)).fold(f32::NEG_INFINITY, f32::max);
                if far < best.2 {
                    best = (i, j, far);
                }
            }
        }
        if best.2 >= threshold {
            break;
        }
        let g = groups.remove(best.1);
        groups[best.0].extend(g);
    }
    groups.sort_by_key(|g| g.iter().copied().min());
    let mut out = vec![0; v.len()];
    for (n, g) in groups.iter().enumerate() {
        for &i in g {
            out[i] = n;
        }
    }
    out
}

#[test]
fn a70_diar_clustering_equals_the_definition_on_random_vectors() {
    let mut r = noise(77);
    for n in [2usize, 5, 17, 40] {
        let v: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                let mut x: Vec<f32> = (0..6).map(|_| r() as f32).collect();
                normalise(&mut x);
                x
            })
            .collect();
        for t in [0.2f32, 0.5, 0.8, 1.2] {
            assert_eq!(names(&v, t, None, 1000), slow_cluster(&v, t), "{n} vectors, limit {t}");
        }
    }
}

#[test]
fn a70_diar_centroids_and_the_nearest_one() {
    let v = [at(0.0), at(20.0), at(90.0)];
    let s: Vec<&[f32]> = v.iter().map(Vec::as_slice).collect();
    let c = centroids(&s, &[0, 0, 1], 2);
    assert!((c[0][0] - at(10.0)[0]).abs() < 1e-6 && (c[0][1] - at(10.0)[1]).abs() < 1e-6, "{c:?}");
    assert_eq!((nearest(&at(40.0), &c), nearest(&at(60.0), &c)), (0, 1));
    let mut zero = [0f32; 3];
    normalise(&mut zero);
    assert_eq!(zero, [0.0; 3]);
}

// ------------------------------------------------------------------------------------------------ turns

fn window(parts: &[(usize, usize, u8)]) -> Vec<u8> {
    let mut m = vec![0u8; FRAMES];
    for &(a, z, bits) in parts {
        for v in &mut m[a..z] {
            *v |= bits;
        }
    }
    m
}

#[test]
fn a70_diar_turns_have_the_times_of_the_frames() {
    // local speaker 2 talks first: it is the first one of the answer
    let t = build(&[window(&[(10, 110, 2), (200, 300, 1)])], &[[Some(0), Some(1), None]], WINDOW);
    assert_eq!(t, vec![Turn { start: frame_time(10), end: frame_time(110), speaker: 0 }, Turn { start: frame_time(200), end: frame_time(300), speaker: 1 }]);
    assert!((t[0].start - (10.0 * 270.0 + 495.5) / 16000.0).abs() < 1e-12);
}

#[test]
fn a70_diar_short_gaps_close_and_short_turns_go() {
    let names = [[Some(0), Some(1), None]];
    // 29 frames are 0.489 s, 30 are 0.506 s; 17 frames are 0.287 s, 18 are 0.304 s
    let t = build(&[window(&[(0, 50, 1), (79, 150, 1), (180, 250, 1)])], &names, WINDOW);
    assert_eq!(t.iter().map(|t| (t.start, t.end)).collect::<Vec<_>>(), vec![(frame_time(0), frame_time(150)), (frame_time(180), frame_time(250))]);
    let t = build(&[window(&[(0, 17, 1), (100, 118, 1)])], &names, WINDOW);
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].start, frame_time(100));
    // a turn does not pass the end of the recording
    let t = build(&[window(&[(0, 589, 1)])], &names, 3 * 16_000);
    assert_eq!((t.len(), t[0].end), (1, 3.0));
    assert!(build(&[window(&[])], &names, WINDOW).is_empty());
}

#[test]
fn a70_diar_the_windows_vote() {
    // three windows see the seconds 2 to 10. One of them hears a second voice there: one of three is not enough
    let names = [[Some(0), Some(1), None]; 3];
    let w = [window(&[(0, 589, 1)]), window(&[(0, 589, 1)]), window(&[(0, 589, 1), (100, 200, 2)])];
    let t = build(&w, &names, WINDOW + 2 * STEP);
    assert_eq!(t.len(), 1, "{t:?}");
    // two of three are: both voices are kept
    let w = [window(&[(0, 589, 1)]), window(&[(0, 589, 1), (159, 259, 2)]), window(&[(0, 589, 1), (100, 200, 2)])];
    let t = build(&w, &names, WINDOW + 2 * STEP);
    assert_eq!(t.iter().map(|t| t.speaker).collect::<Vec<_>>(), vec![0, 1], "{t:?}");
    assert!((t[1].start - frame_time(119 + 100)).abs() < 0.02, "{t:?}");
    // two local speakers of one window with the same name are one person
    let t = build(&[window(&[(0, 100, 1), (50, 200, 2)])], &[[Some(0), Some(0), None]], WINDOW);
    assert_eq!((t.len(), t[0].end), (1, frame_time(200)));
}

// ------------------------------------------------------------------------------------------------ the text

fn turn(start: f64, end: f64, speaker: usize) -> Turn {
    Turn { start, end, speaker }
}

fn piece(start: f64, end: f64, text: &str) -> Piece {
    (start, end, text.to_string())
}

fn line(start: f64, end: f64, text: &str, speaker: usize) -> Line {
    Line { start, end, text: text.to_string(), speaker: Some(speaker) }
}

#[test]
fn a70_diar_labels() {
    assert_eq!([0, 1, 25, 26, 27, 52].map(label), ["A", "B", "Z", "AA", "AB", "BA"]);
}

#[test]
fn a70_diar_each_piece_gets_who_talks_most() {
    let turns = [turn(0.0, 3.0, 0), turn(3.2, 6.0, 1)];
    let seg = [piece(0.0, 2.9, "Hello there."), piece(2.8, 6.0, "Hi, how are you?"), piece(9.0, 9.5, "Bye.")];
    // the last piece touches nobody: the nearest turn
    assert_eq!(join(&seg, &[], &turns), vec![line(0.0, 2.9, "Hello there.", 0), line(2.8, 6.0, "Hi, how are you?", 1), line(9.0, 9.5, "Bye.", 1)]);
    assert_eq!(join(&seg[..1], &[], &[])[0].speaker, None, "no voice at all");
    assert!(join(&[], &[], &turns).is_empty());
}

#[test]
fn a70_diar_a_piece_is_cut_where_the_speaker_changes() {
    let turns = [turn(0.0, 2.0, 0), turn(2.0, 4.0, 1)];
    let seg = [piece(0.0, 4.0, "Are you there?  Yes, I am."), piece(4.0, 5.0, "Good.")];
    let words = [piece(0.0, 0.5, "Are"), piece(0.5, 1.0, "you"), piece(1.0, 1.9, "there?"), piece(2.1, 2.5, "Yes,"), piece(2.5, 3.0, "I"), piece(3.0, 3.8, "am."), piece(4.1, 4.9, "Good.")];
    let want = vec![line(0.0, 1.9, "Are you there?", 0), line(2.1, 4.0, "Yes, I am.", 1), line(4.0, 5.0, "Good.", 1)];
    assert_eq!(join(&seg, &words, &turns), want);
    // one lone word between two of the same person is a wrong time
    let odd = [turn(0.0, 0.5, 0), turn(0.5, 1.0, 1), turn(1.0, 2.0, 0), turn(2.0, 4.0, 1)];
    assert_eq!(join(&seg, &words, &odd), want);
    // words that do not spell the text are not used
    let other = [piece(0.0, 0.5, "Was"), piece(0.5, 4.0, "anders")];
    assert_eq!(join(&seg[..1], &other, &turns).len(), 1);
    // one person fills most of it: whole
    assert_eq!(join(&seg[..1], &words, &[turn(0.0, 3.4, 0), turn(3.4, 4.0, 1)]), vec![line(0.0, 4.0, "Are you there?  Yes, I am.", 0)]);
}

#[test]
fn a70_diar_text_without_spaces_is_cut_too() {
    let turns = [turn(0.0, 2.0, 0), turn(2.0, 4.0, 1)];
    let words = [piece(0.0, 1.0, "\u{4f60}"), piece(1.0, 1.9, "\u{597d}"), piece(2.1, 3.0, "\u{518d}"), piece(3.0, 4.0, "\u{89c1}")];
    let got = join(&[piece(0.0, 4.0, "\u{4f60}\u{597d}\u{518d}\u{89c1}")], &words, &turns);
    assert_eq!(got.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(), vec!["\u{4f60}\u{597d}", "\u{518d}\u{89c1}"]);
}
