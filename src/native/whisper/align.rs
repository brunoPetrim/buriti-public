//! Word timestamps (ROADMAP item 106): align the text tokens of a window to the encoder frames with the CROSS-ATTENTION
//! of a few heads and dynamic time warping, as OpenAI `whisper/timing.py` does (and whisper.cpp's DTW mode).
//!
//! Heads: the presets of whisper.cpp for the multilingual models (`g_aheads_*` in `src/whisper.cpp`, master read on
//! 2026-12-19; OpenAI's `_ALIGNMENT_HEADS` encode the same idea). (layer, head) of the TEXT decoder:
//! tiny (audio 4, text 4): 2.2 3.0 3.2 3.3 3.4 3.5; base (6, 6): 3.1 4.2 4.3 4.7 5.1 5.2 5.4 5.6;
//! small (12, 12): 5.3 5.9 8.0 8.4 8.7 8.8 9.0 9.7 9.9 10.5; medium (24, 24): 13.15 15.4 15.15 16.1 20.0 23.4;
//! large-v3-turbo (32, 4): 2.4 2.11 3.3 3.6 3.11 3.14. Any other shape (large-v3 32/32 is not offered): every head of
//! the upper half of the decoder layers (whisper.cpp's "top most layers" mode).
//!
//! Recipe (timing.py): the tokens `sot_sequence, <|notimestamps|>, text, <|eot|>` are run once; the attention
//! probabilities (softmax over all frames) are cut to the real frames of the window, normalised over the token axis
//! (population mean and standard deviation), median filtered along time (width 7), averaged over the heads; the rows
//! from `<|notimestamps|>` to the last text token are warped against time; a row's first frame is the start of the
//! token it predicts. Then OpenAI's punctuation merging and the long-word truncation at sentence marks.
//!
//! What is NOT done: OpenAI's later adjustments of the SEGMENT times (pause handling, hallucination skipping) and the
//! `condition` on the previous window's last speech time. Never compared with whisper.cpp or OpenAI on a real file.

use super::tokens::{plant26, token_bytes, Specials};

/// Seconds of one encoder frame (two mel frames).
pub const FRAME_S: f32 = 0.02;
const MEDFILT_WIDTH: usize = 7;
const PREPEND: &str = "\"'\u{201c}\u{bf}([{-";
const APPEND: &str = "\"'.\u{3002},\u{ff0c}!\u{ff01}?\u{ff1f}:\u{ff1a}\u{201d})]}\u{3001}";
const SENTENCE_END: &str = ".\u{3002}!\u{ff01}?\u{ff1f}";
const PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
/// The `sot_sequence`: start of transcript, language, task.
pub const SOT_LEN: usize = 3;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Word {
    pub start_s: f32,
    pub end_s: f32,
    /// raw text, usually with a leading space
    pub text: String,
}

/// A word while it is being built: the number of text tokens it holds decides the segment it belongs to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Timed {
    pub word: Word,
    pub n_tokens: usize,
}

/// (layer, head) pairs used for the alignment of a model of this shape.
pub fn alignment_heads(n_audio_layer: usize, n_text_layer: usize, n_text_head: usize) -> Vec<(usize, usize)> {
    let preset: &[(usize, usize)] = match (n_audio_layer, n_text_layer) {
        (4, 4) => &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
        (6, 6) => &[(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)],
        (12, 12) => &[(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
        (24, 24) => &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
        (32, 4) => &[(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
        _ => &[],
    };
    let fits = !preset.is_empty() && preset.iter().all(|&(l, h)| l < n_text_layer && h < n_text_head);
    if fits && !plant26(7) {
        return preset.to_vec();
    }
    (n_text_layer / 2..n_text_layer).flat_map(|l| (0..n_text_head).map(move |h| (l, h))).collect()
}

/// Median of the `width` neighbours of every value, with reflected edges; the width shrinks for very short rows.
pub(crate) fn median_filter(row: &[f32], width: usize) -> Vec<f32> {
    let n = row.len();
    let mut w = width;
    if w >= n {
        w = if n % 2 == 1 { n.saturating_sub(2) } else { n.saturating_sub(1) };
    }
    if w <= 1 || plant26(2) {
        return row.to_vec();
    }
    let half = (w / 2) as isize;
    let mut buf = Vec::with_capacity(w);
    (0..n as isize)
        .map(|i| {
            buf.clear();
            for d in -half..=half {
                let mut j = i + d;
                if j < 0 {
                    j = -j;
                }
                if j >= n as isize {
                    j = 2 * (n as isize - 1) - j;
                }
                buf.push(row[j as usize]);
            }
            buf.sort_by(f32::total_cmp);
            buf[w / 2]
        })
        .collect()
}

/// `att[head][token][frame]` -> `[token][frame]`: per head, normalised over the tokens of every frame and median
/// filtered over time; then the mean over the heads. Every head must have the same shape.
pub(crate) fn combine(att: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    let n_tok = att.first().map_or(0, |h| h.len());
    let n_frames = att.first().and_then(|h| h.first()).map_or(0, |r| r.len());
    let mut out = vec![vec![0f32; n_frames]; n_tok];
    for head in att {
        let mut norm = head.clone();
        if !plant26(3) {
            for f in 0..n_frames {
                let mean = head.iter().map(|r| f64::from(r[f])).sum::<f64>() / n_tok as f64;
                let var = head.iter().map(|r| (f64::from(r[f]) - mean).powi(2)).sum::<f64>() / n_tok as f64;
                let std = var.sqrt();
                for r in norm.iter_mut() {
                    r[f] = if std > 0.0 { ((f64::from(r[f]) - mean) / std) as f32 } else { 0.0 };
                }
            }
        }
        for (o, r) in out.iter_mut().zip(&norm) {
            for (a, b) in o.iter_mut().zip(median_filter(r, MEDFILT_WIDTH)) {
                *a += b / att.len() as f32;
            }
        }
    }
    out
}

/// Dynamic time warping over a cost matrix `[row][column]`: the cheapest monotone path from the first cell to the last
/// with the steps diagonal, down and right (ties as timing.py). Returns the cells of the path in order.
pub(crate) fn dtw(x: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let n = x.len();
    let m = x.first().map_or(0, |r| r.len());
    if n == 0 || m == 0 {
        return Vec::new();
    }
    let w = m + 1;
    let mut cost = vec![f64::INFINITY; (n + 1) * w];
    let mut trace = vec![2u8; (n + 1) * w];
    cost[0] = 0.0;
    for j in 1..=m {
        for i in 1..=n {
            let c0 = if plant26(1) { f64::INFINITY } else { cost[(i - 1) * w + j - 1] };
            let c1 = cost[(i - 1) * w + j];
            let c2 = cost[i * w + j - 1];
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            // the first cell has only the diagonal predecessor (the origin)
            let c = if i == 1 && j == 1 { 0.0 } else { c };
            let t = if i == 1 && j == 1 { 0 } else { t };
            cost[i * w + j] = f64::from(x[i - 1][j - 1]) + c;
            trace[i * w + j] = t;
        }
    }
    let (mut i, mut j) = (n, m);
    let mut path = Vec::with_capacity(n + m);
    while i > 0 && j > 0 {
        path.push((i - 1, j - 1));
        match trace[i * w + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    path.reverse();
    path
}

/// The first frame of every row of the path.
pub(crate) fn start_frames(path: &[(usize, usize)], n_rows: usize) -> Vec<usize> {
    let mut out = vec![usize::MAX; n_rows];
    for &(i, j) in path {
        if i < n_rows && out[i] == usize::MAX {
            out[i] = j;
        }
    }
    let mut last = 0;
    for v in out.iter_mut() {
        if *v == usize::MAX {
            *v = last;
        }
        last = *v;
    }
    out
}

/// Text tokens grouped into words, with the token count of each. Languages without spaces: one word per character
/// group; the others: a new word at a leading space or a punctuation token.
pub(crate) fn split_into_words(vocab: &[Vec<u8>], sp: &Specials, tokens: &[u32], language: &str) -> Vec<(String, usize)> {
    let mut pieces: Vec<(String, usize)> = Vec::new();
    let mut buf: Vec<u8> = Vec::new();
    let mut n = 0;
    for &t in tokens {
        buf.extend_from_slice(token_bytes(vocab, sp, t));
        n += 1;
        let incomplete = matches!(std::str::from_utf8(&buf), Err(e) if e.error_len().is_none());
        if !incomplete {
            pieces.push((String::from_utf8_lossy(&buf).into_owned(), n));
            buf.clear();
            n = 0;
        }
    }
    if n > 0 {
        pieces.push((String::from_utf8_lossy(&buf).into_owned(), n));
    }
    if matches!(language, "zh" | "ja" | "th" | "lo" | "my" | "yue") {
        return pieces;
    }
    let mut words: Vec<(String, usize)> = Vec::new();
    for (p, k) in pieces {
        match words.last_mut() {
            Some(w) if !p.starts_with(' ') && !PUNCTUATION.contains(p.trim()) => {
                w.0.push_str(&p);
                w.1 += k;
            }
            _ => words.push((p, k)),
        }
    }
    words
}

/// OpenAI's `merge_punctuations`: an opening mark joins the next word, a closing one the previous word (whose times
/// stay). A merged word is left empty with no tokens.
pub(crate) fn merge_punctuation(words: &mut [Timed]) {
    if plant26(5) {
        return;
    }
    for i in 0..words.len().saturating_sub(1) {
        let t = words[i].word.text.clone();
        if t.starts_with(' ') && !t.trim().is_empty() && PREPEND.contains(t.trim()) {
            let n = words[i].n_tokens;
            words[i + 1].word.text = format!("{t}{}", words[i + 1].word.text);
            words[i + 1].n_tokens += n;
            words[i].word.text.clear();
            words[i].n_tokens = 0;
        }
    }
    let mut i = 0;
    for j in 1..words.len() {
        let next = words[j].word.text.clone();
        let prev = &words[i].word.text;
        if !prev.is_empty() && !prev.ends_with(' ') && !next.is_empty() && APPEND.contains(next.as_str()) {
            let n = words[j].n_tokens;
            words[i].word.text.push_str(&next);
            words[i].n_tokens += n;
            words[j].word.text.clear();
            words[j].n_tokens = 0;
        } else {
            i = j;
        }
    }
}

/// OpenAI's long-word truncation: with `max = 2 * min(0.7, median duration)`, a longer word at a sentence mark is cut.
pub(crate) fn clip_long_words(words: &mut [Timed]) {
    if plant26(6) {
        return;
    }
    let mut d: Vec<f32> = words.iter().map(|w| w.word.end_s - w.word.start_s).filter(|&d| d > 0.0).collect();
    if d.is_empty() {
        return;
    }
    d.sort_by(f32::total_cmp);
    let median = if d.len() % 2 == 1 { d[d.len() / 2] } else { (d[d.len() / 2 - 1] + d[d.len() / 2]) * 0.5 };
    let max = 2.0 * median.min(0.7);
    let mark = |t: &str| !t.is_empty() && SENTENCE_END.contains(t);
    for i in 1..words.len() {
        if words[i].word.end_s - words[i].word.start_s > max {
            if mark(&words[i].word.text) {
                words[i].word.end_s = words[i].word.start_s + max;
            } else if mark(&words[i - 1].word.text) {
                words[i].word.start_s = words[i].word.end_s - max;
            }
        }
    }
}

/// Words of the text tokens of a window from the attention of the alignment heads over the sequence
/// `sot_sequence, <|notimestamps|>, text, <|eot|>` (`att[head][position][frame]`). `audio_frames` are the window's
/// 10 ms frames. Times are from the start of the window.
pub(crate) fn words_from_attention(
    att: &[Vec<Vec<f32>>],
    vocab: &[Vec<u8>],
    sp: &Specials,
    text: &[u32],
    language: &str,
    audio_frames: usize,
) -> Vec<Timed> {
    let n_rows = text.len() + 1;
    let first = if plant26(4) { SOT_LEN - 1 } else { SOT_LEN };
    let frames = att.first().and_then(|h| h.first()).map_or(0, |r| r.len()).min((audio_frames / 2).max(1));
    if text.is_empty() || frames == 0 || att.iter().any(|h| h.len() < first + n_rows) {
        return Vec::new();
    }
    let cut: Vec<Vec<Vec<f32>>> = att.iter().map(|h| h.iter().map(|r| r[..frames].to_vec()).collect()).collect();
    let all = combine(&cut);
    let neg: Vec<Vec<f32>> = all[first..first + n_rows].iter().map(|r| r.iter().map(|v| -v).collect()).collect();
    let starts = start_frames(&dtw(&neg), n_rows);
    let mut at = 0;
    let mut out: Vec<Timed> = split_into_words(vocab, sp, text, language)
        .into_iter()
        .map(|(t, n)| {
            let (a, b) = (starts[at], starts[at + n]);
            at += n;
            Timed { word: Word { start_s: a as f32 * FRAME_S, end_s: b as f32 * FRAME_S, text: t }, n_tokens: n }
        })
        .collect();
    merge_punctuation(&mut out);
    out.retain(|w| !w.word.text.is_empty());
    clip_long_words(&mut out);
    out
}

/// Hands the words to the segments in order: a segment takes words until it has as many tokens as it holds.
pub(crate) fn words_per_segment(words: Vec<Timed>, tokens_per_segment: &[usize]) -> Vec<Vec<Word>> {
    let mut it = words.into_iter();
    tokens_per_segment
        .iter()
        .map(|&n| {
            let (mut have, mut out) = (0, Vec::new());
            while have < n {
                let Some(w) = it.next() else { break };
                have += w.n_tokens;
                out.push(w.word);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::whisper::decoder::tests::rand_vec;

    #[test]
    fn heads_of_each_model_and_the_fallback() {
        assert_eq!(alignment_heads(4, 4, 6), vec![(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)]);
        assert_eq!(alignment_heads(6, 6, 8).len(), 8);
        assert_eq!(alignment_heads(12, 12, 12).len(), 10);
        assert_eq!(alignment_heads(24, 24, 16)[0], (13, 15));
        assert_eq!(alignment_heads(32, 4, 20)[0], (2, 4), "turbo is told apart from tiny by the audio layers");
        assert_eq!(alignment_heads(1, 2, 2), vec![(1, 0), (1, 1)], "an unknown shape: the upper layers");
        assert_eq!(alignment_heads(4, 4, 2), vec![(2, 0), (2, 1), (3, 0), (3, 1)], "a preset that does not fit");
    }

    /// The same combination written the long way in f64.
    fn reference(att: &[Vec<Vec<f32>>]) -> Vec<Vec<f64>> {
        let (t, f) = (att[0].len(), att[0][0].len());
        let mut out = vec![vec![0f64; f]; t];
        for h in att {
            let mut z = vec![vec![0f64; f]; t];
            for c in 0..f {
                let col: Vec<f64> = (0..t).map(|r| f64::from(h[r][c])).collect();
                let m = col.iter().sum::<f64>() / t as f64;
                let s = (col.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / t as f64).sqrt();
                for r in 0..t {
                    z[r][c] = if s > 0.0 { (col[r] - m) / s } else { 0.0 };
                }
            }
            for r in 0..t {
                for c in 0..f as i64 {
                    let mut win: Vec<f64> = (c - 3..=c + 3)
                        .map(|j| {
                            let j = if j < 0 { -j } else if j >= f as i64 { 2 * (f as i64 - 1) - j } else { j };
                            z[r][j as usize]
                        })
                        .collect();
                    win.sort_by(f64::total_cmp);
                    out[r][c as usize] += win[3] / att.len() as f64;
                }
            }
        }
        out
    }

    #[test]
    fn combine_matches_an_f64_reference() {
        let att: Vec<Vec<Vec<f32>>> = (0..3).map(|h| (0..5).map(|t| rand_vec(20, (h * 10 + t) as u64 + 1)).collect()).collect();
        let (got, want) = (combine(&att), reference(&att));
        for (a, b) in got.iter().zip(&want) {
            for (x, y) in a.iter().zip(b) {
                assert!((f64::from(*x) - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
        assert_eq!(median_filter(&[1.0, 2.0], 7), vec![1.0, 2.0], "too short to filter");
    }

    /// Cheapest path by trying all of them.
    fn brute(x: &[Vec<f32>], i: usize, j: usize) -> (f64, Vec<(usize, usize)>) {
        let here = f64::from(x[i][j]);
        if i == 0 && j == 0 {
            return (here, vec![(0, 0)]);
        }
        let mut best: (f64, Vec<(usize, usize)>) = (f64::INFINITY, Vec::new());
        let mut from = Vec::new();
        if i > 0 && j > 0 {
            from.push((i - 1, j - 1));
        }
        if i > 0 {
            from.push((i - 1, j));
        }
        if j > 0 {
            from.push((i, j - 1));
        }
        for (a, b) in from {
            let r = brute(x, a, b);
            if r.0 < best.0 {
                best = r;
            }
        }
        best.0 += here;
        best.1.push((i, j));
        best
    }

    #[test]
    fn dtw_matches_brute_force() {
        for seed in 0..40u64 {
            let (n, m) = (1 + (seed % 4) as usize, 4 + (seed % 3) as usize);
            let x: Vec<Vec<f32>> = (0..n).map(|r| rand_vec(m, seed * 7 + r as u64 + 3)).collect();
            assert_eq!(dtw(&x), brute(&x, n - 1, m - 1).1, "seed {seed}");
        }
        assert!(dtw(&[]).is_empty());
        assert_eq!(start_frames(&[(0, 0), (0, 1), (1, 2), (2, 2)], 3), vec![0, 2, 2]);
    }

    fn vocab() -> Vec<Vec<u8>> {
        let mut v = vec![Vec::new(); 300];
        for (i, w) in [" a", " b", " c", "d", ".", " (", "x", " ."].iter().enumerate() {
            v[100 + i] = w.as_bytes().to_vec();
        }
        v[200] = vec![0xc3];
        v[201] = vec![0xa9];
        v
    }

    #[test]
    fn words_start_where_the_attention_peaks() {
        let sp = Specials::new(51865).unwrap();
        let text = [100u32, 101, 102];
        // rows: 3 sot, then <|notimestamps|> and the text (one block of 10 frames each), then eot
        let att: Vec<Vec<Vec<f32>>> = vec![(0..3 + 4 + 1)
            .map(|p| (0..50).map(|f| if (3..7).contains(&p) && (f / 10).min(3) == p - 3 { 1.0 } else { 0.0 }).collect())
            .collect()];
        let w = words_from_attention(&att, &vocab(), &sp, &text, "en", 80);
        let got: Vec<(String, i32, i32)> = w.iter().map(|w| (w.word.text.clone(), (w.word.start_s * 100.0).round() as i32, (w.word.end_s * 100.0).round() as i32)).collect();
        assert_eq!(got, vec![(" a".to_string(), 0, 20), (" b".to_string(), 20, 40), (" c".to_string(), 40, 60)]);
        assert!(words_from_attention(&att, &vocab(), &sp, &[], "en", 80).is_empty());
    }

    #[test]
    fn words_are_split_at_spaces_punctuation_and_whole_characters() {
        let (sp, v) = (Specials::new(51865).unwrap(), vocab());
        let s = |t: &[u32], l: &str| split_into_words(&v, &sp, t, l);
        assert_eq!(s(&[100, 103, 104, 101], "en"), vec![(" ad".to_string(), 2), (".".to_string(), 1), (" b".to_string(), 1)]);
        assert_eq!(s(&[100, 200, 201], "en"), vec![(" a\u{e9}".to_string(), 3)]);
        assert_eq!(s(&[103, 200, 201, 106], "ja"), vec![("d".to_string(), 1), ("\u{e9}".to_string(), 2), ("x".to_string(), 1)]);
    }

    fn t(text: &str, a: f32, b: f32) -> Timed {
        Timed { word: Word { start_s: a, end_s: b, text: text.to_string() }, n_tokens: 1 }
    }

    #[test]
    fn punctuation_joins_its_word_and_segments_take_their_tokens() {
        let mut w = vec![t(" (", 0.0, 0.1), t("a", 0.1, 0.5), t(".", 0.5, 0.9), t(" b", 0.9, 1.0)];
        merge_punctuation(&mut w);
        w.retain(|w| !w.word.text.is_empty());
        assert_eq!(w.iter().map(|w| (w.word.text.as_str(), w.n_tokens)).collect::<Vec<_>>(), vec![(" (a.", 3), (" b", 1)]);
        assert_eq!(w[0].word.end_s, 0.5, "the closing mark does not move the end");
        let per = words_per_segment(w, &[3, 1]);
        assert_eq!((per[0].len(), per[1].len()), (1, 1));
    }

    #[test]
    fn a_very_long_word_at_a_sentence_mark_is_cut() {
        let mut w = vec![t(" a", 0.0, 0.2), t(".", 0.2, 3.0), t(" b", 3.0, 6.0), t(" c", 6.0, 6.2), t(" d", 6.2, 6.4)];
        clip_long_words(&mut w);
        // median 0.2: at most 0.4
        assert!((w[1].word.end_s - 0.6).abs() < 1e-5);
        assert!((w[2].word.start_s - 5.6).abs() < 1e-5);
        assert_eq!(w[0].word.end_s, 0.2);
    }
}
