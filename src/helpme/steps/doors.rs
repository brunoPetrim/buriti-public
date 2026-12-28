//! Part of step 3: THE FOUR DOORS (ROADMAP 131 e). The same question through the page, the command line, the OpenAI API and the Anthropic API of
//! this very program: the text must be the same (greedy), and no door may keep the user waiting longer than the page does. The same rules as
//! `tools/four-doors.js`, with less rounds. Another text is a FAIL; a slower door is a FINDING (the computer may be doing something else).
//! The command line is a real process of this executable (`buriti run`); the time it takes to start (`buriti ps`) is taken off before comparing.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{clip, median, Ctx, R, SPEED_TEXT, STOPPED};
use crate::helpme::report::Status;

pub const DOORS: [&str; 4] = ["page", "command line", "OpenAI API", "Anthropic API"];
const CLI: usize = 1;
const TOKENS: u32 = 32;
const ROUNDS: usize = 3;
const LIMIT: f64 = 0.1;
/// under this difference nobody notices, and the clock of a busy computer moves that much
const SMALL_MS: f64 = 60.0;
const ANSWER_LIMIT: Duration = Duration::from_secs(600);

const SAME: [&str; 2] = ["Name three fruits and say one thing about each.", "Explique em duas frases por que o c\u{e9}u \u{e9} azul. N\u{e3}o use listas."];

/// One answer through one door. Times in milliseconds from the moment of the question.
#[derive(Clone, Debug, Default)]
pub struct Said {
    pub text: String,
    pub first: f64,
    pub last: f64,
    pub pieces: usize,
}

/// Planted defects (`BURITI_PLANT_A69_DOORS=<n>`, tests only): 1 another text counts as the same, 2 a slow door is never reported,
/// 3 the thinking of the OpenAI and Anthropic answers is dropped, 4 the start of the process is not taken off the command line.
fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A69_DOORS").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}

/// The text of one event of any of the three HTTP doors. The page sends the thinking inside the text, the two APIs apart: both count.
fn piece_of(v: &Value) -> String {
    let s = |x: &Value| x.as_str().unwrap_or("").to_string();
    if v["choices"].is_array() {
        let d = &v["choices"][0]["delta"];
        return if plant(3) { s(&d["content"]) } else { s(&d["reasoning_content"]) + &s(&d["content"]) };
    }
    if v["type"] == "content_block_delta" {
        return if plant(3) { s(&v["delta"]["text"]) } else { s(&v["delta"]["thinking"]) + &s(&v["delta"]["text"]) };
    }
    String::new()
}

/// What is compared: the words, without the marks around the thinking (a door may show them or not) and without the spaces around them.
fn plain(t: &str) -> String {
    t.replace("<think>", " ").replace("</think>", " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The doors whose text is not the text of the page. `None` = the door was not asked.
pub fn odd(texts: &[Option<String>; 4]) -> Vec<usize> {
    let page = texts[0].as_deref().map(plain).unwrap_or_default();
    (1..4).filter(|&d| texts[d].as_deref().is_some_and(|t| plain(t) != page && !plant(1))).collect()
}

/// Half the distance between the best and the worst round, against the median: how far the same thing is from itself.
fn noise(v: &[f64]) -> f64 {
    let (lo, hi) = v.iter().fold((f64::MAX, 0.0f64), |(a, b), &x| (a.min(x), b.max(x)));
    match median(v.to_vec()) {
        Some(m) if v.len() > 1 && m > 0.0 => (hi - lo) / 2.0 / m,
        _ => 0.0,
    }
}

/// Is a door slower than the page? `extra` = what the door costs by nature (the process of a command). `small` = the difference that never counts.
/// Returns how many times the time of the page it takes, and the verdict; `None` without numbers.
pub fn slower(page: &[f64], door: &[f64], extra: f64, small: f64) -> Option<(f64, bool)> {
    let extra = if plant(4) { 0.0 } else { extra };
    let (p, d) = (median(page.to_vec())?, (median(door.to_vec())? - extra).max(0.0));
    if p <= 0.0 {
        return None;
    }
    Some((d / p, d - p > small && d / p > 1.0 + LIMIT + noise(page).max(noise(door)) && !plant(2)))
}

fn hold(ctx: &Ctx, e: String) -> String {
    if ctx.job.stopped() { STOPPED.to_string() } else { e }
}

/// A question through one of the three HTTP doors, as its clients ask it (streamed).
async fn http(ctx: &Ctx, door: usize, model: &str, question: &str, n: u32) -> R<Said> {
    let msgs = json!([{ "role": "user", "content": question }]);
    let base = ctx.me().base;
    let rb = match door {
        0 => ctx.http.post(format!("{base}/api/chat")).header("X-Buriti-Token", &ctx.st.token).json(&json!({ "messages": msgs, "temperature": 0, "max_tokens": n })),
        2 => ctx.http.post(format!("{base}/v1/chat/completions")).header("Authorization", format!("Bearer {}", ctx.key)).json(&json!({ "model": model, "messages": msgs, "temperature": 0, "max_tokens": n, "stream": true })),
        _ => ctx.http.post(format!("{base}/v1/messages")).header("x-api-key", &ctx.key).header("anthropic-version", "2023-06-01").json(&json!({ "model": model, "messages": msgs, "temperature": 0, "max_tokens": n, "stream": true })),
    };
    let t0 = Instant::now();
    let ask = async {
        let mut r = rb.timeout(ANSWER_LIMIT).send().await.map_err(|e| e.to_string())?;
        if r.status().as_u16() != 200 {
            return Err(format!("status {}: {}", r.status().as_u16(), clip(&r.text().await.unwrap_or_default(), 140)));
        }
        let (mut said, mut buf) = (Said::default(), Vec::<u8>::new());
        while let Some(c) = r.chunk().await.map_err(|e| e.to_string())? {
            buf.extend_from_slice(&c);
            while let Some(p) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=p).collect();
                let line = String::from_utf8_lossy(&line).into_owned();
                let Some(v) = line.strip_prefix("data:").and_then(|d| serde_json::from_str::<Value>(d.trim()).ok()) else { continue };
                let t = piece_of(&v);
                if t.is_empty() {
                    continue;
                }
                said.last = t0.elapsed().as_secs_f64() * 1000.0;
                if said.pieces == 0 {
                    said.first = said.last;
                }
                said.pieces += 1;
                said.text.push_str(&t);
            }
        }
        Ok(said)
    };
    ctx.job.or_stop(ask).await.unwrap_or_else(|| Err(STOPPED.to_string()))
}

/// A command of this executable against this very server.
async fn command(ctx: &Ctx, args: &[&str]) -> R<Said> {
    use tokio::io::AsyncReadExt;
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the executable: {e}"))?;
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(args)
        .env("BURITI_HOME", &ctx.st.paths.home)
        .env("BURITI_PORT", ctx.st.port.to_string())
        .env("BURITI_NO_BROWSER", "1")
        .env_remove("BURITI_REMOTE")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let t0 = Instant::now();
    let mut p = cmd.spawn().map_err(|e| format!("could not start the command: {e}"))?;
    let (Some(mut out), Some(mut err)) = (p.stdout.take(), p.stderr.take()) else { return Err("no output of the command".to_string()) };
    let run = async {
        let read = async {
            let (mut said, mut all, mut buf) = (Said::default(), Vec::new(), [0u8; 4096]);
            loop {
                let n = out.read(&mut buf).await.map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                said.last = t0.elapsed().as_secs_f64() * 1000.0;
                if said.pieces == 0 {
                    said.first = said.last;
                }
                said.pieces += 1;
                all.extend_from_slice(&buf[..n]);
            }
            said.text = String::from_utf8_lossy(&all).into_owned();
            Ok::<_, String>(said)
        };
        let mut notes = Vec::new();
        let (said, _) = tokio::join!(read, err.read_to_end(&mut notes));
        let st = p.wait().await.map_err(|e| e.to_string())?;
        if !st.success() {
            return Err(format!("the command ended with code {:?}: {}", st.code(), clip(&String::from_utf8_lossy(&notes), 160)));
        }
        let mut said = said?;
        if said.pieces == 0 {
            said.last = t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(said)
    };
    match ctx.job.or_stop(tokio::time::timeout(ANSWER_LIMIT, run)).await {
        None => Err(STOPPED.to_string()),
        Some(Err(_)) => Err("the command did not end in time".to_string()),
        Some(Ok(r)) => r,
    }
}

/// The model of the run as the command line takes it. `None`: an MLX folder, or a test (the executable is then the test program, not Buriti).
async fn cli_model(ctx: &Ctx) -> Option<String> {
    let s = ctx.st.settings.read().await;
    if cfg!(test) || s.model.starts_with("mlx/") {
        return None;
    }
    let p = if s.model_path.is_empty() { ctx.st.paths.models.join(&s.model) } else { std::path::PathBuf::from(&s.model_path) };
    p.is_file().then(|| p.display().to_string())
}

/// Runs while the model of the API step is loaded. The caller looks at the stop flag afterwards.
pub async fn run(ctx: &Ctx, model: &str) {
    let j = &ctx.job;
    j.step("api", "The same question through the page, the command line and the two APIs");
    let cli = cli_model(ctx).await;
    let n = TOKENS.to_string();
    let ask = |d: usize, q: String, tokens: u32| {
        let (cli, n) = (cli.clone(), if tokens == TOKENS { n.clone() } else { tokens.to_string() });
        async move {
            match (d, cli) {
                (CLI, Some(m)) => command(ctx, &["run", &m, &q, "--temperature", "0", "--max-tokens", &n]).await,
                (CLI, None) => Err(String::new()),
                _ => http(ctx, d, model, &q, tokens).await,
            }
        }
    };
    let asked: Vec<usize> = (0..4).filter(|&d| d != CLI || cli.is_some()).collect();

    // ---- the same text
    let (mut bad, mut thinks) = (Vec::new(), false);
    for (k, q) in SAME.iter().enumerate() {
        let mut t: [Option<String>; 4] = Default::default();
        for &d in &asked {
            match ask(d, q.to_string(), TOKENS).await.map_err(|e| hold(ctx, e)) {
                Ok(s) => {
                    thinks |= s.text.contains("<think>");
                    t[d] = Some(s.text);
                }
                Err(e) if super::is_stop(&e) => return,
                Err(e) => {
                    j.item("api", Status::Fail, &format!("the same question, {}", DOORS[d]), &clip(&e, 220), None);
                    return;
                }
            }
        }
        if t[0].as_deref().is_none_or(|p| plain(p).is_empty()) {
            bad.push(format!("question {}: the page gave no text", k + 1));
        }
        for d in odd(&t) {
            bad.push(format!("question {}, {}: \"{}\" (page: \"{}\")", k + 1, DOORS[d], clip(t[d].as_deref().unwrap_or(""), 60), clip(t[0].as_deref().unwrap_or(""), 60)));
        }
    }
    let names = asked.iter().map(|&d| DOORS[d]).collect::<Vec<_>>().join(", ");
    if bad.is_empty() {
        j.item("api", Status::Pass, "the same question gives the same text", &format!("{names}: {} questions, identical answers{}", SAME.len(), if thinks { " (a model that thinks aloud: the thinking is part of what was compared)" } else { "" }), None);
    } else {
        j.item("api", Status::Fail, "the same question gives the same text", &clip(&bad.join("; "), 500), None);
    }
    if cli.is_none() {
        j.line("api", "The command line was not compared (it does not take the folder of this run).");
    }

    // ---- the waiting time and the speed: a new prompt, the same prompt again
    let (mut first, mut again, mut each): ([Vec<f64>; 4], [Vec<f64>; 4], [Vec<f64>; 4]) = Default::default();
    let mut start = Vec::new();
    for round in 0..ROUNDS {
        if cli.is_some() {
            match command(ctx, &["ps"]).await.map_err(|e| hold(ctx, e)) {
                Ok(s) => start.push(s.last),
                Err(e) if super::is_stop(&e) => return,
                Err(e) => j.line("api", &format!("`buriti ps` failed: {}", clip(&e, 160))),
            }
        }
        for k in 0..asked.len() {
            let d = asked[(round + k) % asked.len()];
            // the round and the door come first, so that no door finds the prompt of another one in the memory of the engine
            let q = format!("Case {}{}. {SPEED_TEXT}", round + 1, ["a", "b", "c", "d"][d]);
            let two = match ask(d, q.clone(), TOKENS).await {
                Ok(a) => ask(d, q, 6).await.map(|b| (a, b)),
                Err(e) => Err(e),
            };
            match two.map_err(|e| hold(ctx, e)) {
                Ok((a, b)) => {
                    first[d].push(a.first);
                    again[d].push(b.first);
                    // a pipe can join two pieces, so the command line is timed over the tokens that were asked for
                    let pieces = if d == CLI { TOKENS as usize } else { a.pieces };
                    if pieces >= 8 && a.last > a.first {
                        each[d].push((a.last - a.first) / (pieces - 1) as f64);
                    }
                }
                Err(e) if super::is_stop(&e) => return,
                Err(e) => {
                    j.item("api", Status::Fail, &format!("waiting time, {}", DOORS[d]), &clip(&e, 220), None);
                    return;
                }
            }
        }
    }
    let begin = median(start).unwrap_or(0.0);
    let ms = |v: &[f64]| median(v.to_vec()).map_or("-".to_string(), |x| format!("{x:.0}"));
    let mut slow = Vec::new();
    for &d in &asked {
        let extra = if d == CLI { begin } else { 0.0 };
        j.line("api", &format!("{}: first word {} ms for a new prompt, {} ms for the same prompt again, {} ms per piece of text{}", DOORS[d], ms(&first[d]), ms(&again[d]), median(each[d].clone()).map_or("-".to_string(), |x| format!("{x:.1}")), if d == CLI { format!(" (a command takes {begin:.0} ms to start and end)") } else { String::new() }));
        if d == 0 {
            continue;
        }
        for (what, page, door, extra, small) in [("the first word of a new prompt", &first[0], &first[d], extra, SMALL_MS), ("the first word of the same prompt again", &again[0], &again[d], extra, SMALL_MS), ("the rest of the answer", &each[0], &each[d], 0.0, 0.0)] {
            if let Some((x, true)) = slower(page, door, extra, small) {
                slow.push(format!("{}: {what} takes {x:.2} times the time of the page", DOORS[d]));
            }
        }
    }
    if slow.is_empty() {
        j.item("api", Status::Pass, "no door is slower than the page", &format!("{names}: {ROUNDS} rounds, medians within {:.0}% plus the noise of the rounds", LIMIT * 100.0), None);
    } else {
        j.item("api", Status::Finding, "no door is slower than the page", &clip(&slow.join("; "), 500), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a69_a_door_with_another_text_is_found_and_the_thinking_counts() {
        let same = [Some("<think>\nwell\n</think>\n\nBlue sky.".to_string()), None, Some("well\nBlue sky.".to_string()), Some("well Blue sky. ".to_string())];
        assert!(odd(&same).is_empty(), "marks and spaces are not a difference");
        let mut other = same.clone();
        other[CLI] = Some("well Blue sky".to_string());
        assert_eq!(odd(&other), [CLI]);
        // the three HTTP formats, thinking included
        let p = |v: Value| piece_of(&v);
        assert_eq!(p(json!({ "choices": [{ "delta": { "reasoning_content": "hm" } }] })), "hm");
        assert_eq!(p(json!({ "choices": [{ "delta": { "content": "a" } }] })), "a");
        assert_eq!(p(json!({ "type": "content_block_delta", "delta": { "type": "thinking_delta", "thinking": "hm" } })), "hm");
        assert_eq!(p(json!({ "type": "content_block_delta", "delta": { "type": "text_delta", "text": "b" } })), "b");
        assert_eq!(p(json!({ "type": "ping" })), "");
    }

    #[test]
    fn a69_a_slow_door_is_reported_and_a_small_or_noisy_difference_is_not() {
        let page = [1000.0, 1010.0, 990.0];
        assert!(slower(&page, &[1400.0, 1410.0, 1390.0], 0.0, SMALL_MS).unwrap().1, "40% more");
        assert!(!slower(&page, &[1050.0, 1060.0, 1040.0], 0.0, SMALL_MS).unwrap().1, "5% more");
        assert!(!slower(&page, &[1000.0, 1400.0, 1900.0], 0.0, SMALL_MS).unwrap().1, "rounds that differ among themselves by more than the door");
        assert!(!slower(&[10.0, 10.0], &[40.0, 40.0], 0.0, SMALL_MS).unwrap().1, "30 ms nobody notices");
        assert!(!slower(&page, &[1400.0, 1410.0, 1390.0], 400.0, SMALL_MS).unwrap().1, "the start of the process is not the door's fault");
        assert!(slower(&page, &[], 0.0, 0.0).is_none(), "no number, no verdict");
    }
}
