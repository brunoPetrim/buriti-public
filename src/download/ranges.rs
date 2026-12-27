//! The body of a big download, over several connections (A68, item 9 of the speed work).
//!
//! Many servers limit the speed of ONE connection. `Body` hands out the bytes of a file IN ORDER, exactly like the stream of one answer, so the
//! callers (`fetch_max`, `fetch_resume`) go on hashing, writing, checking the size and resuming as before; only where the bytes come from changes:
//!
//! 1. the first answer is read alone for `probe` bytes, which also measures the speed;
//! 2. when the server says it accepts ranges, enough is left and the connection is not slow, the rest is asked in pieces of `piece` bytes, `conns`
//!    at a time, and given to the caller in the order of the file;
//!    after `trial` bytes the two speeds are compared: when the pieces are not at least 15% faster (the line of the house is full already: that is
//!    what was measured on the development connection, 9.5 MB/s with one and 6.3 to 7.6 with four), the rest comes over one connection again;
//! 3. the first answer stays open until the first piece came right: a server that announces ranges and does not serve them is read as before.
//!
//! On a slow connection the pieces are not used: the caller only has on disk what came in order, and a cut would lose the pieces still in memory.
//! `BURITI_DOWNLOAD_CONNS` (environment only, 1 to 8) changes the number; 1 is the old way. Memory: at most `conns * piece` bytes (32 MB).

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use futures_util::{Stream, StreamExt};

type Chunks = Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    pub conns: usize,
    pub piece: u64,
    /// bytes read from the first answer before deciding
    pub probe: u64,
    /// bytes per second of the first answer below which the pieces are not used
    pub min_rate: f64,
    /// bytes read in pieces before the speeds are compared
    pub trial: u64,
    /// how many times faster the pieces must be to go on with them
    pub gain: f64,
}

impl Plan {
    pub fn from_env() -> Plan {
        let conns = std::env::var("BURITI_DOWNLOAD_CONNS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4).clamp(1, 8);
        Plan { conns, piece: 8 << 20, probe: 8 << 20, min_rate: 500_000.0, trial: 64 << 20, gain: 1.15 }
    }
}

/// A piece on its way; dropping it stops it.
struct Piece(tokio::task::JoinHandle<Result<Vec<Bytes>, String>>);
impl Drop for Piece {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(crate) struct Body {
    plan: Plan,
    client: reqwest::Client,
    /// the address asked for, and the one it led to (a signed address of the storage: no need to be redirected for every piece)
    url: String,
    direct: String,
    first: Option<Chunks>,
    /// where the next byte for the caller is, and where the file ends (0 = not known)
    at: u64,
    end: u64,
    ranges: bool,
    began: Instant,
    from: u64,
    /// decided already: with pieces or not
    decided: bool,
    queue: VecDeque<Piece>,
    next_piece: u64,
    /// the speed of the first answer; where and when the pieces began; the comparison is still to be made
    alone: f64,
    trial: Option<(u64, Instant)>,
    more: bool,
    half: Option<(u64, Instant)>,
    ready: VecDeque<Bytes>,
    ahead: Arc<AtomicU64>,
}

impl Body {
    /// `resp`: the answer that starts at byte `start` of a file of `end` bytes (0 = not known).
    pub fn new(plan: Plan, client: reqwest::Client, url: &str, resp: reqwest::Response, start: u64, end: u64) -> Body {
        let ranges = resp.status().as_u16() == 206
            || resp.headers().get("accept-ranges").and_then(|v| v.to_str().ok()).is_some_and(|v| v.trim().eq_ignore_ascii_case("bytes"));
        // the length must agree with what is expected: a different one is for the caller to refuse, over one connection
        let agrees = resp.content_length().is_some_and(|l| start + l == end);
        Body {
            plan,
            client,
            url: url.to_string(),
            direct: resp.url().to_string(),
            first: Some(Box::pin(resp.bytes_stream())),
            at: start,
            end,
            ranges: ranges && agrees,
            began: Instant::now(),
            from: start,
            decided: false,
            queue: VecDeque::new(),
            next_piece: 0,
            alone: 0.0,
            trial: None,
            more: true,
            half: None,
            ready: VecDeque::new(),
            ahead: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Bytes that arrived but were not handed out yet (for the progress bar).
    pub fn ahead(&self) -> u64 {
        self.ahead.load(Ordering::Relaxed)
    }

    /// The next bytes of the file, in order; `None` at the end. An error is already the coded message.
    pub async fn next(&mut self) -> Option<Result<Bytes, String>> {
        loop {
            if let Some(b) = self.ready.pop_front() {
                self.ahead.fetch_sub(b.len() as u64, Ordering::Relaxed);
                self.at += b.len() as u64;
                return Some(Ok(b));
            }
            if self.half.is_none() && self.at - self.from >= self.plan.probe / 2 {
                self.half = Some((self.at, Instant::now())); // the start of a connection is slow: it is measured from here
            }
            if !self.decided && self.at - self.from >= self.plan.probe {
                self.decided = true;
                let (a, t) = self.half.filter(|h| h.0 < self.at).unwrap_or((self.from, self.began));
                let rate = (self.at - a) as f64 / t.elapsed().as_secs_f64().max(1e-6);
                if self.ranges && self.plan.conns > 1 && self.end > self.at + 2 * self.plan.piece && rate >= self.plan.min_rate {
                    self.next_piece = self.at;
                    self.alone = rate;
                    self.trial = Some((self.at, Instant::now()));
                    self.fill();
                }
            }
            if let Some((a, t)) = self.trial.filter(|t| self.at >= t.0 + self.plan.trial) {
                self.trial = None;
                self.more = (self.at - a) as f64 / t.elapsed().as_secs_f64().max(1e-6) >= self.alone * self.plan.gain;
            }
            if self.queue.is_empty() && self.first.is_none() && self.at < self.end {
                if let Err(e) = self.one_again().await {
                    return Some(Err(e));
                }
            }
            let Some(piece) = self.queue.front_mut() else {
                return self.from_first().await;
            };
            let got = match (&mut piece.0).await {
                Ok(r) => r,
                Err(e) => Err(e.to_string()),
            };
            self.queue.pop_front();
            match got {
                Ok(chunks) => {
                    self.first = None;
                    self.ready.extend(chunks);
                    if plant(1) && self.queue.len() > 1 {
                        self.queue.swap(0, 1);
                    }
                    self.fill();
                }
                Err(_) if self.first.is_some() => {
                    // the very first piece failed: go on with the answer that is still open
                    self.queue.clear();
                    self.next_piece = self.end;
                    self.trial = None;
                    self.ahead = Arc::default(); // the stopped pieces may still count into the old one
                }
                Err(e) => {
                    self.queue.clear();
                    return Some(Err(e));
                }
            }
        }
    }

    async fn from_first(&mut self) -> Option<Result<Bytes, String>> {
        let s = self.first.as_mut()?;
        // no chunk in STALL_SECS is a stalled connection
        match crate::netfail::within(&self.url, s.next()).await {
            Ok(None) => None,
            Ok(Some(Ok(b))) => {
                self.at += b.len() as u64;
                Some(Ok(b))
            }
            Ok(Some(Err(e))) => Some(Err(crate::netfail::from_stream(&self.url, &e.without_url()))),
            Err(e) => Some(Err(e)),
        }
    }

    /// The rest of the file over one connection.
    async fn one_again(&mut self) -> Result<(), String> {
        let req = self.client.get(&self.direct).header("Range", format!("bytes={}-", self.at + plant(4) as u64));
        let resp = crate::netfail::within(&self.url, req.send()).await?.map_err(|e| crate::netfail::from_reqwest(&self.url, &e))?;
        let resp = crate::netfail::screen(&self.url, resp)?;
        let status = resp.status().as_u16();
        if (status != 206 || super::parts::content_range_start(&resp) != Some(self.at)) && !plant(4) {
            return Err(refused(status));
        }
        self.first = Some(Box::pin(resp.bytes_stream()));
        Ok(())
    }

    /// Keeps `conns` pieces on their way.
    fn fill(&mut self) {
        while self.more && self.queue.len() < self.plan.conns && self.next_piece < self.end {
            let (a, b) = (self.next_piece, (self.next_piece + self.plan.piece).min(self.end));
            self.next_piece = b;
            let (client, url, direct, ahead) = (self.client.clone(), self.url.clone(), self.direct.clone(), self.ahead.clone());
            self.queue.push_back(Piece(tokio::spawn(async move { piece(client, url, direct, a, b, ahead).await })));
        }
    }
}

/// Bytes `a..b` of the file: three tries. The first one goes to the address the file was found at, the others ask for it again (a signed address
/// expires).
async fn piece(client: reqwest::Client, url: String, direct: String, a: u64, b: u64, ahead: Arc<AtomicU64>) -> Result<Vec<Bytes>, String> {
    let mut last = String::new();
    for attempt in 0..3u64 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(if cfg!(test) { 5 } else { 500 } * attempt * attempt)).await;
        }
        let mut got = 0u64;
        match one_try(&client, if attempt == 0 { &direct } else { &url }, &url, a, b, &ahead, &mut got).await {
            Ok(v) => return Ok(v),
            Err(e) => last = e,
        }
        ahead.fetch_sub(got, Ordering::Relaxed);
        if plant(3) {
            break;
        }
    }
    Err(last)
}

fn refused(status: u16) -> String {
    crate::errcode::coded("err_server_error", &[&status.to_string()], format!("the server answered with an error: {status} to a part of the file"))
}

async fn one_try(client: &reqwest::Client, at: &str, url: &str, a: u64, b: u64, ahead: &AtomicU64, got: &mut u64) -> Result<Vec<Bytes>, String> {
    let req = client.get(at).header("Range", format!("bytes={a}-{}", b - 1));
    let resp = crate::netfail::within(url, req.send()).await?.map_err(|e| crate::netfail::from_reqwest(url, &e))?;
    let resp = crate::netfail::screen(url, resp)?;
    let status = resp.status().as_u16();
    if (status != 206 || super::parts::content_range_start(&resp) != Some(a)) && !plant(2) {
        return Err(refused(status));
    }
    let short = || crate::errcode::coded("err_network", &["incomplete part"], "network failure: incomplete part");
    let mut stream = resp.bytes_stream();
    let mut out = Vec::new();
    while let Some(c) = crate::netfail::within(url, stream.next()).await? {
        let c = c.map_err(|e| crate::netfail::from_stream(url, &e.without_url()))?;
        if *got + c.len() as u64 > b - a {
            return Err(short());
        }
        *got += c.len() as u64;
        ahead.fetch_add(c.len() as u64, Ordering::Relaxed);
        out.push(c);
    }
    if *got != b - a {
        return Err(short());
    }
    Ok(out)
}

/// Test hook `BURITI_PLANT_A68_RANGES`: 1 = two pieces change places, 2 = an answer that is not the asked range is taken, 3 = a cut piece is not
/// asked again, 4 = the rest over one connection starts one byte late.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A68_RANGES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::{io::AsyncReadExt, io::AsyncWriteExt, net::TcpListener};

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Kind {
        Good,
        /// says it serves ranges and answers 200 with the whole file
        Lies,
        /// says nothing about ranges
        Silent,
        /// cuts the first try of every piece
        Cuts,
        /// refuses every piece after the second one
        Dies,
    }

    fn data(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i as u32).wrapping_mul(2654435761).to_be_bytes()[1]).collect()
    }

    /// Serves `body`; the list gets the first byte of every range asked for ("whole" is `u64::MAX`).
    async fn server(kind: Kind, body: Arc<Vec<u8>>) -> (String, Arc<Mutex<Vec<u64>>>) {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://127.0.0.1:{}/f", l.local_addr().unwrap().port());
        let log: Arc<Mutex<Vec<u64>>> = Default::default();
        let seen = log.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = l.accept().await else { return };
                let (body, log) = (body.clone(), log.clone());
                tokio::spawn(async move {
                    let mut req = Vec::new();
                    let mut buf = [0u8; 2048];
                    while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                        match s.read(&mut buf).await {
                            Ok(n) if n > 0 => req.extend_from_slice(&buf[..n]),
                            _ => return,
                        }
                    }
                    let text = String::from_utf8_lossy(&req).to_lowercase();
                    let range = text.split("range: bytes=").nth(1).map(|r| {
                        let (a, b) = r.split("\r\n").next().unwrap().split_once('-').unwrap();
                        (a.parse::<usize>().unwrap(), b.parse::<usize>().map_or(body.len(), |b| b + 1))
                    });
                    let first_time = {
                        let mut g = log.lock().unwrap();
                        let a = range.map_or(u64::MAX, |r| r.0 as u64);
                        let new = !g.contains(&a);
                        g.push(a);
                        new
                    };
                    let accept = if kind == Kind::Silent { "" } else { "Accept-Ranges: bytes\r\n" };
                    let (head, part) = match range {
                        Some(_) if kind == Kind::Dies && log.lock().unwrap().len() > 3 => ("HTTP/1.1 503 Busy\r\n".to_string(), &body[..0]),
                        Some((a, b)) if kind != Kind::Lies => (format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{}/{}\r\n", b - 1, body.len()), &body[a..b]),
                        _ => ("HTTP/1.1 200 OK\r\n".to_string(), &body[..]),
                    };
                    let head = format!("{head}{accept}Content-Length: {}\r\nConnection: close\r\n\r\n", part.len());
                    let _ = s.write_all(head.as_bytes()).await;
                    let cut = kind == Kind::Cuts && range.is_some() && first_time;
                    let _ = s.write_all(if cut { &part[..part.len() / 2] } else { part }).await;
                    let _ = s.shutdown().await;
                });
            }
        });
        (url, seen)
    }

    const PLAN: Plan = Plan { conns: 3, piece: 20_000, probe: 50_000, min_rate: 0.0, trial: u64::MAX / 2, gain: 0.0 };

    async fn read(plan: Plan, url: &str, end: u64) -> (Vec<u8>, Option<String>) {
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = c.get(url).send().await.unwrap();
        let mut b = Body::new(plan, c, url, resp, 0, end);
        let mut out = Vec::new();
        while let Some(r) = b.next().await {
            match r {
                Ok(c) => out.extend_from_slice(&c),
                Err(e) => return (out, Some(e)),
            }
        }
        assert_eq!(b.ahead(), 0, "nothing is left over");
        (out, None)
    }

    #[tokio::test]
    async fn the_pieces_come_in_the_order_of_the_file() {
        let want = Arc::new(data(1_234_567));
        for kind in [Kind::Good, Kind::Cuts, Kind::Lies, Kind::Silent] {
            let (url, log) = server(kind, want.clone()).await;
            let (got, err) = read(PLAN, &url, want.len() as u64).await;
            assert!(err.is_none(), "{kind:?}: {err:?}");
            assert!(got == *want, "{kind:?}: {} bytes, first difference at {:?}", got.len(), got.iter().zip(want.iter()).position(|(a, b)| a != b));
            let asked = log.lock().unwrap().iter().filter(|a| **a != u64::MAX).count();
            match kind {
                Kind::Good | Kind::Cuts => assert!(asked > 50, "the rest came in pieces: {asked}"),
                Kind::Silent => assert_eq!(asked, 0),
                _ => assert!(asked > 0),
            }
        }
    }

    #[tokio::test]
    async fn pieces_that_are_not_faster_give_way_to_one_connection() {
        let want = Arc::new(data(1_000_000));
        let (url, log) = server(Kind::Good, want.clone()).await;
        let (got, err) = read(Plan { trial: 100_000, gain: 1e15, ..PLAN }, &url, want.len() as u64).await;
        assert!(err.is_none(), "{err:?}");
        assert!(got == *want, "{} bytes", got.len());
        let n = log.lock().unwrap().len();
        assert!((7..=12).contains(&n), "the first answer, the pieces of the trial and one for the rest: {n}");
    }

    #[tokio::test]
    async fn one_connection_when_asked_small_slow_or_of_another_size() {
        let want = Arc::new(data(400_000));
        let n = want.len() as u64;
        for (what, plan, end) in [
            ("one connection", Plan { conns: 1, ..PLAN }, n),
            ("small", Plan { piece: 200_000, ..PLAN }, n),
            ("slow", Plan { min_rate: 1e15, ..PLAN }, n),
            ("size not known", PLAN, 0),
            ("another size", PLAN, n - 7),
        ] {
            let (url, log) = server(Kind::Good, want.clone()).await;
            let (got, err) = read(plan, &url, end).await;
            assert!(err.is_none() && got == *want, "{what}");
            assert_eq!(*log.lock().unwrap(), vec![u64::MAX], "{what}: one request, no pieces");
        }
    }

    #[tokio::test]
    async fn a_server_that_stops_serving_gives_an_error_after_the_good_bytes() {
        let want = Arc::new(data(400_000));
        let (url, _) = server(Kind::Dies, want.clone()).await;
        let (got, err) = read(Plan { conns: 1 + 1, ..PLAN }, &url, want.len() as u64).await;
        assert_eq!(crate::errcode::code_of(&err.expect("an error")).as_deref(), Some("err_server_error"));
        assert!(got.len() < want.len() && got[..] == want[..got.len()], "what came is the start of the file, so a next try can continue");
    }

    /// The whole way through `fetch_max` with the real plan: hash, size and progress.
    #[tokio::test]
    async fn a_big_file_downloads_whole_and_with_its_hash() {
        use sha2::Digest;
        let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::netcfg::reset_for_test();
        let want = Arc::new(data(40 << 20));
        let sha = super::super::hex(&sha2::Sha256::digest(&want[..]));
        let (url, log) = server(Kind::Good, want.clone()).await;
        let dir = std::env::temp_dir().join(format!("buriti-a68rng-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let part = dir.join("m.part");
        let d = super::super::Downloads::new();
        let cancel = d.begin("m", "model", 0).unwrap();
        d.fetch_max("m", &url, &part, &sha, &cancel, 0, 0, want.len() as u64).await.unwrap();
        assert!(std::fs::read(&part).unwrap() == *want);
        assert_eq!(d.list()[0].done, want.len() as u64);
        assert_eq!(log.lock().unwrap().len(), 1 + 4, "the first answer and four pieces of 8 MB");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
