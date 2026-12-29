//! How many expensive requests run at the same time (NET-09). Reading a PDF, a spreadsheet or the header of a large model costs a whole core
//! and sometimes a child process, so those routes pass through two lanes: one for the owner of this computer and a narrower one for paired devices
//! of the network. The lanes never lend slots to each other, so a device of the network cannot keep the owner waiting.
//!
//! - A request beyond the slots waits in a short queue; beyond the queue it gets 503 at once (`err_busy_heavy`).
//! - The body of such a request must arrive within a time limit, counted from the moment it has a slot (`err_upload_slow`, 408).
//! - The work of a parser goes on after its client hangs up (it runs outside the async tasks), so the slot is kept until the work ends.
//!
//! Test-only planted defects (`BURITI_PLANT_A63_SEC=<n>`, see `hardening::plant_a63`): 1 no slot is asked for, 2 the network uses the lane of the
//! owner, 3 the queue has no end, 4 no time limit for the body, 5 the slot is free again when the client hangs up.

use crate::errcode::coded;
use crate::hardening::plant_a63;
use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// How a listed route is treated.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// a parser or a planner: both lanes, and it runs to its end even when the client is gone
    Work,
    /// it stops by itself when the client is gone and has a queue of its own for the owner: only requests of the network take a slot
    NetworkOnly,
}

/// The expensive routes, without `/api`. Long jobs (quantize, training, picture and video generation) are not here: each of them already
/// refuses a second job.
const HEAVY: &[(&str, Kind)] = &[
    ("/attach/pdf", Kind::Work),
    ("/attach/pdf-page", Kind::Work),
    ("/attach/docx", Kind::Work),
    ("/sheets/open", Kind::Work),
    ("/search/inspect", Kind::Work),
    ("/search/read", Kind::Work),
    ("/quantize/estimates", Kind::Work),
    ("/quantize/errplan", Kind::Work),
    ("/convert/estimates", Kind::Work),
    ("/mlx/inspect", Kind::Work),
    ("/st/inspect", Kind::Work),
    ("/lora/data/preview", Kind::Work),
    ("/interp/run", Kind::Work),
    ("/transcribe", Kind::NetworkOnly),
];

fn kind_of(path: &str) -> Option<Kind> {
    let p = path.strip_prefix("/api").unwrap_or(path);
    let p = p.trim_end_matches('/');
    HEAVY.iter().find(|(h, _)| *h == p).map(|(_, k)| *k)
}

struct Lane {
    slots: Arc<Semaphore>,
    waiting: AtomicUsize,
    /// how many may wait
    queue: usize,
    /// how long the body may take once the request has its slot
    body: Duration,
}

impl Lane {
    fn new(slots: usize, queue: usize, body: Duration) -> Self {
        Lane { slots: Arc::new(Semaphore::new(slots)), waiting: AtomicUsize::new(0), queue, body }
    }

    /// A slot, or `None` when the queue is full or the wait was too long.
    async fn enter(&self, wait: Duration) -> Option<OwnedSemaphorePermit> {
        if let Ok(p) = self.slots.clone().try_acquire_owned() {
            return Some(p);
        }
        /// Counts one waiting request; a client that hangs up while it waits leaves the queue too.
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let before = self.waiting.fetch_add(1, Ordering::SeqCst);
        let _w = Waiting(&self.waiting);
        if before >= self.queue && !plant_a63(3) {
            return None;
        }
        tokio::time::timeout(wait, self.slots.clone().acquire_owned()).await.ok()?.ok()
    }
}

pub struct Lanes {
    owner: Lane,
    network: Lane,
    wait: Duration,
}

/// The lanes of this process (every listener shares them).
pub fn shared() -> Arc<Lanes> {
    static ALL: OnceLock<Arc<Lanes>> = OnceLock::new();
    ALL.get_or_init(|| {
        Arc::new(Lanes {
            owner: Lane::new(2, 32, Duration::from_secs(300)),
            network: Lane::new(1, 4, Duration::from_secs(60)),
            wait: Duration::from_secs(180),
        })
    })
    .clone()
}

/// A slot of the same lanes for a parser that runs inside another route (a file cited in a `/v1` request, `v1_files.rs`); `None` = busy.
pub async fn slot(network: bool) -> Option<OwnedSemaphorePermit> {
    let all = shared();
    let lane = if network { &all.network } else { &all.owner };
    lane.enter(all.wait).await
}

fn busy() -> Response {
    (StatusCode::SERVICE_UNAVAILABLE, coded("err_busy_heavy", &[], "Buriti is busy reading other files. Try again in a moment.")).into_response()
}

/// The same body, that ends with an error when it is not complete `limit` after now. `late` says that it happened.
fn with_deadline(body: Body, limit: Duration, late: Arc<AtomicBool>) -> Body {
    let end = tokio::time::Instant::now() + limit;
    let s = futures_util::stream::unfold(Some(body.into_data_stream()), move |st| {
        let late = late.clone();
        async move {
            let mut st = st?;
            match tokio::time::timeout_at(end, st.next()).await {
                Ok(Some(Ok(b))) => Some((Ok::<Bytes, std::io::Error>(b), Some(st))),
                Ok(Some(Err(e))) => Some((Err(std::io::Error::other(e.to_string())), None)),
                Ok(None) => None,
                Err(_) => {
                    late.store(true, Ordering::SeqCst);
                    Some((Err(std::io::Error::other("the upload took too long")), None))
                }
            }
        }
    });
    Body::from_stream(s)
}

/// The middleware of the `/api` routes (inside the session check, so only requests that may run are counted).
pub async fn layer(State(lanes): State<Arc<Lanes>>, req: Request, next: Next) -> Response {
    let Some(kind) = kind_of(req.uri().path()) else { return next.run(req).await };
    let network = crate::lan::from_network(req.headers());
    if kind == Kind::NetworkOnly && !network {
        return next.run(req).await;
    }
    if plant_a63(1) {
        return next.run(req).await; // planted: no slot is asked for
    }
    let lane = if network && !plant_a63(2) { &lanes.network } else { &lanes.owner };
    let Some(permit) = lane.enter(lanes.wait).await else { return busy() };
    let late = Arc::new(AtomicBool::new(false));
    let (parts, body) = req.into_parts();
    let body = if plant_a63(4) { body } else { with_deadline(body, lane.body, late.clone()) };
    let req = Request::from_parts(parts, body);
    let resp = if kind == Kind::NetworkOnly || plant_a63(5) {
        let r = next.run(req).await;
        drop(permit);
        r
    } else {
        // a task of its own: when the client hangs up the parser is still running, and so is its slot
        let work = crate::runlog::scoped(async move {
            let r = next.run(req).await;
            drop(permit);
            r
        });
        match tokio::spawn(work).await {
            Ok(r) => r,
            Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal failure").into_response(),
        }
    };
    if late.load(Ordering::SeqCst) {
        return (StatusCode::REQUEST_TIMEOUT, coded("err_upload_slow", &[], "The file took too long to arrive. Try again.")).into_response();
    }
    resp
}

#[cfg(test)]
mod a63_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// What the pretend parser saw: how many of it run now, and the most at one time.
    #[derive(Default)]
    struct Seen {
        now: AtomicUsize,
        max: AtomicUsize,
    }

    /// A server with one heavy route whose work takes `work` outside the async tasks, like the real parsers.
    async fn serve(lanes: Lanes, work: Duration) -> (u16, Arc<Seen>) {
        let seen = Arc::new(Seen::default());
        let s = seen.clone();
        let app = axum::Router::new()
            .route(
                "/attach/pdf",
                axum::routing::post(move |body: Body| {
                    let s = s.clone();
                    async move {
                        if axum::body::to_bytes(body, 1 << 20).await.is_err() {
                            return (StatusCode::BAD_REQUEST, "bad body");
                        }
                        let _ = tokio::task::spawn_blocking(move || {
                            let n = s.now.fetch_add(1, Ordering::SeqCst) + 1;
                            s.max.fetch_max(n, Ordering::SeqCst);
                            std::thread::sleep(work);
                            s.now.fetch_sub(1, Ordering::SeqCst);
                        })
                        .await;
                        (StatusCode::OK, "ok")
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(Arc::new(lanes), layer));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move {
            let _ = axum::serve(l, app).await;
        });
        (port, seen)
    }

    fn lanes(owner: (usize, usize), network: (usize, usize), body: Duration) -> Lanes {
        Lanes { owner: Lane::new(owner.0, owner.1, body), network: Lane::new(network.0, network.1, body), wait: Duration::from_secs(20) }
    }

    async fn many(port: u16, n: usize, network: bool) -> Vec<u16> {
        let c = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut set = Vec::new();
        for _ in 0..n {
            let mut r = c.post(format!("http://127.0.0.1:{port}/attach/pdf")).body("x").timeout(Duration::from_secs(30));
            if network {
                r = r.header("x-buriti-remote", "1");
            }
            set.push(tokio::spawn(async move { r.send().await.map(|a| a.status().as_u16()).unwrap_or(0) }));
        }
        let mut out = Vec::new();
        for h in set {
            out.push(h.await.unwrap());
        }
        out.sort();
        out
    }

    #[test]
    fn a63_the_list_names_the_expensive_routes_only() {
        assert_eq!(kind_of("/api/attach/pdf"), Some(Kind::Work));
        assert_eq!(kind_of("/attach/docx"), Some(Kind::Work));
        assert_eq!(kind_of("/transcribe"), Some(Kind::NetworkOnly));
        for p in ["/chat", "/settings", "/attach", "/attach/pdf/x", "/api/chats", "/"] {
            assert_eq!(kind_of(p), None, "{p}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a63_only_two_run_at_a_time_and_the_rest_wait() {
        let (port, seen) = serve(lanes((2, 32), (1, 4), Duration::from_secs(10)), Duration::from_millis(150)).await;
        assert_eq!(many(port, 6, false).await, vec![200; 6], "the ones that wait are served later");
        assert!(seen.max.load(Ordering::SeqCst) <= 2, "{} ran together", seen.max.load(Ordering::SeqCst));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a63_the_network_has_one_slot_of_its_own() {
        let (port, seen) = serve(lanes((3, 32), (1, 8), Duration::from_secs(10)), Duration::from_millis(150)).await;
        assert_eq!(many(port, 4, true).await, vec![200; 4]);
        assert_eq!(seen.max.load(Ordering::SeqCst), 1, "requests of the network never run together");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a63_beyond_the_queue_the_answer_is_busy() {
        let (port, _) = serve(lanes((2, 32), (1, 1), Duration::from_secs(10)), Duration::from_millis(1500)).await;
        assert_eq!(many(port, 3, true).await, vec![200, 200, 503], "one runs, one waits, one is refused");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a63_a_body_that_never_ends_gives_its_slot_back() {
        let (port, _) = serve(lanes((1, 4), (1, 4), Duration::from_millis(300)), Duration::from_millis(1)).await;
        let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        c.write_all(b"POST /attach/pdf HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\nabc").await.unwrap();
        let mut buf = [0u8; 64];
        let n = tokio::time::timeout(Duration::from_secs(8), c.read(&mut buf)).await.expect("the server must answer by itself").unwrap();
        assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 408"), "{}", String::from_utf8_lossy(&buf[..n]));
        assert_eq!(many(port, 1, false).await, vec![200], "the slot is free again");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a63_hanging_up_does_not_free_the_slot_of_running_work() {
        let (port, seen) = serve(lanes((1, 4), (1, 4), Duration::from_secs(10)), Duration::from_millis(1500)).await;
        let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        c.write_all(b"POST /attach/pdf HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\n\r\na").await.unwrap();
        for _ in 0..100 {
            if seen.now.load(Ordering::SeqCst) == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(seen.now.load(Ordering::SeqCst), 1, "the first request must be running");
        drop(c);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(many(port, 1, false).await, vec![200]);
        assert_eq!(seen.max.load(Ordering::SeqCst), 1, "the second waits for the work that goes on");
    }
}
