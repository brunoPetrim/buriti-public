//! Connection limits for the HTTP servers (security review NET-09, round a54): a cap on open connections and timeouts for a client that
//! is slow or silent, without touching long answers.
//!
//! `axum::serve` has no timeouts, and `tower-http` is not a dependency, so the limits live one level below HTTP: `GuardedListener`
//! wraps the `TcpListener` and hands every accepted socket out as a `GuardedIo`.
//! - **Cap:** a connection holds a semaphore slot until its socket is dropped. When all slots are taken `accept` waits, and the next
//!   clients queue in the operating system's backlog (nobody is refused, nobody starves the others for longer than the timeouts below).
//! - **Silent client:** a socket that never sends a byte is closed after `first_byte_timeout` (a browser that opened a spare connection
//!   and never used it loses nothing).
//! - **Slow header (slowloris):** after the first byte the FIRST request must be complete (`\r\n\r\n`) within `header_timeout` in total, a
//!   trickle of bytes does not extend it.
//! - **Idle:** once the first request is complete a connection that neither reads nor writes for `idle_timeout` is closed. A running
//!   answer counts as activity (every chunk of a chat stream is a write). The default is one hour so that an image or a long
//!   generation that sends nothing for many minutes is not cut; it is a limit on dead connections, not on work.
//!
//! What this does NOT do: a slow BODY of a request is only covered by the idle timeout, the second and later requests of a keep-alive
//! connection have no header timer, and nothing here limits how many heavy jobs (PDF, quantize, ...) run at once (the readers already
//! take turns in `pdf::ONE_AT_A_TIME`).

use crate::hardening::plant_a54;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::{Instant, Sleep};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_connections: usize,
    /// a socket that sends nothing at all
    pub first_byte_timeout: Duration,
    /// from the first byte to the end of the first request header
    pub header_timeout: Duration,
    /// no read and no write, after the first request
    pub idle_timeout: Duration,
}

/// The loopback server (the page, the CLI, the editors).
pub const MAIN_LIMITS: Limits = Limits { max_connections: 512, first_byte_timeout: Duration::from_secs(300), header_timeout: Duration::from_secs(30), idle_timeout: Duration::from_secs(3600) };
/// One extra listener of the private network (phones, other computers): tighter.
pub const LAN_LIMITS: Limits = Limits { max_connections: 128, first_byte_timeout: Duration::from_secs(60), header_timeout: Duration::from_secs(30), idle_timeout: Duration::from_secs(3600) };

pub struct GuardedListener {
    inner: TcpListener,
    sem: Arc<Semaphore>,
    limits: Limits,
}

impl GuardedListener {
    pub fn new(inner: TcpListener, limits: Limits) -> Self {
        let slots = if plant_a54(2) { 1 << 20 } else { limits.max_connections.max(1) }; // planted: no cap
        GuardedListener { inner, sem: Arc::new(Semaphore::new(slots)), limits }
    }
}

impl axum::serve::Listener for GuardedListener {
    type Io = GuardedIo;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            // wait for a free slot BEFORE accepting: a full server leaves the new clients in the backlog of the system
            let permit = self.sem.clone().acquire_owned().await.expect("the semaphore is never closed");
            match self.inner.accept().await {
                Ok((stream, addr)) => {
                    if plant_a54(5) {
                        permit.forget(); // planted: a closed connection never gives its slot back
                        return (GuardedIo::new(stream, None, self.limits), addr);
                    }
                    return (GuardedIo::new(stream, Some(permit), self.limits), addr);
                }
                Err(e) => {
                    drop(permit);
                    if !matches!(e.kind(), io::ErrorKind::ConnectionRefused | io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset) {
                        eprintln!("[net] accept error: {e}");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        self.inner.local_addr()
    }
}

/// A socket with its slot and its timers.
pub struct GuardedIo {
    io: TcpStream,
    _permit: Option<OwnedSemaphorePermit>,
    sleep: Pin<Box<Sleep>>,
    /// has the first byte arrived?
    started: bool,
    /// has the first request header ended?
    headers_done: bool,
    /// the last four bytes seen while looking for the end of the header
    last4: u32,
    limits: Limits,
}

impl GuardedIo {
    fn new(io: TcpStream, permit: Option<OwnedSemaphorePermit>, limits: Limits) -> Self {
        let first = if plant_a54(1) { Duration::from_secs(86_400) } else { limits.first_byte_timeout };
        GuardedIo { io, _permit: permit, sleep: Box::pin(tokio::time::sleep(first)), started: false, headers_done: false, last4: 0, limits }
    }

    fn idle(&self) -> Duration {
        if plant_a54(4) {
            Duration::from_secs(86_400) // planted: idle connections live for a day
        } else {
            self.limits.idle_timeout
        }
    }

    fn rearm(&mut self, d: Duration) {
        self.sleep.as_mut().reset(Instant::now() + d);
    }

    /// Bytes were read: moves the timers along.
    fn saw(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if !self.started {
            self.started = true;
            let d = if plant_a54(1) { Duration::from_secs(86_400) } else { self.limits.header_timeout };
            self.rearm(d);
        }
        if !self.headers_done {
            if feed(&mut self.last4, bytes) && !plant_a54(3) {
                self.headers_done = true;
                let d = self.idle();
                self.rearm(d);
            }
        } else {
            let d = self.idle();
            self.rearm(d);
        }
    }

    fn timed_out() -> io::Error {
        io::Error::new(io::ErrorKind::TimedOut, "connection timed out")
    }
}

/// Looks for the end of an HTTP header (`\r\n\r\n`, or a bare `\n\n`) in a stream of reads; `last4` carries the last bytes between reads.
/// `true` when this chunk completes it.
fn feed(last4: &mut u32, bytes: &[u8]) -> bool {
    if plant_a54(6) {
        *last4 = 0; // planted: the scan forgets what came before this read
    }
    for &b in bytes {
        *last4 = (*last4 << 8) | b as u32;
        if *last4 == 0x0d0a_0d0a || (*last4 & 0xffff) == 0x0a0a {
            return true;
        }
    }
    false
}

impl AsyncRead for GuardedIo {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let before = buf.filled().len();
        match Pin::new(&mut this.io).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                let n = buf.filled().len();
                // copy of the new bytes: `saw` needs `&mut this` while `buf` is borrowed
                let new: Vec<u8> = buf.filled()[before..n].to_vec();
                this.saw(&new);
                Poll::Ready(Ok(()))
            }
            Poll::Ready(r) => Poll::Ready(r),
            Poll::Pending => {
                if this.sleep.as_mut().poll(cx).is_ready() {
                    Poll::Ready(Err(Self::timed_out()))
                } else {
                    Poll::Pending
                }
            }
        }
    }
}

impl AsyncWrite for GuardedIo {
    fn poll_write(self: Pin<&mut Self>, cx: &mut Context<'_>, data: &[u8]) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if this.sleep.is_elapsed() {
            return Poll::Ready(Err(Self::timed_out()));
        }
        match Pin::new(&mut this.io).poll_write(cx, data) {
            Poll::Ready(Ok(n)) => {
                if n > 0 && this.headers_done {
                    let d = this.idle();
                    this.rearm(d);
                }
                Poll::Ready(Ok(n))
            }
            Poll::Pending => {
                if this.sleep.as_mut().poll(cx).is_ready() {
                    Poll::Ready(Err(Self::timed_out()))
                } else {
                    Poll::Pending
                }
            }
            r => r,
        }
    }

    fn poll_write_vectored(self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[io::IoSlice<'_>]) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        if this.sleep.is_elapsed() {
            return Poll::Ready(Err(Self::timed_out()));
        }
        match Pin::new(&mut this.io).poll_write_vectored(cx, bufs) {
            Poll::Ready(Ok(n)) => {
                if n > 0 && this.headers_done {
                    let d = this.idle();
                    this.rearm(d);
                }
                Poll::Ready(Ok(n))
            }
            Poll::Pending => {
                if this.sleep.as_mut().poll(cx).is_ready() {
                    Poll::Ready(Err(Self::timed_out()))
                } else {
                    Poll::Pending
                }
            }
            r => r,
        }
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_flush(cx)
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().io).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn limits(max: usize, first: u64, header: u64, idle: u64) -> Limits {
        Limits { max_connections: max, first_byte_timeout: Duration::from_millis(first), header_timeout: Duration::from_millis(header), idle_timeout: Duration::from_millis(idle) }
    }

    /// A server behind the guard with `/` (a short answer) and `/stream` (six chunks, 150 ms apart: longer than every timer used here).
    async fn serve(l: Limits) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route("/", axum::routing::get(|| async { "ok" })).route(
            "/stream",
            axum::routing::get(|| async {
                let s = futures_util::stream::unfold(0u32, |i| async move {
                    if i >= 6 {
                        None
                    } else {
                        tokio::time::sleep(Duration::from_millis(150)).await;
                        Some((Ok::<_, std::convert::Infallible>(axum::body::Bytes::from_static(b"x")), i + 1))
                    }
                });
                axum::body::Body::from_stream(s)
            }),
        );
        tokio::spawn(async move {
            let _ = axum::serve(GuardedListener::new(listener, l), app).await;
        });
        addr
    }

    const CLOSE_REQ: &[u8] = b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";

    /// `true` when the future finishes within `ms`.
    async fn within<F: Future>(ms: u64, f: F) -> Option<F::Output> {
        tokio::time::timeout(Duration::from_millis(ms), f).await.ok()
    }

    #[test]
    fn the_end_of_the_header_is_found_across_reads() {
        let mut s = 0u32;
        assert!(!feed(&mut s, b"GET / HTTP/1.1\r\nHost: x\r\n"));
        assert!(feed(&mut s, b"\r\n"), "the blank line arrives in a second read");
        let mut s = 0u32;
        assert!(!feed(&mut s, b"GET / HTTP/1.1\r\nHost: x\r"));
        assert!(!feed(&mut s, b"\n\r"));
        assert!(feed(&mut s, b"\nbody"), "the four bytes are split over three reads");
        let mut s = 0u32;
        assert!(feed(&mut s, b"GET / HTTP/1.1\nHost: x\n\n"), "a bare line feed also ends it");
        let mut s = 0u32;
        assert!(!feed(&mut s, b"GET / HTT"));
    }

    #[tokio::test]
    async fn a_complete_request_is_answered() {
        let addr = serve(limits(8, 2000, 2000, 2000)).await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(CLOSE_REQ).await.unwrap();
        let mut out = Vec::new();
        let r = within(3000, c.read_to_end(&mut out)).await;
        assert!(r.is_some(), "the answer must arrive");
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.starts_with("HTTP/1.1 200") && text.ends_with("ok"), "{text}");
    }

    #[tokio::test]
    async fn a_slow_header_is_cut() {
        // the first byte arrives, the header never ends: closed after `header_timeout` (300 ms), well before the 5 s first-byte limit
        let addr = serve(limits(8, 5000, 300, 5000)).await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(b"GET / HT").await.unwrap();
        let mut buf = [0u8; 64];
        let r = within(3000, c.read(&mut buf)).await;
        assert!(r.is_some(), "a connection that stops in the middle of the header must be closed");
        // and a trickle does not extend it
        let mut c = TcpStream::connect(addr).await.unwrap();
        let t = tokio::time::Instant::now();
        let mut closed = false;
        for _ in 0..30 {
            if c.write_all(b"X").await.is_err() {
                closed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            if t.elapsed() > Duration::from_millis(2500) {
                break;
            }
            let mut b = [0u8; 8];
            if let Some(Ok(0)) | Some(Err(_)) = within(5, c.read(&mut b)).await {
                closed = true;
                break;
            }
        }
        assert!(closed, "a trickle of bytes must not keep a header open for ever");
    }

    #[tokio::test]
    async fn a_silent_socket_is_cut() {
        let addr = serve(limits(8, 300, 5000, 5000)).await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        let mut buf = [0u8; 8];
        let r = within(3000, c.read(&mut buf)).await;
        assert!(r.is_some(), "a socket that sends nothing must be closed");
    }

    #[tokio::test]
    async fn the_cap_holds_and_releases() {
        // two slots, both taken by silent sockets that the first-byte timer frees after 700 ms
        let addr = serve(limits(2, 700, 5000, 5000)).await;
        let _c1 = TcpStream::connect(addr).await.unwrap();
        let _c2 = TcpStream::connect(addr).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let mut c3 = TcpStream::connect(addr).await.unwrap();
        c3.write_all(CLOSE_REQ).await.unwrap();
        let mut buf = [0u8; 256];
        assert!(within(250, c3.read(&mut buf)).await.is_none(), "with every slot taken the third client waits");
        let mut out = Vec::new();
        let r = within(5000, c3.read_to_end(&mut out)).await;
        assert!(r.is_some(), "when a slot is freed the waiting client is served");
        assert!(String::from_utf8_lossy(&out).contains("200"), "{}", String::from_utf8_lossy(&out));
    }

    #[tokio::test]
    async fn a_stream_longer_than_the_timeouts_is_not_cut() {
        // header 300 ms, idle 300 ms, the answer takes 900 ms: it lives because every chunk is activity
        let addr = serve(limits(8, 2000, 300, 300)).await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(b"GET /stream HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").await.unwrap();
        let mut out = Vec::new();
        let r = within(6000, c.read_to_end(&mut out)).await;
        assert!(r.is_some(), "the stream must finish");
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.ends_with("0\r\n\r\n"), "the chunked answer must be complete, got: {text:?}");
        assert_eq!(text.matches("\r\nx\r\n").count(), 6, "{text:?}");
    }

    #[tokio::test]
    async fn an_idle_connection_is_closed() {
        let addr = serve(limits(8, 2000, 2000, 300)).await;
        let mut c = TcpStream::connect(addr).await.unwrap();
        c.write_all(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").await.unwrap(); // keep-alive
        let mut got = Vec::new();
        let mut buf = [0u8; 256];
        for _ in 0..10 {
            let Some(Ok(n)) = within(1000, c.read(&mut buf)).await else { break };
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
            if got.ends_with(b"ok") {
                break;
            }
        }
        assert!(got.ends_with(b"ok"), "{:?}", String::from_utf8_lossy(&got));
        let r = within(3000, c.read(&mut buf)).await;
        assert!(r.is_some(), "an idle keep-alive connection must be closed by the idle timer");
    }
}
