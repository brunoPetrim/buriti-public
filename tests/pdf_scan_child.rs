//! Tests of the scanned-PDF page reader (D157) with the REAL binary: the child process (`--pdf-page`) and the HTTP route.
//! The PDFs are built here (a JPEG header is enough: the reader checks it and forwards the bytes).

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    process::{Child, Command, Stdio},
    sync::{mpsc, Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use lopdf::{dictionary, Document, Object, Stream};

const EXE: &str = env!("CARGO_BIN_EXE_buriti");

fn fake_jpeg(w: u16, h: u16) -> Vec<u8> {
    let mut v = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x11, 8, (h >> 8) as u8, h as u8, (w >> 8) as u8, w as u8, 3];
    for c in 0..3u8 {
        v.extend_from_slice(&[c + 1, 0x11, 0]);
    }
    v.extend_from_slice(&[0xFF, 0xD9]);
    v
}

/// A PDF with one page per JPEG (the page order is the order of the list).
fn scan_pdf(jpegs: &[(u16, u16)]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let (mut kids, mut all): (Vec<Object>, Vec<Vec<u8>>) = (vec![], vec![]);
    for &(w, h) in jpegs {
        let j = fake_jpeg(w, h);
        let img = doc.add_object(Stream::new(
            dictionary! { "Type" => "XObject", "Subtype" => "Image", "Width" => w as i64, "Height" => h as i64, "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "Filter" => "DCTDecode" },
            j.clone(),
        ));
        all.push(j);
        let page = doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Resources" => dictionary! { "XObject" => dictionary! { "Im0" => img } }, "MediaBox" => vec![0.into(), 0.into(), 595.into(), 842.into()] });
        kids.push(page.into());
    }
    doc.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => jpegs.len() as i64 }));
    let cat = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", cat);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    (out, all)
}

/// Runs `buriti --pdf-page <page>`; the watchdog kills it (only this PID) after `limit`.
fn run_child(page: &str, input: &[u8], env: &[(&str, &str)]) -> (Option<i32>, Vec<u8>) {
    let mut cmd = Command::new(EXE);
    cmd.args(["--pdf-page", page]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    for (k, v) in env {
        cmd.env(k, v);
    }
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
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if start.elapsed() > Duration::from_secs(60) {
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
fn the_child_returns_the_requested_page_in_order() {
    let (pdf, jpegs) = scan_pdf(&[(40, 30), (50, 60), (70, 80)]);
    for (i, j) in jpegs.iter().enumerate() {
        let (code, out) = run_child(&(i + 1).to_string(), &pdf, &[]);
        assert_eq!(code, Some(0), "page {}", i + 1);
        let nl = out.iter().position(|&b| b == b'\n').unwrap();
        let head = String::from_utf8_lossy(&out[..nl]).into_owned();
        let f: Vec<&str> = head.split('\t').collect();
        assert_eq!(&f[..2], &["OK", "image/jpeg"], "{head}");
        assert_eq!((f[5], f[6]), ((i + 1).to_string().as_str(), "3"), "{head}");
        assert_eq!(&out[nl + 1..], &j[..], "page {} bytes", i + 1);
    }
}

#[test]
fn the_child_reports_bad_pages_and_garbage_without_dying() {
    let (pdf, _) = scan_pdf(&[(40, 30)]);
    assert_eq!(run_child("2", &pdf, &[]).0, Some(25)); // no such page
    assert_eq!(run_child("0", &pdf, &[]).0, Some(25));
    assert_eq!(run_child("x", &pdf, &[]).0, Some(25));
    assert_eq!(run_child("1", b"%PDF-1.4 not really a pdf", &[]).0, Some(22));
    assert_eq!(run_child("1", b"", &[]).0, Some(23));
    // a reader that aborts or panics only kills the child, and nothing is printed as if it had worked
    for mode in ["abort", "panic"] {
        let (code, out) = run_child("1", &pdf, &[("BURITI_TEST_PDF_CHILD", mode)]);
        assert_ne!(code, Some(0), "{mode}");
        assert!(out.is_empty(), "{mode}");
    }
}

// ------------------------------------------------------------------ HTTP

struct Server {
    child: Arc<Mutex<Child>>,
    port: u16,
    token: String,
    home: std::path::PathBuf,
}

impl Server {
    fn start() -> Server {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let home = std::env::temp_dir().join(format!("buriti-scan-test-{}-{}", std::process::id(), port));
        std::fs::create_dir_all(&home).unwrap();
        let mut cmd = Command::new(EXE);
        cmd.env("BURITI_HOME", &home).env("BURITI_PORT", port.to_string()).env("BURITI_NO_BROWSER", "1").env("BURITI_KEY_FILE", home.join("key.bin"));
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn server");
        let mut stdout = child.stdout.take().unwrap();
        let child = Arc::new(Mutex::new(child));
        let watch = child.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_secs(120));
            let _ = watch.lock().unwrap().kill();
        });
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let (mut buf, mut sent, mut chunk) = (String::new(), false, [0u8; 1024]);
            while let Ok(n) = stdout.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                if !sent {
                    buf.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if let Some(i) = buf.find("#token=") {
                        let tok: String = buf[i + 7..].chars().take_while(|c| c.is_ascii_hexdigit()).collect();
                        if tok.len() >= 8 {
                            let _ = tx.send(tok);
                            sent = true;
                        }
                    }
                }
            }
        });
        let token = rx.recv_timeout(Duration::from_secs(30)).expect("the server did not print the token");
        Server { child, port, token, home }
    }

    /// Raw POST; returns (status, lower-cased headers, body).
    fn post(&self, path: &str, body: &[u8], token: bool) -> (u16, String, Vec<u8>) {
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        let mut head = format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/pdf\r\nContent-Length: {}\r\nConnection: close\r\n", self.port, body.len());
        if token {
            head.push_str(&format!("X-Buriti-Token: {}\r\n", self.token));
        }
        head.push_str("\r\n");
        s.write_all(head.as_bytes()).unwrap();
        s.write_all(body).unwrap();
        let mut resp = Vec::new();
        let _ = s.read_to_end(&mut resp);
        let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or(resp.len());
        let head = String::from_utf8_lossy(&resp[..split]).to_lowercase();
        let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        (status, head, resp.get(split + 4..).unwrap_or(&[]).to_vec())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.lock().unwrap().kill();
        let _ = self.child.lock().unwrap().wait();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

#[test]
fn the_route_serves_the_page_image_with_its_facts() {
    let (pdf, jpegs) = scan_pdf(&[(40, 30), (50, 60)]);
    let srv = Server::start();
    let (st, head, body) = srv.post("/api/attach/pdf-page?page=2", &pdf, true);
    assert_eq!(st, 200, "{head}");
    assert!(head.contains("content-type: image/jpeg"), "{head}");
    assert!(head.contains("x-buriti-pdf-page: 2") && head.contains("x-buriti-pdf-pages: 2"), "{head}");
    assert_eq!(body, jpegs[1]);
    // the default page is 1
    let (st, _, body) = srv.post("/api/attach/pdf-page", &pdf, true);
    assert_eq!((st, body), (200, jpegs[0].clone()));
    // a page that does not exist: a coded error
    let (st, _, body) = srv.post("/api/attach/pdf-page?page=9", &pdf, true);
    assert_eq!(st, 400);
    assert!(String::from_utf8_lossy(&body).contains("err_attach_scan_page"));
    // not a PDF
    let (st, _, body) = srv.post("/api/attach/pdf-page?page=1", b"hello", true);
    assert_eq!(st, 400);
    assert!(String::from_utf8_lossy(&body).contains("err_attach_notpdf"));
    // the session token is required like on every /api route
    let (st, _, _) = srv.post("/api/attach/pdf-page?page=1", &pdf, false);
    assert!(st == 401 || st == 403, "{st}");
}
