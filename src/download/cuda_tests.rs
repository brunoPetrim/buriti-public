//! D133: the CUDA package against a local mock (release list, main package, CUDA runtime package). Nothing is fetched from
//! the internet and nothing extracted is run.

use super::*;
use axum::{extract::State, response::IntoResponse, routing::get, Router};

fn hex_of(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

// ------------------------------------------------------------------ pure logic

#[test]
fn generations_come_from_the_adapter_name() {
    let g = generation_of;
    assert_eq!(g("NVIDIA GeForce RTX 5090"), Gen::Blackwell);
    assert_eq!(g("NVIDIA RTX PRO 6000 Blackwell Workstation Edition"), Gen::Blackwell);
    assert_eq!(g("NVIDIA GeForce RTX 4060 Laptop GPU"), Gen::Ada);
    assert_eq!(g("NVIDIA GeForce RTX 3060"), Gen::Ampere);
    assert_eq!(g("NVIDIA RTX A4000"), Gen::Ampere);
    assert_eq!(g("NVIDIA GeForce RTX 2060"), Gen::Turing);
    assert_eq!(g("NVIDIA GeForce GTX 1650"), Gen::Turing, "the 16 series is Turing, not Pascal");
    assert_eq!(g("NVIDIA GeForce GTX 1060 6GB"), Gen::PreTuring);
    assert_eq!(g("NVIDIA GeForce GTX 1080 Ti"), Gen::PreTuring);
    assert_eq!(g("NVIDIA GeForce GTX 980"), Gen::PreTuring);
    assert_eq!(g("NVIDIA GeForce GTX 750 Ti"), Gen::PreTuring);
    assert_eq!(g("NVIDIA TITAN V"), Gen::PreTuring);
    assert_eq!(g("Tesla V100-SXM2-16GB"), Gen::PreTuring);
    assert_eq!(g("Tesla P40"), Gen::PreTuring);
    assert_eq!(g("NVIDIA GeForce MX150"), Gen::PreTuring);
    assert_eq!(g("Tesla T4"), Gen::Turing);
    assert_eq!(g("Something Unheard Of"), Gen::Unknown);
}

#[test]
fn the_driver_version_is_read_from_both_adapter_forms() {
    assert_eq!(driver_of("576.80"), Some(576.80));
    assert_eq!(driver_of("551.61"), Some(551.61));
    assert_eq!(driver_of("32.0.15.7680"), Some(576.80)); // the DX12 form of the same driver
    assert_eq!(driver_of("31.0.15.5123"), Some(551.23));
    assert_eq!(driver_of("Mesa 24.0.5"), None);
    assert_eq!(driver_of(""), None);
    assert_eq!(driver_of("1.2"), None);
}

fn nv(name: &str) -> Nv {
    Nv { name: name.into(), generation: generation_of(name), driver: None }
}

#[test]
fn the_default_is_the_older_build_and_a_pre_turing_card_never_gets_13() {
    let none: Vec<Nv> = vec![];
    assert_eq!(recommend(Plat::Windows, &none), (12, true));
    assert_eq!(recommend(Plat::Windows, &[nv("NVIDIA GeForce RTX 3060")]), (12, true));
    assert_eq!(recommend(Plat::Windows, &[nv("NVIDIA GeForce GTX 1060")]), (12, false));
    assert_eq!(recommend(Plat::Windows, &[nv("NVIDIA GeForce RTX 3060"), nv("NVIDIA GeForce GTX 1060")]), (12, false), "one old card is enough");
    // Windows 12.4 has no native code for Blackwell, Ubuntu 12.8 has
    assert_eq!(recommend(Plat::Windows, &[nv("NVIDIA GeForce RTX 5070")]), (13, true));
    assert_eq!(recommend(Plat::Linux, &[nv("NVIDIA GeForce RTX 5070")]), (12, true));
    let old = [nv("NVIDIA GeForce GTX 1060")];
    assert_eq!(resolve_major("auto", Plat::Windows, &old), Ok(12));
    assert_eq!(resolve_major("12", Plat::Windows, &old), Ok(12));
    let e = resolve_major("13", Plat::Windows, &old).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cuda13_old_gpu"));
    assert_eq!(resolve_major("13", Plat::Windows, &[nv("NVIDIA GeForce RTX 3060")]), Ok(13));
}

#[test]
fn only_windows_and_ubuntu_x64_have_a_cuda_package() {
    assert_eq!(Plat::of("windows", "x86_64"), Some(Plat::Windows));
    assert_eq!(Plat::of("linux", "x86_64"), Some(Plat::Linux));
    for (os, arch) in [("windows", "aarch64"), ("linux", "aarch64"), ("macos", "aarch64"), ("macos", "x86_64"), ("freebsd", "x86_64")] {
        assert_eq!(Plat::of(os, arch), None, "{os}/{arch}");
    }
}

fn asset(name: &str, sha: Option<&str>) -> Value {
    let mut a = json!({ "name": name, "browser_download_url": format!("https://x/{name}"), "size": 1000 });
    if let Some(s) = sha {
        a["digest"] = json!(format!("sha256:{s}"));
    }
    a
}

fn win_release(tag: &str, ver: &str, with_cudart: bool, sha: Option<&str>) -> Value {
    let h = "a".repeat(64);
    let mut assets = vec![asset(&format!("llama-{tag}-bin-win-cuda-{ver}-x64.zip"), sha.or(Some(&h)))];
    if with_cudart {
        assets.push(asset(&format!("cudart-llama-bin-win-cuda-{ver}-x64.zip"), Some(&h)));
    }
    json!({ "tag_name": tag, "draft": false, "assets": assets })
}

#[test]
fn the_newest_release_with_both_packages_and_digests_is_picked() {
    let rels = vec![
        win_release("b9000", "12.4", false, None),         // newest, but no runtime package
        win_release("b8900", "12.4", true, Some("short")), // malformed digest of the main package
        win_release("b8800", "12.4", true, None),          // the one to pick
        win_release("b8000", "12.4", true, None),
        win_release("b9500", "13.5", true, None), // another major version
        json!({ "tag_name": "b9900", "draft": true, "assets": win_release("b9900", "12.4", true, None)["assets"] }),
    ];
    let p = pick_release(&rels, Plat::Windows, 12).unwrap();
    assert_eq!((p.tag.as_str(), p.version.as_str()), ("b8800", "12.4"));
    assert_eq!(p.main.name, "llama-b8800-bin-win-cuda-12.4-x64.zip");
    assert_eq!(p.cudart.name, "cudart-llama-bin-win-cuda-12.4-x64.zip", "the Windows runtime zip has no tag");
    assert_eq!(pick_release(&rels, Plat::Windows, 13).unwrap().tag, "b9500");
    assert!(pick_release(&rels, Plat::Linux, 12).is_none(), "wrong system: no Ubuntu assets");
    assert!(pick_release(&rels[..2], Plat::Windows, 12).is_none(), "no release with both");
    assert!(pick_release(&[win_release("v1.0", "12.4", true, None)], Plat::Windows, 12).is_none(), "not a bNNNN tag");
    // Ubuntu: the runtime archive carries the tag
    let h = "b".repeat(64);
    let lin = json!({ "tag_name": "b100", "assets": [
        asset("llama-b100-bin-ubuntu-cuda-12.8-x64.tar.gz", Some(&h)),
        asset("cudart-llama-b100-bin-ubuntu-cuda-12.8-x64.tar.gz", Some(&h)),
        asset("llama-b100-bin-ubuntu-cuda-13.5-arm64.tar.gz", Some(&h)),
    ] });
    let p = pick_release(&[lin.clone()], Plat::Linux, 12).unwrap();
    assert_eq!(p.cudart.name, "cudart-llama-b100-bin-ubuntu-cuda-12.8-x64.tar.gz");
    assert!(pick_release(&[lin], Plat::Linux, 13).is_none(), "the arm64 build is not x64");
}

#[test]
fn the_log_says_whether_cuda_was_used() {
    let ok = "load_backend: loaded CUDA backend from C:\\x\\ggml-cuda.dll\nggml_cuda_init: found 1 CUDA devices (Total VRAM: 8191 MiB):\n  Device 0: NVIDIA GeForce RTX 3060, compute capability 8.6, VMM: yes\nload_backend: loaded CPU backend from x\n";
    match log_verdict(ok) {
        Verdict::Used { devices } => assert!(devices[0].contains("RTX 3060"), "{devices:?}"),
        v => panic!("{v:?}"),
    }
    let none = "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected\nload_backend: loaded CPU backend from x\n";
    assert!(matches!(log_verdict(none), Verdict::NoDevice { .. }));
    let cpu_only = "load_backend: loaded CPU backend from x\nsystem_info: n_threads = 4\n";
    assert_eq!(log_verdict(cpu_only), Verdict::NotLoaded);
    assert_eq!(log_verdict(""), Verdict::Unknown);
    assert_eq!(log_verdict("main: starting"), Verdict::Unknown);
    assert!(matches!(log_verdict("ggml_cuda_init: found 0 CUDA devices\nggml_cuda_init: failed to initialize CUDA\n"), Verdict::NoDevice { .. }));
}

#[test]
fn the_cuda_version_setting_is_validated() {
    let ok = |v: &str| crate::config::Settings { cuda_version: v.into(), ..Default::default() }.sanitize().unwrap().cuda_version;
    assert_eq!((ok("12").as_str(), ok(" 13 ").as_str(), ok("14").as_str(), ok("").as_str(), ok("AUTO").as_str()), ("12", "13", "auto", "auto", "auto"));
    assert_eq!(crate::config::Settings::default().cuda_version, "auto");
}

// ------------------------------------------------------------------ archives

fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (n, d) in entries {
        z.start_file(*n, opt).unwrap();
        z.write_all(d).unwrap();
    }
    z.finish().unwrap().into_inner()
}

fn tar_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut t = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
    for (n, d) in entries {
        let mut h = tar::Header::new_gnu();
        h.set_size(d.len() as u64);
        h.set_mode(0o755);
        h.set_cksum();
        t.append_data(&mut h, n, *d).unwrap();
    }
    t.into_inner().unwrap().finish().unwrap()
}

fn tmp(tag: &str) -> PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let d = std::env::temp_dir().join(format!("buriti-cuda-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn an_unsafe_entry_refuses_the_whole_archive_before_anything_is_written() {
    let d = tmp("scan");
    let bad = d.join("bad.zip");
    std::fs::write(&bad, zip_of(&[("ok.txt", b"1"), ("../escaped.txt", b"evil")])).unwrap();
    let e = scan_archive(&bad, true).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cuda_bad_archive"), "{e}");
    for name in ["/abs.txt", "C:/win.txt", "a/../../b.txt", "a\\..\\..\\b.txt"] {
        std::fs::write(&bad, zip_of(&[(name, b"x")])).unwrap();
        assert!(scan_archive(&bad, true).is_err(), "{name}");
    }
    let good = d.join("good.zip");
    std::fs::write(&good, zip_of(&[("Release/llama-server.exe", b"x"), ("ggml-cuda.dll", b"y")])).unwrap();
    assert!(scan_archive(&good, true).is_ok());
    let tgood = d.join("good.tar.gz");
    std::fs::write(&tgood, tar_of(&[("llama-b1/llama-server", b"x")])).unwrap();
    assert!(scan_archive(&tgood, false).is_ok());
    // a symlink that points out of the folder
    let mut t = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
    let mut h = tar::Header::new_gnu();
    h.set_entry_type(tar::EntryType::Symlink);
    h.set_size(0);
    h.set_cksum();
    t.append_link(&mut h, "llama-b1/link", "../../etc/passwd").unwrap();
    let tbad = d.join("bad.tar.gz");
    std::fs::write(&tbad, t.into_inner().unwrap().finish().unwrap()).unwrap();
    assert!(scan_archive(&tbad, false).is_err(), "link out of the folder");
    let _ = std::fs::remove_dir_all(&d);
}

// ------------------------------------------------------------------ the job against a mock

#[derive(Clone)]
struct MockState {
    releases: Arc<Mutex<Value>>,
    main: Arc<Vec<u8>>,
    rt: Arc<Vec<u8>>,
    hits: Arc<std::sync::atomic::AtomicUsize>,
}

struct Mock {
    port: u16,
    hits: Arc<std::sync::atomic::AtomicUsize>,
}

async fn mock(main: Vec<u8>, rt: Vec<u8>, make: impl FnOnce(u16) -> Value) -> Mock {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let st = MockState { releases: Arc::new(Mutex::new(make(port))), main: Arc::new(main), rt: Arc::new(rt), hits: hits.clone() };
    let app = Router::new()
        .route("/releases", get(|State(s): State<MockState>| async move { axum::Json(s.releases.lock().unwrap().clone()).into_response() }))
        .route("/main", get(|State(s): State<MockState>| async move { s.hits.fetch_add(1, Ordering::SeqCst); (*s.main).clone().into_response() }))
        .route("/rt", get(|State(s): State<MockState>| async move { s.hits.fetch_add(1, Ordering::SeqCst); (*s.rt).clone().into_response() }))
        .with_state(st);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Mock { port, hits }
}

/// A release list with the main package (and the runtime one when `rt_sha` is given) of the given system and version.
fn releases(port: u16, plat: Plat, main_sha: &str, rt_sha: Option<&str>) -> Value {
    let (tag, ver) = ("b700", if plat == Plat::Windows { "12.4" } else { "12.8" });
    let mut assets = vec![json!({ "name": plat.main_name(tag, ver), "browser_download_url": format!("http://127.0.0.1:{port}/main"), "size": 4096, "digest": format!("sha256:{main_sha}") })];
    if let Some(s) = rt_sha {
        assets.push(json!({ "name": plat.cudart_name(tag, ver), "browser_download_url": format!("http://127.0.0.1:{port}/rt"), "size": 4096, "digest": format!("sha256:{s}") }));
    }
    json!([{ "tag_name": "b50", "draft": false, "assets": [] }, { "tag_name": tag, "draft": false, "assets": assets }])
}

fn home(tag: &str) -> Paths {
    let dir = tmp(tag);
    Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

async fn finished(d: &Arc<Downloads>) -> Progress {
    for _ in 0..200 {
        if let Some(p) = d.list().into_iter().find(|p| p.id == CUDA_ENGINE_ID && p.state != "running") {
            return p;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the CUDA download did not finish");
}

fn code(p: &Progress) -> String {
    crate::errcode::code_of(p.message.as_deref().unwrap_or("")).unwrap_or_else(|| format!("no code: {:?}", p.message))
}

/// A main package (server one folder down, as the Ubuntu tarball has it; at the root for Windows) and a runtime package.
fn packages(plat: Plat, slip: bool, runtime_ok: bool) -> (Vec<u8>, Vec<u8>) {
    match plat {
        Plat::Windows => {
            let mut m: Vec<(&str, &[u8])> = vec![("llama-server.exe", b"not a program"), ("ggml-cuda.dll", b"not a dll"), ("ggml-base.dll", b"x"), ("llama-connect.exe", b"tool"), ("ggml-rpc-server.exe", b"tool")];
            if slip {
                m.push(("../escaped-cuda.txt", b"evil"));
            }
            let rt: Vec<(&str, &[u8])> = if runtime_ok { vec![("cudart64_12.dll", b"rt"), ("cublas64_12.dll", b"bl"), ("ggml-base.dll", b"SHOULD NOT REPLACE")] } else { vec![("README.txt", b"empty")] };
            (zip_of(&m), zip_of(&rt))
        }
        Plat::Linux => {
            let m: Vec<(&str, &[u8])> = vec![("llama-b700/llama-server", b"not a program"), ("llama-b700/libggml-cuda.so", b"x"), ("llama-b700/llama-connect", b"tool")];
            let rt: Vec<(&str, &[u8])> = if runtime_ok { vec![("cudart-llama-b700/libcudart.so.12", b"rt"), ("cudart-llama-b700/libcublas.so.12", b"bl")] } else { vec![("cudart-llama-b700/README", b"empty")] };
            (tar_of(&m), tar_of(&rt))
        }
    }
}

async fn run(d: &Arc<Downloads>, paths: &Paths, m: &Mock, plat: Option<Plat>) -> Progress {
    d.start_cuda_from(paths.clone(), 12, plat, format!("http://127.0.0.1:{}/releases", m.port), format!("http://127.0.0.1:{}/", m.port)).unwrap();
    finished(d).await
}

#[tokio::test]
async fn both_packages_are_checked_extracted_together_and_the_runtime_lands_next_to_the_server() {
    for plat in [Plat::Windows, Plat::Linux] {
        let (main, rt) = packages(plat, false, true);
        let (ms, rs) = (hex_of(&main), hex_of(&rt));
        let m = mock(main, rt, |port| releases(port, plat, &ms, Some(&rs))).await;
        let paths = home("ok");
        let d = Downloads::new();
        let p = run(&d, &paths, &m, Some(plat)).await;
        assert_eq!(p.state, "done", "{plat:?}: {:?}", p.message);
        assert_eq!(p.kind, "cuda-engine");
        let server = crate::config::find_file_pub(&paths.cuda_engine_dir(), plat.server_name(), 3).expect("server");
        let dir = server.parent().unwrap();
        let rtname = if plat == Plat::Windows { "cudart64_12.dll" } else { "libcudart.so.12" };
        assert!(dir.join(rtname).is_file(), "{plat:?}: runtime next to the server");
        if plat == Plat::Windows {
            assert_eq!(std::fs::read(dir.join("ggml-base.dll")).unwrap(), b"x", "a file of the main package is never replaced by the runtime one");
        }
        for n in ["llama-connect", "llama-connect.exe", "ggml-rpc-server.exe"] {
            assert!(!dir.join(n).exists(), "{plat:?}: {n} is not kept");
        }
        let marker: Value = serde_json::from_slice(&std::fs::read(paths.cuda_engine_dir().join(MARKER)).unwrap()).unwrap();
        assert_eq!((marker["tag"].as_str(), marker["cuda"].as_str()), (Some("b700"), Some(if plat == Plat::Windows { "12.4" } else { "12.8" })));
        // active, and the engine path now points into the CUDA folder (only checkable when the binary name is this system's)
        assert_eq!(std::fs::read_to_string(paths.home.join("engine-backend.txt")).unwrap(), "cuda");
        if cfg!(windows) == (plat == Plat::Windows) {
            std::env::remove_var("BURITI_ENGINE");
            assert!(paths.cuda_active());
            assert!(paths.engine_binary().starts_with(paths.cuda_engine_dir()));
        }
        // nothing left over
        assert!(!paths.home.join("engine-cuda.new").exists() && !paths.home.join("engine-cuda.runtime").exists());
        assert!(std::fs::read_dir(&paths.home).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().ends_with(".part")));
        assert!(!paths.home.join("escaped-cuda.txt").exists());
        let _ = std::fs::remove_dir_all(&paths.home);
    }
}

#[tokio::test]
async fn a_failure_keeps_the_old_package_and_leaves_nothing_behind() {
    let plat = Plat::Windows;
    let (main, rt) = packages(plat, false, true);
    let (ms, rs) = (hex_of(&main), hex_of(&rt));
    let paths = home("fail");
    std::fs::create_dir_all(paths.cuda_engine_dir()).unwrap();
    std::fs::write(paths.cuda_engine_dir().join("keep.txt"), b"old").unwrap();
    let d = Downloads::new();
    let check = |p: &Progress, want: &str| {
        assert_eq!(p.state, "error", "{want}: {:?}", p.message);
        assert_eq!(code(p), want);
        assert_eq!(std::fs::read(paths.cuda_engine_dir().join("keep.txt")).unwrap(), b"old", "{want}: the old package is untouched");
        assert!(!paths.home.join("engine-cuda.new").exists() && !paths.home.join("engine-cuda.runtime").exists());
        assert!(std::fs::read_dir(&paths.home).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().ends_with(".part")), "{want}: no partial file");
        assert!(!paths.home.join("engine-backend.txt").exists(), "{want}: not activated");
    };
    // 1. wrong hash of the main package
    let m = mock(main.clone(), rt.clone(), |port| releases(port, plat, &"0".repeat(64), Some(&rs))).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_sha");
    // 2. wrong hash of the runtime package
    let m = mock(main.clone(), rt.clone(), |port| releases(port, plat, &ms, Some(&"0".repeat(64)))).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_sha");
    // 3. a release without the runtime package: not a candidate, nothing is downloaded
    let m = mock(main.clone(), rt.clone(), |port| releases(port, plat, &ms, None)).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_cuda_no_release");
    assert_eq!(m.hits.load(Ordering::SeqCst), 0, "nothing was downloaded");
    // 4. no release with the CUDA packages at all
    let m = mock(main.clone(), rt.clone(), |_| json!([{ "tag_name": "b1", "assets": [] }])).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_cuda_no_release");
    // 5. a foreign download URL
    let m = mock(main.clone(), rt.clone(), |port| releases(port, plat, &ms, Some(&rs))).await;
    d.start_cuda_from(paths.clone(), 12, Some(plat), format!("http://127.0.0.1:{}/releases", m.port), "https://github.com/ggml-org/llama.cpp/".into()).unwrap();
    check(&finished(&d).await, "err_bad_url");
    // 6. a runtime package without any CUDA runtime library
    let (main2, rt2) = packages(plat, false, false);
    let (ms2, rs2) = (hex_of(&main2), hex_of(&rt2));
    let m = mock(main2, rt2, |port| releases(port, plat, &ms2, Some(&rs2))).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_cuda_no_runtime");
    // 7. zip-slip in the main package: refused before anything is written, in or out of the folder
    let (main3, rt3) = packages(plat, true, true);
    let (ms3, rs3) = (hex_of(&main3), hex_of(&rt3));
    let m = mock(main3, rt3, |port| releases(port, plat, &ms3, Some(&rs3))).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_cuda_bad_archive");
    assert!(!paths.home.join("escaped-cuda.txt").exists() && !paths.home.parent().unwrap().join("escaped-cuda.txt").exists());
    // 8. the server is not in the package
    let nosrv = zip_of(&[("ggml-cuda.dll", b"x")]);
    let (ms4, rs4) = (hex_of(&nosrv), hex_of(&rt));
    let m = mock(nosrv, rt.clone(), |port| releases(port, plat, &ms4, Some(&rs4))).await;
    check(&run(&d, &paths, &m, Some(plat)).await, "err_no_server_pkg");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn too_little_disk_stops_before_the_download_and_a_wrong_system_is_refused() {
    let plat = Plat::Windows;
    let (main, rt) = packages(plat, false, true);
    let (ms, rs) = (hex_of(&main), hex_of(&rt));
    let m = mock(main, rt, |port| releases(port, plat, &ms, Some(&rs))).await;
    let paths = home("disk");
    let d = Downloads::new();
    d.set_free_space_fn(Arc::new(|_| Some(1024)));
    let p = run(&d, &paths, &m, Some(plat)).await;
    assert_eq!((p.state, code(&p).as_str()), ("error", "err_cuda_disk"));
    assert_eq!(m.hits.load(Ordering::SeqCst), 0, "no byte of the package was fetched");
    // enough room: goes through (4096 + 4096 bytes announced, three times that needed)
    d.set_free_space_fn(Arc::new(|_| Some(1 << 30)));
    assert_eq!(run(&d, &paths, &m, Some(plat)).await.state, "done");
    // wrong system: refused at once with a code, no progress entry, no network
    let d2 = Downloads::new();
    let e = d2.start_cuda_from(paths.clone(), 12, None, "http://127.0.0.1:1/never".into(), "http://127.0.0.1:1/".into()).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_cuda_unsupported"), "{e}");
    assert!(d2.list().is_empty());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[test]
fn switching_back_leaves_the_default_package_in_charge() {
    let paths = home("switch");
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    std::fs::create_dir_all(&paths.engine_dir).unwrap();
    std::fs::write(paths.engine_dir.join(name), b"cpu").unwrap();
    std::fs::create_dir_all(paths.cuda_engine_dir()).unwrap();
    std::fs::write(paths.cuda_engine_dir().join(name), b"cuda").unwrap();
    std::env::remove_var("BURITI_ENGINE");
    assert!(!paths.cuda_active() && paths.engine_binary().starts_with(&paths.engine_dir), "not active until chosen");
    write_backend(&paths, "cuda").unwrap();
    assert!(paths.cuda_active() && paths.engine_binary().starts_with(paths.cuda_engine_dir()));
    write_backend(&paths, "default").unwrap();
    write_backend(&paths, "default").unwrap(); // twice is fine
    assert!(!paths.cuda_active() && paths.engine_binary().starts_with(&paths.engine_dir), "one click back");
    // an incomplete CUDA folder never takes over
    write_backend(&paths, "cuda").unwrap();
    std::fs::remove_file(paths.cuda_engine_dir().join(name)).unwrap();
    assert!(!paths.cuda_active() && paths.engine_binary().starts_with(&paths.engine_dir));
    let _ = std::fs::remove_dir_all(&paths.home);
}
