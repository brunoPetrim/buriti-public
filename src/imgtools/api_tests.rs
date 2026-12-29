//! Tests of the catalog, the request parsing, the folder rules, the job lifecycle and the network class. The HTTP layer itself (the routes
//! behind a real server) is NOT exercised here: the handlers are thin over the functions tested below.

use std::path::PathBuf;
use std::sync::Arc;

use super::api::*;
use super::catalog::{self, Kind};
use crate::errcode::code_of;
use crate::v1_images::tests::png_bytes;

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-a56-imgtools-api-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn tiny_png() -> Vec<u8> {
    png_bytes(2, 2, png::ColorType::Rgb, png::BitDepth::Eight, &[0; 12])
}

fn body() -> ToolBody {
    ToolBody::default()
}

fn code(e: &(axum::http::StatusCode, String)) -> String {
    code_of(&e.1).unwrap_or_default()
}

// ------------------------------------------------------------------------------------------------ catalog

#[test]
fn a56_imgtools_catalog_rows_are_complete() {
    let all = catalog::all();
    let kinds: Vec<(&str, Kind)> = all.iter().map(|e| (e.id, e.kind)).collect();
    assert_eq!(kinds, [("u2netp", Kind::RemoveBg), ("realesr-general-x4v3", Kind::Upscale), ("ben3", Kind::RemoveBg), ("sam21-hiera-tiny", Kind::Select)]);
    for e in &all {
        assert!(!e.id.is_empty() && e.id.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-'), "{}", e.id);
        assert!(e.file.ends_with(".onnx") && e.size > 0, "{}", e.id);
        assert!(e.url.starts_with("https://huggingface.co/") && e.url.ends_with(".onnx"), "{}", e.id);
        assert!(!e.license.is_empty() && !e.license_note.is_empty() && !e.license_url.is_empty() && !e.credits.is_empty(), "{}", e.id);
        assert!(!e.speed_note.is_empty() && e.min_ram_mb > 0 && e.experimental, "{}", e.id);
        // the hash is filled by the lead after the download; until then the entry says it cannot be downloaded
        let hex = e.sha256.len() == 64 && e.sha256.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
        assert!(e.sha256.is_empty() || hex, "{}: the hash is neither empty nor a lowercase SHA-256", e.id);
        assert_eq!(e.available(), hex, "{}", e.id);
    }
    // the small model stays the first choice for the background
    assert_eq!(catalog::for_kind(Kind::RemoveBg).id, "u2netp");
    assert_eq!(catalog::find("u2netp").unwrap().kind, Kind::RemoveBg);
    assert_eq!(catalog::for_kind(Kind::Upscale).id, "realesr-general-x4v3");
}

#[test]
fn a56_imgtools_download_spec_has_the_file_and_follows_the_test_origin() {
    let e = catalog::find("u2netp").unwrap();
    let s = specs_of(e, None);
    assert_eq!(s.len(), 1);
    assert_eq!((s[0].name.as_str(), s[0].size, s[0].url.as_str()), ("u2netp.onnx", 4_574_861, e.url));
    let t = specs_of(e, Some("http://127.0.0.1:9/"));
    assert!(t[0].url.starts_with("http://127.0.0.1:9/"), "{}", t[0].url);
    assert!(t[0].url.ends_with("/onnx/model.onnx"));
}

#[test]
fn a56_imgtools_installed_means_the_file_is_there() {
    let dir = tmpdir("installed");
    let e = catalog::find("u2netp").unwrap();
    assert!(!catalog::is_installed(&dir, e));
    std::fs::create_dir_all(catalog::folder_of(&dir, e.id)).unwrap();
    assert!(!catalog::is_installed(&dir, e));
    std::fs::write(catalog::file_path(&dir, e), b"x").unwrap();
    assert!(catalog::is_installed(&dir, e));
}

// ------------------------------------------------------------------------------------------------ request

#[test]
fn a56_imgtools_prepare_input_from_a_path() {
    let dir = tmpdir("path");
    let p = dir.join("My Photo 1.PNG");
    std::fs::write(&p, tiny_png()).unwrap();
    let b = ToolBody { path: Some(p.display().to_string()), ..body() };
    let (bytes, stem, parent) = prepare_input(&b).unwrap();
    assert_eq!(bytes, tiny_png());
    assert_eq!(stem, "My_Photo_1");
    assert_eq!(parent.as_deref(), Some(dir.as_path()));
    // not a picture by name, a relative path, a folder, a missing file, a picture by name that is not one
    let txt = dir.join("a.txt");
    std::fs::write(&txt, b"hi").unwrap();
    for bad in [txt.display().to_string(), "pic.png".to_string(), dir.display().to_string(), dir.join("missing.png").display().to_string()] {
        let e = prepare_input(&ToolBody { path: Some(bad.clone()), ..body() }).unwrap_err();
        assert_eq!(code(&e), "err_imgt_input", "{bad}");
    }
    let fake = dir.join("fake.png");
    std::fs::write(&fake, b"not a png at all").unwrap();
    assert_eq!(code(&prepare_input(&ToolBody { path: Some(fake.display().to_string()), ..body() }).unwrap_err()), "err_imgt_input");
}

#[test]
fn a56_imgtools_prepare_input_refuses_a_network_path_before_touching_it() {
    for p in ["\\\\server\\share\\a.png", "//server/share/a.png", "\\\\?\\UNC\\server\\share\\a.png"] {
        let e = prepare_input(&ToolBody { path: Some(p.to_string()), ..body() }).unwrap_err();
        assert_eq!(code(&e), "err_path_not_local", "{p}");
    }
}

#[test]
fn a56_imgtools_prepare_input_from_data() {
    let png = tiny_png();
    let b64 = crate::audio::b64_encode(&png);
    let (bytes, stem, parent) = prepare_input(&ToolBody { data: Some(b64.clone()), name: Some("../holiday.jpg".into()), ..body() }).unwrap();
    assert_eq!((bytes.as_slice(), stem.as_str(), parent), (png.as_slice(), "holiday", None));
    // a data URL is accepted, no name gives "image"
    let (bytes, stem, _) = prepare_input(&ToolBody { data: Some(format!("data:image/png;base64,{b64}")), ..body() }).unwrap();
    assert_eq!((bytes, stem.as_str()), (png.clone(), "image"));
    // refused: both, neither, empty, bad base64, not a picture, too large
    assert_eq!(code(&prepare_input(&ToolBody { data: Some(b64.clone()), path: Some("/x.png".into()), ..body() }).unwrap_err()), "err_imgt_input");
    assert_eq!(code(&prepare_input(&body()).unwrap_err()), "err_imgt_input");
    assert_eq!(code(&prepare_input(&ToolBody { data: Some(String::new()), ..body() }).unwrap_err()), "err_imgt_input");
    assert_eq!(code(&prepare_input(&ToolBody { data: Some("@@@@".into()), ..body() }).unwrap_err()), "err_imgt_input");
    assert_eq!(code(&prepare_input(&ToolBody { data: Some(crate::audio::b64_encode(b"hello world!")), ..body() }).unwrap_err()), "err_imgt_input");
    let huge = "A".repeat(super::MAX_FILE_BYTES / 3 * 4 + 400);
    assert_eq!(code(&prepare_input(&ToolBody { data: Some(huge), ..body() }).unwrap_err()), "err_imgt_file_big");
}

#[test]
fn a56_imgtools_out_dir_rules() {
    let dir = tmpdir("outdir");
    assert_eq!(resolve_out_dir(Some(&dir.display().to_string()), None).unwrap(), dir);
    assert_eq!(resolve_out_dir(None, Some(dir.clone())).unwrap(), dir);
    assert_eq!(resolve_out_dir(Some("  "), Some(dir.clone())).unwrap(), dir);
    for bad in [resolve_out_dir(None, None), resolve_out_dir(Some("relative/folder"), None), resolve_out_dir(Some(&dir.join("nope").display().to_string()), None)] {
        assert_eq!(code(&bad.unwrap_err()), "err_imgt_out_dir");
    }
    let file = dir.join("f.txt");
    std::fs::write(&file, b"x").unwrap();
    assert_eq!(code(&resolve_out_dir(Some(&file.display().to_string()), None).unwrap_err()), "err_imgt_out_dir");
    assert_eq!(code(&resolve_out_dir(Some("\\\\server\\share"), None).unwrap_err()), "err_path_not_local");
}

#[test]
fn a56_imgtools_scale_and_budget() {
    assert_eq!(parse_scale(None).unwrap(), 4);
    assert_eq!(parse_scale(Some(2)).unwrap(), 2);
    assert_eq!(parse_scale(Some(4)).unwrap(), 4);
    for s in [0u32, 1, 3, 8] {
        assert_eq!(code(&parse_scale(Some(s)).unwrap_err()), "err_imgt_scale");
    }
    assert_eq!(budget_of(Some(5 << 30)), 4 << 30); // a gigabyte stays for the rest of the computer
    assert_eq!(budget_of(Some(100)), 0);
    assert_eq!(budget_of(None), 2 << 30);
}

// ------------------------------------------------------------------------------------------------ the network class

#[test]
fn a56_imgtools_routes_are_owner_only() {
    // the same class as the other owner-only routes that run an engine on this computer
    let c = crate::lan::route_row("/api/imgtools/removebg");
    assert!(c.is_some());
    assert_eq!(c, crate::lan::route_row("/api/audiogen/speak"));
    assert_eq!(c, crate::lan::route_row("/api/imgtools/upscale"));
    assert_eq!(c, crate::lan::route_row("/api/imgtools/file/0123456789abcdef/result"));
    assert_eq!(c, crate::lan::route_row("/api/imgtools/jobs"));
}

// ------------------------------------------------------------------------------------------------ jobs (the registry and the states)

fn job() -> Arc<Job> {
    Job::new_for_tests()
}

#[test]
fn a56_imgtools_one_job_at_a_time_and_the_states() {
    let port = 60_001;
    let a = job();
    assert!(register_for_tests(port, a.clone()).is_ok());
    assert!(a.is_active());
    assert!(register_for_tests(port, job()).is_err(), "a second job must be refused while one runs");
    assert!(register_for_tests(port + 1, job()).is_ok(), "another server is independent");
    a.stop();
    assert_eq!(a.status_json()["state"], "stopping");
    a.finish_cancelled_for_tests();
    assert_eq!(a.status_json()["state"], "stopped");
    assert!(a.status_json()["error"].is_null());
    assert!(!a.is_active());
    let b = job();
    assert!(register_for_tests(port, b.clone()).is_ok(), "after the first ended a new one may start");
    b.fail_for_tests("boom");
    let s = b.status_json();
    assert_eq!((s["state"].as_str(), s["error"].as_str()), (Some("failed"), Some("boom")));
}
