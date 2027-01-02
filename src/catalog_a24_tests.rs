//! A24 (item 10): the Kimi K3 row, the two Nemotron 3.5 Bolt rows and the `mmproj` / fall-back selection of the huge models are pinned.
//! Planted defects of the TEST data path: `BURITI_PLANT_A24_CATROWS=<n>` (read only under `cfg(test)`, always unset in the program) alters the data the
//! assertions look at: 1 flips a digit of the Kimi first-shard hash, 2 adds a byte to the Kimi total size, 3 turns `native` on for Kimi, 4 flips a digit of
//! the Bolt E2B hash, 5 turns `non_commercial` on for Bolt E4B, 6 drops the Bolt E2B from the experimental list view, 7 gives Kimi an `mmproj` view
//! (a projector that nobody read the hash of).

use super::*;
use crate::fallback::{decide, Decision, Facts, Reason};

fn plant() -> u8 {
    std::env::var("BURITI_PLANT_A24_CATROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

const KIMI_FIRST_SHA: &str = "6a4bef3afb5edb2223c210dd591d8f6f4b8d4ade105d26d5505d1acaeb25131c";
const KIMI_LAST_SHA: &str = "2609b7b714f570bd40243e73b59244df412cf599047ea2df17357f3d7fda933e";
const E2B_SHA: &str = "ca72b685d193c997f7a118aa00d95bf82b6ca69de7b91e540b4b602ac570c014";
const E4B_SHA: &str = "813360d24b7a366bd376f6ad479d4064d33c00568a9ca69eee514832f31f6514";

fn hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

/// The Kimi row as the assertions see it (hash of the first shard, total size, native flag, number of shards in the SPLITS row).
fn kimi() -> (&'static CatalogEntry, String, u64, bool) {
    let e = find("kimi-k3-q1").expect("kimi-k3-q1 missing from the catalog");
    let mut sha = e.sha256.to_string();
    let mut size = e.size;
    let mut native = e.native;
    match plant() {
        1 => sha = format!("0{}", &sha[1..]),
        2 => size += 1,
        3 => native = true,
        _ => {}
    }
    (e, sha, size, native)
}

fn bolt(id: &str) -> (&'static CatalogEntry, String, bool) {
    let e = find(id).unwrap_or_else(|| panic!("{id} missing from the catalog"));
    let mut sha = e.sha256.to_string();
    let mut non_commercial = e.non_commercial;
    match (plant(), id) {
        (4, "nemotron-bolt-e2b") => sha = format!("0{}", &sha[1..]),
        (5, "nemotron-bolt-e4b") => non_commercial = true,
        _ => {}
    }
    (e, sha, non_commercial)
}

#[test]
fn a24_kimi_k3_row_is_pinned_and_its_eleven_shards_add_up() {
    let (e, sha, size, native) = kimi();
    assert_eq!(e.file, "Kimi-K3-UD-Q1_0-00001-of-00011.gguf");
    assert_eq!(e.url, "https://huggingface.co/unsloth/Kimi-K3-GGUF/resolve/main/UD-Q1_0/Kimi-K3-UD-Q1_0-00001-of-00011.gguf");
    assert_eq!(sha, KIMI_FIRST_SHA);
    assert_eq!(size, 466_369_456_320, "the total of the 11 shards, as the Hub tree API lists them");
    assert!(!native && native_state(e) == "no", "nothing of this architecture runs in the own engine");
    assert!(!e.non_commercial && e.thinking && !e.coding && !e.embedding && !e.rerank && !e.translation);
    assert_eq!((e.provider, e.released, e.params, e.ctx_k, e.min_ram_gb), ("Moonshot AI", "2026-06", "2.8T (104B active)", 1024, 504));
    assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "the whole file has to fit in RAM, so the recommended rule never picks it");
    // the warnings and the licence clauses of the card and of the licence text
    for needle in ["Nothing was tested at this size", "newer llama.cpp", "466.4 GB", "Model-as-a-Service", "US$ 20 million", "100 million monthly users", "internal use is exempt", "Text only here"] {
        assert!(e.desc.contains(needle), "desc misses: {needle}");
    }
    let parts = parts_for("kimi-k3-q1").expect("a SPLITS row");
    assert_eq!(parts.len(), 11);
    let total: u64 = parts.iter().map(|p| p.size).sum();
    assert_eq!(total, size, "the entry size is the total of the shards");
    assert_eq!((parts[0].file, parts[0].url, parts[0].sha256), (e.file, e.url, KIMI_FIRST_SHA));
    assert_eq!(parts[10].sha256, KIMI_LAST_SHA);
    for (i, p) in parts.iter().enumerate() {
        assert!(hex(p.sha256), "{}", p.file);
        assert_eq!(p.file, format!("Kimi-K3-UD-Q1_0-{:05}-of-00011.gguf", i + 1), "shards in order");
        assert_eq!(p.url, format!("https://huggingface.co/unsloth/Kimi-K3-GGUF/resolve/main/UD-Q1_0/{}", p.file));
    }
    // no projector: the publisher's own mmproj of this model needs a llama.cpp the project could not check (see the decision text)
    let has_mmproj = mmproj_for("kimi-k3-q1").is_some() || plant() == 7;
    assert!(!has_mmproj, "no image encoder row for Kimi K3");
}

#[test]
fn a24_nemotron_bolt_rows_are_pinned_experimental_and_open_licence() {
    let (e2, sha2, nc2) = bolt("nemotron-bolt-e2b");
    let (e4, sha4, nc4) = bolt("nemotron-bolt-e4b");
    assert_eq!((e2.file, e2.size, e2.min_ram_gb, e2.params, e2.ctx_k, e2.released), ("Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf", 4_094_252_352, 6, "5B (2B effective)", 64, "2026-11"));
    assert_eq!((e4.file, e4.size, e4.min_ram_gb, e4.params, e4.ctx_k, e4.released), ("Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf", 6_180_446_624, 10, "8B (4B effective)", 64, "2026-10"));
    assert_eq!((sha2.as_str(), sha4.as_str()), (E2B_SHA, E4B_SHA));
    assert_eq!(e2.url, "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB/resolve/main/Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf");
    assert_eq!(e4.url, "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/resolve/main/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf");
    assert!(!nc2 && !nc4, "OpenMDW 1.1 has no use restriction");
    for e in [e2, e4] {
        assert_eq!((e.license, e.provider, e.langs), ("OpenMDW 1.1", "NVIDIA", "34"), "{}", e.id);
        // a77 (0.9.14): the thinking switch of the Gemma 4 template exists in the own engine (text chat, off unless asked)
        assert!(!e.native && e.thinking && !e.coding && !e.embedding && !e.rerank && !e.translation, "{}", e.id);
        assert!(parts_for(e.id).is_none() && mmproj_for(e.id).is_none(), "{}: one plain text file", e.id);
        // experimental = tried first in the own engine; the first comparison with llama.cpp (2026-12-20) shows differences above the usual range and there is no float file to judge them
        let listed = NATIVE_EXPERIMENTAL.contains(&e.id) && plant() != 6;
        assert!(listed && native_state(e) == "experimental", "{}", e.id);
        // only the E2B file was compared with llama.cpp (2026-12-20); the E4B text still says nobody did
        let compared = if e.id.ends_with("e2b") { "first comparison with llama.cpp" } else { "nobody has compared" };
        for needle in ["EXPERIMENTAL", "OpenMDW 1.1", "Gemma 4", "Apache 2.0", compared, "enable_thinking", "off unless you switch it on", "text chat only", "34 languages", "Chinese"] {
            assert!(e.desc.contains(needle), "{}: desc misses {needle}", e.id);
        }
        // the 'Nos ajude' list offers only verified (native) models below the size cut, so these are not offered there
        assert!(e.size > 2_500_000_000 && !e.native);
        // the memory check has a layout row (the numbers of the Gemma 4 E2B / E4B rows, 64K context)
        let a = crate::fit_data::row_for(e.id).unwrap_or_else(|| panic!("{}: no fit_data row", e.id));
        assert_eq!(a.name, "gemma4", "{}", e.id);
        assert_eq!(a.ctx_train, 65536, "{}", e.id);
    }
    let (a2, a4) = (crate::fit_data::row_for("nemotron-bolt-e2b").unwrap(), crate::fit_data::row_for("nemotron-bolt-e4b").unwrap());
    let (g2, g4) = (crate::fit_data::row_for("gemma4-e2b").unwrap(), crate::fit_data::row_for("gemma4-e4b").unwrap());
    assert_eq!((a2.layers, a2.kv_full, a2.kv_local, a2.window), (g2.layers, g2.kv_full, g2.kv_local, g2.window));
    assert_eq!((a4.layers, a4.kv_full, a4.kv_local, a4.window), (g4.layers, g4.kv_full, g4.kv_local, g4.window));
    assert!(e4.size > 5_000_000_000 && e4.desc.contains("could not run it"), "the E4B file is above the 5 GB limit of the development machine and says so");
}

/// Item 10, open question of D323: what happens to a huge model that has an `mmproj` row when the own engine refuses it. Read from the code:
/// the own engine ignores a projector it has no tower for (`load_vision` returns `None` when the model has no image slot, and logs it); the
/// refusal (`err_arch` and the other `UNSUPPORTED_CODES`) makes `fallback::decide` start llama.cpp, whose `start` adds `--mmproj <file>` whenever the
/// file next to the model says `clip.has_vision_encoder` and does NOT retry without it, so a projector llama.cpp cannot read stops the whole model.
/// This test pins the pure parts: the downloaded companion is part of "installed", and the decision for every entry that has a projector row.
#[test]
fn a24_models_with_a_projector_row_fall_back_to_llama_cpp_and_need_the_projector_on_disk() {
    let dir = std::env::temp_dir().join(format!("buriti-a24-mmproj-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut checked = 0;
    for m in MMPROJ {
        let e = find(m.model_id).unwrap_or_else(|| panic!("{}: projector row without an entry", m.model_id));
        // the projector lives next to the model under the name the engines look for
        assert_eq!(mmproj_file(e), format!("{}.mmproj.gguf", e.file.trim_end_matches(".gguf")), "{}", e.id);
        // without the companion the model is not installed, even with every shard on disk
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        match parts_for(e.id) {
            Some(parts) => parts.iter().for_each(|p| std::fs::write(dir.join(p.file), b"x").unwrap()),
            None => std::fs::write(dir.join(e.file), b"x").unwrap(),
        }
        assert!(!is_installed(&dir, e), "{}: the model alone is not installed while the projector is missing", e.id);
        std::fs::write(dir.join(mmproj_file(e)), b"x").unwrap();
        assert!(is_installed(&dir, e), "{}", e.id);
        // the fall-back decision with the own engine's refusal: llama.cpp (the projector then rides along), or the install button
        let refusal = crate::errcode::coded("err_arch", &["kimi-k3"], "unsupported architecture");
        for (installed, want_llama) in [(true, true), (false, false)] {
            let d = decide(&Facts { engine_kind: "native", folder: false, catalog_state: Some(native_state(e)), llama_installed: installed, native_error: Some(&refusal) });
            let expected = if want_llama { Decision::Llama(Reason::Arch("kimi-k3".into())) } else { Decision::NeedInstall(Reason::Arch("kimi-k3".into())) };
            assert_eq!(d, expected, "{}", e.id);
        }
        checked += 1;
    }
    assert!(checked >= 8, "the projector rows are all still there");
    // an entry the own engine never tries (state `no`, here Kimi K3) goes to llama.cpp before any load, by the catalog alone
    let e = find("kimi-k3-q1").unwrap();
    let d = decide(&Facts { engine_kind: "native", folder: false, catalog_state: Some(native_state(e)), llama_installed: true, native_error: None });
    assert_eq!(d, Decision::Llama(Reason::Catalog));
    // the huge entries that DO carry a projector say that images are for llama.cpp only
    for id in ["glm-5.3-flash", "glm-5.3-flash-iq1s", "qwen3.8-flash-next"] {
        let e = find(id).unwrap();
        assert!(e.desc.contains("image encoder (mmproj") && e.desc.contains("only through llama.cpp"), "{id}");
    }
    // the iq1s row of GLM-5.3 Flash is the very file of the Q4 one (same repository, hash read from the Hub tree API on 2026-12-18)
    let (a, b) = (mmproj_for("glm-5.3-flash").unwrap(), mmproj_for("glm-5.3-flash-iq1s").unwrap());
    assert_eq!((a.url, a.size, a.sha256), (b.url, b.size, b.sha256));
    assert_eq!(b.sha256, "922b809664d6a89cc1e40bfeaa63618000edc6651baf4082ce0718a784adf947");
    let _ = std::fs::remove_dir_all(&dir);
}
