//! A34 (ROADMAP 40, 42, 48, 128, 130): every big model the own engine only tries (experimental) is pinned in one place: it is in
//! `NATIVE_EXPERIMENTAL` and never `native: true`, its text says experimental and names the memory it needs, and its licence string is
//! the one the licence screen (`web/licence.js`) classifies (this test does NOT change a licence; it fails when a row drifts).
//! Planted defects of the TEST data path (`BURITI_PLANT_A34_MODELS=<n>`, read only under `cfg(test)`): 1 turns `native` on for the first
//! row, 2 removes the word experimental from the text of the first row, 3 removes the first row from the experimental list view,
//! 4 changes the licence string the assertion reads for Qwen3.8 Flash Next.
use super::*;

fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A34_MODELS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// (id, licence string exactly as in the catalog, true when the licence limits some use and the screen must show the limit)
const ROWS: &[(&str, &str, bool)] = &[
    ("qwen3.8-27b", "Apache 2.0", false),
    ("qwen3.8-27b-q2", "Apache 2.0", false),
    ("qwen3.8-flash-next", "Qwen Community 1.0", true),
    ("devstral-small-2-24b", "Apache 2.0", false),
    ("devstral-small-2-24b-q3", "Apache 2.0", false),
    ("laguna-s-2.1", "OpenMDW-1.1", false),
    ("laguna-s-2.1-iq1s", "OpenMDW-1.1", false),
    ("laguna-xs-2.1", "OpenMDW-1.1", false),
    ("laguna-xs-2.1-iq1s", "OpenMDW-1.1", false),
    ("qwen3-coder-next", "Apache 2.0", false),
    ("qwen3-coder-next-iq1s", "Apache 2.0", false),
    ("qwen4-35b-a3b", "Apache 2.0", false),
    ("qwen4-35b-a3b-iq2", "Apache 2.0", false),
    ("qwen4-35b-a3b-iq1s", "Apache 2.0", false),
    ("glm-5.3-iq1s", "GLM-5.3 (MIT-style)", true),
    ("glm-5.3-flash", "MIT", false),
    ("glm-5.3-flash-iq1s", "MIT", false),
    ("deepseek-v2-lite-chat", "DeepSeek Model License (use restrictions)", true),
    ("deepseek-coder-v2-lite", "DeepSeek Model License (use restrictions)", true),
    ("qwen-sea-lion-v5-9b", "MIT", false),
    ("gpt-oss-20b", "Apache 2.0", true), // the usage policy is attached by id in web/licence.js (LIC_BY_ID)
    ("muse-glimmer-1.5-30b", "Apache 2.0 + usage policy", true),
    ("muse-glimmer-1.5-30b-iq3s", "Apache 2.0 + usage policy", true),
    ("muse-glimmer-1.5-30b-iq2xs", "Apache 2.0 + usage policy", true),
    ("nemotron-labs-cascade-3", "OpenMDW 1.1", false),
    ("nemotron-labs-cascade-3-q4-0", "OpenMDW 1.1", false),
    ("nemotron-bolt-e2b", "OpenMDW 1.1", false),
    ("nemotron-bolt-e4b", "OpenMDW 1.1", false),
];

#[test]
fn a34_big_experimental_rows_say_experimental_name_their_memory_and_keep_their_licence() {
    for (i, (id, lic, _limits)) in ROWS.iter().enumerate() {
        let e = find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        let native = e.native || (plant() == 1 && i == 0);
        let listed = NATIVE_EXPERIMENTAL.contains(&e.id) && !(plant() == 3 && i == 0);
        let desc = if plant() == 2 && i == 0 { e.desc.to_lowercase().replace("experimental", "") } else { e.desc.to_string() };
        assert!(!native, "{id}: native: true needs a real comparison with llama.cpp");
        assert!(listed, "{id}: must be in NATIVE_EXPERIMENTAL so the own engine is tried");
        assert_eq!(native_state(e), "experimental", "{id}");
        assert!(desc.to_lowercase().contains("experimental"), "{id}: the text must say experimental");
        assert!(desc.contains("GB"), "{id}: the text must name the size or the memory it needs");
        assert!(e.min_ram_gb >= 6, "{id}: the memory estimate is missing");
        let want = if plant() == 4 && *id == "qwen3.8-flash-next" { "Apache 2.0" } else { *lic };
        assert_eq!(e.license, want, "{id}: licence string changed; web/licence.js and the notices must be re-read");
        assert!(!e.non_commercial, "{id}");
        assert!(!desc.contains("runs only through llama.cpp"), "{id}: stale wording (the own engine tries it first)");
    }
}

/// The rows that carry a limit state it in the text or are classified by `web/licence.js` (the screen shows the badge and the notice).
#[test]
fn a34_licence_limits_are_stated_where_the_screen_cannot_derive_them() {
    // the Qwen and GLM clauses are written in the text (pinned also by the older catalog tests)
    assert!(find("qwen3.8-flash-next").unwrap().desc.contains("Model-as-a-Service"));
    assert!(find("glm-5.3-iq1s").unwrap().desc.contains("security review"));
    assert!(find("muse-glimmer-1.5-30b").unwrap().desc.contains("Usage Policy"));
    // every row marked as limiting has a licence string that is not a plain permissive one
    for (id, lic, limits) in ROWS {
        let plain = matches!(*lic, "Apache 2.0" | "MIT" | "OpenMDW-1.1" | "OpenMDW 1.1");
        if *limits && *id != "gpt-oss-20b" {
            assert!(!plain, "{id}: marked as limiting but the licence string is a plain one");
        }
    }
}
