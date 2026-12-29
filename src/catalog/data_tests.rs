//! The rows of `data.json`: what the program read is what the tools read (one hash over every field), the real file has no problem, and every rule bites.

use super::*;
use sha2::{Digest, Sha256};

/// Every field of every row in a fixed text; the same text as `canon` of tools/catalog-data.js.
fn canon(d: &Data) -> String {
    fn row(kind: &str, fields: &[(&str, String)], out: &mut String) {
        out.push_str(kind);
        for (k, v) in fields {
            out.push('\u{1f}');
            out.push_str(k);
            out.push('=');
            out.push_str(v);
        }
        out.push('\n');
    }
    let s = |v: &str| v.to_string();
    let mut out = String::new();
    for m in d.models {
        // taken apart on purpose: a new field of the struct does not compile until it is in this list
        let CatalogEntry { id, name, desc, file, url, size, sha256, min_ram_gb, native, provider, released, params, ctx_k, license, non_commercial, langs, english_best, thinking, coding, embedding, translation, rerank, decision } = m;
        row(
            "model",
            &[
                ("id", s(id)),
                ("name", s(name)),
                ("desc", s(desc)),
                ("file", s(file)),
                ("url", s(url)),
                ("size", size.to_string()),
                ("sha256", s(sha256)),
                ("min_ram_gb", min_ram_gb.to_string()),
                ("native", native.to_string()),
                ("provider", s(provider)),
                ("released", s(released)),
                ("params", s(params)),
                ("ctx_k", ctx_k.to_string()),
                ("license", s(license)),
                ("non_commercial", non_commercial.to_string()),
                ("langs", s(langs)),
                ("english_best", english_best.to_string()),
                ("thinking", thinking.to_string()),
                ("coding", coding.to_string()),
                ("embedding", embedding.to_string()),
                ("translation", translation.to_string()),
                ("rerank", rerank.to_string()),
                ("decision", decision.to_string()),
            ],
            &mut out,
        );
    }
    for m in d.mmproj {
        row("mmproj", &[("model_id", s(m.model_id)), ("url", s(m.url)), ("size", m.size.to_string()), ("sha256", s(m.sha256)), ("audio_languages", m.audio_languages.join(","))], &mut out);
    }
    for m in d.splits {
        row("split", &[("model_id", s(m.model_id))], &mut out);
        for p in m.parts {
            row("part", &[("file", s(p.file)), ("url", s(p.url)), ("size", p.size.to_string()), ("sha256", s(p.sha256))], &mut out);
        }
    }
    for id in d.native_experimental {
        row("experimental", &[("id", s(id))], &mut out);
    }
    for id in d.audio_without_language_list {
        row("audio_without_language_list", &[("id", s(id))], &mut out);
    }
    for t in d.tried {
        let p = |v: [u32; 2]| format!("{},{}", v[0], v[1]);
        let Tried { model_id, set, date, runs, files, sums, sheet, missing, calls, mistake } = t;
        row(
            "tried",
            &[("model_id", s(model_id)), ("set", set.to_string()), ("date", s(date)), ("runs", runs.to_string()), ("files", p(*files)), ("sums", p(*sums)), ("sheet", p(*sheet)), ("missing", p(*missing)), ("calls", p(*calls)), ("mistake", s(mistake))],
            &mut out,
        );
    }
    out
}

fn hash(d: &Data) -> String {
    Sha256::digest(canon(d).as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn a69_p5_the_program_reads_what_the_tools_read() {
    let want = std::fs::read_to_string(crate::embed::repo_root().join("src/catalog/rows-hash.txt")).unwrap();
    assert_eq!(hash(get()), want.trim(), "after an edit of data.json run: node tools/catalog-data.js stamp");
}

#[test]
fn a69_p5_the_real_catalog_has_no_problem() {
    let d = get();
    assert_eq!(problems(d), Vec::<String>::new());
    assert!(d.models.len() > 100 && d.mmproj.len() >= 10 && d.splits.len() >= 10 && d.native_experimental.len() > 50);
    // the public lists are these rows
    assert!(std::ptr::eq(&super::super::CATALOG[0], &d.models[0]) && super::super::SPLITS.len() == d.splits.len());
    assert!(dev_start().unwrap().starts_with("[dev] BURITI_NO_EMBED"));
}

/// A small catalog: a plain model, an audio one with its encoder, a split one; `edit` changes the text before it is read.
fn small(edit: impl Fn(String) -> String) -> Result<Vec<String>, String> {
    small_data(edit).map(|d| problems(&d))
}
fn small_data(edit: impl Fn(String) -> String) -> Result<Data, String> {
    let (a, b, c) = ("a".repeat(64), "b".repeat(64), "c".repeat(64));
    let m = |id: &str, size: u32, sha: &str| {
        format!(
            r#"{{"id":"{id}","name":"N","desc":"D","file":"{id}.gguf","url":"https://h.example/{id}.gguf","size":{size},"sha256":"{sha}","min_ram_gb":2,"native":true,"provider":"P","released":"2026-01","params":"1B","ctx_k":32,"license":"MIT","non_commercial":false,"langs":"1","english_best":false,"thinking":true,"coding":false,"embedding":false,"translation":false,"rerank":false,"decision":false,"note":"why {id}"}}"#
        )
    };
    let text = format!(
        r#"{{"models":[{},{},{}],"mmproj":[{{"model_id":"two","url":"https://h.example/e.gguf","size":3,"sha256":"{c}","audio_languages":["en","pt"]}}],"splits":[{{"model_id":"big","parts":[{{"file":"big.gguf","url":"https://h.example/big.gguf","size":4,"sha256":"{b}"}},{{"file":"big2.gguf","url":"https://h.example/big2.gguf","size":6,"sha256":"{c}"}}]}}],"native_experimental":[{{"id":"two","note":"n"}}],"audio_without_language_list":[],"tried":[{{"model_id":"one","set":1,"date":"2026-12-28","runs":2,"files":[3,4],"sums":[1,4],"sheet":[0,0],"missing":[2,2],"calls":[2,2],"mistake":"wrong_sum"}}]}}"#,
        m("one", 5, &a),
        m("two", 5, &a),
        m("big", 10, &b)
    );
    parse(&edit(text))
}

#[test]
fn a69_p5_a_small_catalog_is_read_and_its_notes_are_accepted() {
    assert_eq!(small(|t| t), Ok(vec![]));
    let d = small_data(|t| t).unwrap();
    assert!(d.tried.len() == 1 && d.tried[0].files == [3, 4] && d.tried[0].mistake == "wrong_sum");
    assert!(canon(&d).ends_with("tried\u{1f}model_id=one\u{1f}set=1\u{1f}date=2026-12-28\u{1f}runs=2\u{1f}files=3,4\u{1f}sums=1,4\u{1f}sheet=0,0\u{1f}missing=2,2\u{1f}calls=2,2\u{1f}mistake=wrong_sum\n"));
}

#[test]
fn a69_p5_an_unknown_a_missing_and_a_repeated_field_are_errors() {
    for (from, to, says) in [
        (r#""thinking":true"#, r#""thinking":true,"thinkin":true"#, "unknown field"),
        (r#""non_commercial":false,"#, "", "missing field"),
        (r#""native":true"#, r#""native":true,"native":true"#, "duplicate field"),
        (r#""native":true"#, r#""native":"yes""#, "invalid type"),
        (r#""size":5"#, r#""size":-5"#, "invalid value"),
        (r#""audio_languages":["en","pt"]"#, r#""audio_languages":["en","pt"],"lang":1"#, "unknown field"),
        (r#""model_id":"big","#, "", "missing field"),
        (r#""models":"#, r#""modles":"#, "unknown field"),
    ] {
        let e = small(|t| {
            assert!(t.contains(from), "{from}");
            t.replacen(from, to, 1)
        })
        .expect_err(to);
        assert!(e.contains(says) && e.starts_with("src/catalog/data.json"), "{to}: {e}");
    }
}

#[test]
fn a69_p5_every_rule_finds_its_mistake() {
    let (a, b) = ("a".repeat(64), "b".repeat(64));
    for (from, to, says) in [
        (r#""id":"two""#.to_string(), r#""id":"one""#.to_string(), "the id one appears twice"),
        ("two.gguf\",\"url\"".into(), "one.gguf\",\"url\"".into(), "the file one.gguf appears twice"),
        (a.clone(), a[1..].to_string(), "one: sha256"),
        (a.clone(), a.to_uppercase(), "one: sha256"),
        ("https://h.example/one".into(), "http://h.example/one".into(), "one: the url is not https"),
        ("https://h.example/e.gguf".into(), "http://h.example/e.gguf".into(), "mmproj two: the url is not https"),
        (r#""size":3"#.into(), r#""size":0"#.into(), "mmproj two: no size"),
        (r#""size":6"#.into(), r#""size":7"#.into(), "big: the parts do not add up"),
        (r#""file":"big2.gguf""#.into(), r#""file":"../big2.gguf""#.into(), "big part 2: not a plain file name"),
        (format!(r#"big.gguf","size":4,"sha256":"{b}"#), format!(r#"big.gguf","size":4,"sha256":"{a}"#), "big: the first part is not the file of the row"),
        (r#"[{"id":"two","note":"n"}]"#.into(), r#"[{"id":"three"}]"#.into(), "native_experimental: three is not a model"),
        (r#""audio_without_language_list":[]"#.into(), r#""audio_without_language_list":[{"id":"two"},{"id":"two"}]"#.into(), "audio_without_language_list two appears twice"),
        (r#""files":[3,4]"#.into(), r#""files":[5,4]"#.into(), "tried one: the date or the numbers"),
        (r#""date":"2026-12-28""#.into(), r#""date":"28/12/2026""#.into(), "tried one: the date or the numbers"),
        (r#""runs":2"#.into(), r#""runs":0"#.into(), "tried one: the date or the numbers"),
        (r#""mistake":"wrong_sum""#.into(), r#""mistake":"clumsy""#.into(), "tried one: unknown mistake clumsy"),
        (r#""model_id":"one""#.into(), r#""model_id":"three""#.into(), "tried: three is not a model"),
    ] {
        let p = small(|t| {
            assert!(t.contains(&from), "{from}");
            t.replacen(&from, &to, 1)
        })
        .unwrap();
        assert!(p.iter().any(|x| x.starts_with(says)), "{says}: {p:?}");
    }
}
