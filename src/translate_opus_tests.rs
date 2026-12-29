//! Tests of the list of the Opus-MT models and of what happens to a finished download, on a synthetic folder. The last test needs a real one.

use super::*;
use crate::{
    hfmodel::testkit::tmp_dir,
    native::model::seq2seq::{
        engine::load_model,
        marian::Marian,
        marian_tests::{assert_caught, write_folder, FLOAT},
        run::{Ev, Seq2Seq},
    },
};

fn code(r: Result<ChatMsg, String>) -> String {
    crate::errcode::code_of(&r.err().expect("accepted")).unwrap()
}

fn check_message() {
    let m = find("opus-mt-en-pt").unwrap();
    let ok = message(m, "en", "pt-BR", "  Hi. You?  ", BEAMS).unwrap();
    assert_eq!((ok.role.as_str(), ok.content.as_str()), ("translate:pt-BR:4", "Hi. You?"));
    assert_eq!(message(m, "auto", "pt-PT", "Hi", 1).unwrap().role, "translate:pt-PT:1");
    assert_eq!(code(message(m, "es", "pt-BR", "Hola", 1)), "err_tr_lang_model", "the model does not read Spanish");
    assert_eq!(code(message(m, "en", "es", "Hi", 1)), "err_tr_lang_model");
    assert_eq!(code(message(m, "en", "auto", "Hi", 1)), "err_tr_lang_model");
    for text in ["  ", &"x".repeat(MAX_CHARS + 1)] {
        assert_eq!(code(message(m, "en", "pt-BR", text, 1)), "err_tr_bad_request");
    }
    let both = find("opus-mt-to-romance").unwrap();
    assert_eq!(code(message(both, "pt-PT", "pt-BR", "Oi", 1)), "err_tr_bad_request", "one token for both");
    assert_eq!(code(message(both, "fr", "fr-CA", "Oui", 1)), "err_tr_bad_request");
    assert!(message(both, "pt-BR", "es", "Oi", 1).is_ok());
}

#[test]
fn a71_opus_only_the_direction_of_the_model_is_accepted() {
    check_message();
    assert_caught(15, check_message);
}

#[test]
fn a71_opus_the_list_is_consistent() {
    let codes: Vec<&str> = crate::native::model::seq2seq::langs::LANGS.iter().map(|l| l.0).collect();
    let mut sizes = vec![];
    for m in &MODELS {
        assert!(m.rev.len() == 40 && m.repo.starts_with("Helsinki-NLP/") && crate::download::mlx_folder::plain_folder_id(m.id), "{}", m.id);
        assert_eq!(m.files.map(|f| f.0), ["model.safetensors", "source.spm", "vocab.json", "config.json"]);
        assert!(m.files.iter().all(|f| f.1 > 0 && f.2.len() == 64 && f.2.bytes().all(|c| c.is_ascii_hexdigit())), "{}", m.id);
        assert!(m.from.iter().chain(m.to.iter().map(|t| &t.0)).all(|c| codes.contains(c)), "{}: a code the window does not have", m.id);
        assert!(m.samples.iter().all(|s| m.to.iter().any(|t| t.0 == s.0)), "{}", m.id);
        assert!(m.disk < m.download_size() && m.file().ends_with("/model.gguf"));
        for s in specs(m, Some("http://127.0.0.1:9/")) {
            assert!(s.url.starts_with(&format!("http://127.0.0.1:9/{}/resolve/{}/", m.repo, m.rev)), "{}", s.url);
        }
        assert!(specs(m, None)[0].url.starts_with("https://huggingface.co/Helsinki-NLP/"));
        sizes.push(m.download_size() / 1_000_000);
    }
    assert!(sizes.windows(2).all(|w| w[0] <= w[1]), "smallest first");
    assert!(find("opus-mt-en-pt").unwrap().license().contains("CC-BY 4.0") && find("nothing").is_none());
}

fn check_prepare() {
    let t = tmp_dir("opus-prepare");
    let m = find("opus-mt-en-pt").unwrap();
    let dir = t.path.join(ROOT).join(m.id);
    assert!(list(&t.path).iter().all(|x| !x.installed));
    std::fs::create_dir_all(&dir).unwrap();
    write_folder(&dir, FLOAT, 1);
    assert!(list(&t.path).iter().all(|x| !x.installed), "the downloaded files alone are not an installed model");
    prepare(&dir, m).unwrap();
    let left: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    assert_eq!(left, [FILE], "only the converted file stays");
    let here: Vec<TrModel> = list(&t.path).into_iter().filter(|x| x.installed).collect();
    assert_eq!((here.len(), here[0].id.as_str(), here[0].size), (1, m.id, std::fs::metadata(dir.join(FILE)).unwrap().len()));
    let (got, path) = crate::translate::resolve(&t.path, m.id).unwrap();
    assert!(got.seq2seq && path == m.path(&t.path));
    // the two kinds of Portuguese have their own tokens in the converted file
    let model = Marian::load(&path).unwrap();
    assert!(model.target("pt-BR").unwrap().is_some() && model.target("pt-BR") != model.target("pt-PT") && model.target("en").is_none());
}

#[test]
fn a71_opus_a_download_becomes_one_file() {
    check_prepare();
    assert_caught(16, check_prepare);
}

#[test]
fn a71_opus_a_folder_that_cannot_be_prepared_says_why() {
    let t = tmp_dir("opus-bad");
    write_folder(&t.path, FLOAT, 1);
    // the vocabulary of this folder has no >>eng<<
    let e = prepare(&t.path, find("opus-mt-romance-to").unwrap()).unwrap_err();
    let (code, args, _) = crate::errcode::parse(&e).unwrap();
    assert!(code == "err_opus_convert" && args[0].contains(">>eng<<") && !t.path.join(FILE).exists());
    let e = crate::translate::resolve(&t.path, "opus-mt-en-pt").err().unwrap();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_opus_not_installed"));
}

/// The ids of a sentence per model, from a separate implementation in JavaScript run over the real `source.spm` and `vocab.json` on 2026-12-28 (plain
/// Latin text, which the character map leaves alone).
const REAL_IDS: [(&str, &str, &[u32]); 5] = [
    ("opus-mt-tiny-en-es", "The meeting starts at 9:30 tomorrow.", &[32, 2014, 8290, 77, 950, 30, 2583, 8432, 4]),
    ("opus-mt-tiny-es-en", "El gato duerme en el sof\u{e1}.", &[52, 16811, 24583, 10, 14, 15869, 4]),
    ("opus-mt-en-pt", "The bus was late, so I walked home.", &[49850, 8392, 53804, 29760, 9, 46932, 25876, 53720, 25405, 28]),
    ("opus-mt-romance-to", "O gato dorme no sof\u{e1}. A chuva parou.", &[16253, 30013, 26778, 7753, 34916, 41213, 64, 10469, 23499, 35856, 7055, 64]),
    ("opus-mt-to-romance", "The bus was late, so I walked home.", &[18672, 22749, 44676, 32715, 36, 41221, 14553, 44655, 3899, 30965, 65]),
];

/// `BURITI_OPUS_DIR=<folder with the four files of the model>`, `BURITI_OPUS_ID=<id of the list>`: checks the hashes, converts (the originals
/// stay), checks the ids of one sentence and translates the samples with one and with four beams.
#[test]
#[ignore = "needs the real files of an Opus-MT model"]
fn a71_opus_real_file() {
    let (Ok(dir), Ok(id)) = (std::env::var("BURITI_OPUS_DIR"), std::env::var("BURITI_OPUS_ID")) else { return };
    let (dir, m) = (Path::new(&dir), find(&id).expect("an id of the list"));
    let out = dir.join(FILE);
    if !out.is_file() {
        for (name, size, sha) in m.files {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            assert_eq!(std::fs::metadata(dir.join(name)).unwrap().len(), size, "{name}");
            std::io::copy(&mut std::fs::File::open(dir.join(name)).unwrap(), &mut h).unwrap();
            let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(got, sha, "{name}");
        }
        let t = std::time::Instant::now();
        marian_convert::convert(dir, &out, &marian_convert::Info { name: m.name, license: m.license(), source: &m.page(), targets: m.to }).unwrap();
        println!("converted in {:.1} s: {} MB", t.elapsed().as_secs_f32(), std::fs::metadata(&out).unwrap().len() / 1_000_000);
    }
    let t = std::time::Instant::now();
    let model = Marian::load(&out).unwrap();
    println!("loaded in {:.1} s: {:?}", t.elapsed().as_secs_f32(), model.cfg);
    let (_, text, ids) = REAL_IDS.iter().find(|r| r.0 == id).unwrap();
    assert_eq!(model.tok.encode(text), *ids, "{text}");
    for (c, _) in m.to {
        assert!(model.target(c).is_some(), "{c}");
    }
    drop(model);
    let model = load_model(&out).unwrap();
    let mut wrong = vec![];
    for beams in [1, BEAMS] {
        for (code, text, want) in m.samples {
            let (mut s, t) = (String::new(), std::time::Instant::now());
            let r = model
                .translate(code, text, beams, &mut |e| {
                    if let Ev::Text(x) = e {
                        s.push_str(x);
                    }
                    true
                })
                .unwrap();
            println!("[{code}, {beams} beams] {text}\n  -> {s}\n  {} tokens in {:.2} s, cut: {}", r.out_tokens, t.elapsed().as_secs_f32(), r.cut);
            assert!(!s.trim().is_empty() && !r.cut);
            if beams == BEAMS && !want.is_empty() && s != *want {
                wrong.push(format!("{s:?} instead of {want:?}"));
            }
        }
    }
    // the card used the float model with four beams; this file is Q8_0
    println!("different from the model card: {wrong:?}");
}
