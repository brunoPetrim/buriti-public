//! ROADMAP 90. Planted defects: `BURITI_PLANT_A69_EVALS=1..8` (list in `evals.rs`), each one fails a test here.

use super::{super::{api::TEST_BACKEND, http_tests::{call, call_h, code_in, rig}, Answer, HTTP_SERIAL}, *};
use Verdict::{Check, Right, Wrong};

#[test]
fn a69_evals_reads_the_list_people_paste() {
    let (c, bad) = parse(
        "Qual a capital do estado de Pernambuco, no Brasil? Resposta: Recife\r\n\r\n# a note\nQuem é o presidente? Resposta Lula\nName the capital of France => Paris | City of Light\n¿Cuánto es 2 + 2? 4\n\
         What does a ? mean? Answer: a question\nNo answer here?\nJust a sentence\nAre you sure? Resposta:\n日本の首都は？ 答え：東京\nभारत की राजधानी? उत्तर: दिल्ली\nរាជធានីបារាំង? ចម្លើយ: ប៉ារីស",
    );
    let v: Vec<(&str, &str)> = c.iter().map(|c| (c.question.as_str(), c.expected.as_str())).collect();
    assert_eq!(
        v,
        [
            ("Qual a capital do estado de Pernambuco, no Brasil?", "Recife"),
            ("Quem é o presidente?", "Lula"),
            ("Name the capital of France", "Paris | City of Light"),
            ("¿Cuánto es 2 + 2?", "4"),
            ("What does a ? mean?", "a question"),
            ("日本の首都は？", "東京"),
            ("भारत की राजधानी?", "दिल्ली"),
            ("រាជធានីបារាំង?", "ប៉ារីស"),
        ]
    );
    assert_eq!(bad, ["No answer here?", "Just a sentence", "Are you sure? Resposta:"].map(String::from));
}

#[test]
fn a69_evals_numbers_have_one_form() {
    for (a, b) in [("180,00", "180"), ("180.00", "180"), ("1.500", "1500"), ("1,500", "1500"), ("1.234,56", "1234.56"), ("1,234.56", "1234.56"), ("0.125", "0.125"), ("0,5", "0.5"), ("1.000.000", "1000000"), ("007", "7"), ("0", "0"), ("3.14", "3.14")] {
        assert_eq!(number(a), b, "{a}");
    }
    assert_eq!(words("R$ 180,00."), ["r", "180"]);
    assert_eq!(words("40cm² = 40 cm^2"), ["40", "cm2", "40", "cm2"]);
}

#[test]
fn a69_evals_the_verdict() {
    let j = |e: &str, a: &str| judge("Pergunta?", e, a);
    // the expected answer is there, whatever the accents, the case, the order and the form of the number
    for (e, a) in [
        ("Recife", "A capital de Pernambuco é **Recife**."),
        ("Lei Áurea.", "Foi a lei aurea, de 1888"),
        ("Salvador, na Bahia.", "A Bahia teve a primeira capital: Salvador."),
        ("Luis Inácio Lula da Silva", "O presidente é Luiz Inácio Lula da Silva."),
        ("R$ 180,00", "O produto custa agora 180 reais."),
        ("40 cm²", "5 x 8 = 40cm²"),
        ("20", "25% de 80 é 20."),
        ("Pentágono", "<think>quadrado? hexágono?</think>É um pentágono."),
        ("Paris | City of Light", "the city of light"),
        ("東京", "答えは東京です"),
        ("दिल्ली", "भारत की राजधानी दिल्ली है।"),
    ] {
        assert_eq!(j(e, a), Right, "{e} / {a}");
    }
    // part of it, or a number in words: the person looks
    for (e, a) in [("Salvador, na Bahia.", "Foi Salvador."), ("40 cm²", "A área é 40."), ("8", "Ela fica com oito chocolates."), ("Yuri Gagarin", "Gagarin")] {
        assert_eq!(j(e, a), Check, "{e} / {a}");
    }
    for (e, a) in [("Recife", "Olinda"), ("8", "Ela fica com 6."), ("20", "200"), ("1906", "Em 1907."), ("Recife", ""), ("Recife", "<think>Recife</think>Olinda"), ("Rio", "Riomar")] {
        assert_eq!(j(e, a), Wrong, "{e} / {a}");
    }
    assert_eq!(judge("Brasília é a capital?", "Brasília", "Sobre Brasília, não sei."), Check, "the answer was already in the question");
}

struct Fake {
    seen: Mutex<Vec<(String, String)>>,
    restored: Mutex<Vec<String>>,
    slow: AtomicBool,
}

#[async_trait::async_trait]
impl Backend for Fake {
    async fn loaded(&self) -> Option<String> {
        Some("b.gguf".into())
    }
    async fn answer(&self, model: &str, p: &Params, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        self.seen.lock().unwrap().push((model.into(), p.prompt.clone()));
        on_loaded(7);
        assert_eq!((p.temperature, p.system.as_str()), (0.0, "Be short."));
        while self.slow.load(Ordering::SeqCst) {
            if cancel.load(Ordering::SeqCst) {
                return Err(CANCELLED.into());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if model == "a.gguf" && p.prompt.contains("slow") {
            return Err(coded("err_cmp_timeout", &[], "late"));
        }
        if model == "a.gguf" && p.prompt.contains("broken") {
            return Err("boom".into());
        }
        Ok(Answer { text: "It is <b>Paris</b>".into(), tokens: 3, first_token_ms: Some(1), total_ms: 20 })
    }
    async fn restore(&self, model: &str) -> Result<(), String> {
        self.restored.lock().unwrap().push(model.into());
        Ok(())
    }
}

#[tokio::test]
async fn a69_evals_through_http() {
    let _serial = HTTP_SERIAL.lock().await;
    let r = rig().await;
    let fake = Arc::new(Fake { seen: Mutex::default(), restored: Mutex::default(), slow: AtomicBool::new(false) });
    *TEST_BACKEND.lock().unwrap() = Some(fake.clone());
    let wait = |want: &'static [&'static str]| {
        let r = &r;
        async move {
            for _ in 0..300 {
                let (_, v) = call(r, "GET", "/compare/evals/run", None).await;
                if want.contains(&v["run"]["status"].as_str().unwrap_or("")) && !any_running() {
                    return v["run"].clone();
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            panic!("never {want:?}");
        }
    };
    // only the owner
    for (m, p) in [("GET", "/compare/evals"), ("PUT", "/compare/evals"), ("GET", "/compare/evals/run"), ("POST", "/compare/evals/run"), ("POST", "/compare/evals/cancel"), ("POST", "/compare/evals/mark")] {
        let (code, v) = call_h(&r, m, p, Some(json!({ "run": 1, "side": 0, "row": 0, "verdict": "right" })), true).await;
        assert_eq!((code, code_in(&v).as_str()), (403, "err_cmp_owner"), "{m} {p}");
    }
    // the list is kept as it was typed
    let text = "Capital of France? Paris\nA slow one? Paris\nCapital of Spain? Madrid\nnothing";
    let (code, v) = call(&r, "PUT", "/compare/evals", Some(json!({ "text": text }))).await;
    assert_eq!((code, v["cases"].as_array().unwrap().len(), &v["bad"]), (200, 3, &json!(["nothing"])));
    assert_eq!(call(&r, "GET", "/compare/evals", None).await.1["text"], text);
    let (code, v) = call(&r, "PUT", "/compare/evals", Some(json!({ "text": "a? b\n".repeat(MAX_QUESTIONS + 1) }))).await;
    assert_eq!((code, code_in(&v).as_str()), (400, "err_ev_many"));
    // refused starts
    let body = |models: &[&str], text: &str| Some(json!({ "models": models, "text": text, "system": "Be short." }));
    for (b, code) in [(body(&[], text), "err_ev_pick"), (body(&["a.gguf", "b.gguf", "c.gguf"], text), "err_ev_pick"), (body(&["x.gguf"], text), "err_cmp_model"), (body(&["a.gguf"], "nothing"), "err_ev_none")] {
        let (_, v) = call(&r, "POST", "/compare/evals/run", b).await;
        assert_eq!(code_in(&v), code);
    }
    // two models; a slow answer loses one question only
    assert_eq!(call(&r, "POST", "/compare/evals/run", body(&["a.gguf", "b.gguf"], text)).await.0, 200);
    let v = wait(&["done", "failed"]).await;
    let verdicts = |v: &Value, s: usize| v["sides"][s]["rows"].as_array().unwrap().iter().map(|r| r["verdict"].as_str().unwrap_or("-").to_string()).collect::<Vec<_>>();
    assert_eq!((verdicts(&v, 0), verdicts(&v, 1)), (vec!["right".into(), "-".into(), "wrong".into()], vec!["right".into(), "right".into(), "wrong".into()]));
    assert_eq!((v["status"].as_str(), v["sides"][0]["load_ms"].as_u64()), (Some("failed"), Some(7)));
    assert_eq!(*fake.restored.lock().unwrap(), ["b.gguf"]);
    assert!(fake.seen.lock().unwrap().iter().all(|(_, q)| q.ends_with('?')), "the model never sees the expected answer");
    // the person has the last word
    let id = v["run"].as_u64().unwrap();
    let (code, m) = call(&r, "POST", "/compare/evals/mark", Some(json!({ "run": id, "side": 0, "row": 2, "verdict": "right" }))).await;
    assert_eq!((code, &m["run"]["sides"][0]["rows"][2]["verdict"], &m["run"]["sides"][0]["rows"][2]["by_person"]), (200, &json!("right"), &json!(true)));
    for (run, row) in [(id + 1, 0), (id, 9), (id, 1)] {
        assert_eq!(call(&r, "POST", "/compare/evals/mark", Some(json!({ "run": run, "side": 0, "row": row, "verdict": "right" }))).await.0, 400);
    }
    // a model that breaks is not asked again; the other one still answers
    fake.seen.lock().unwrap().clear();
    call(&r, "POST", "/compare/evals/run", body(&["a.gguf", "b.gguf"], "A broken one? Paris\nCapital of France? Paris")).await;
    let v = wait(&["failed"]).await;
    assert_eq!((v["sides"][0]["rows"][1]["status"].as_str(), v["sides"][1]["status"].as_str()), (Some("cancelled"), Some("done")));
    assert_eq!(fake.seen.lock().unwrap().iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>(), ["a.gguf", "b.gguf", "b.gguf"]);
    // busy for the others while it runs, and it can be cancelled
    fake.slow.store(true, Ordering::SeqCst);
    assert_eq!(call(&r, "POST", "/compare/evals/run", body(&["a.gguf"], text)).await.0, 200);
    assert!(super::super::api::any_running());
    assert_eq!(call(&r, "POST", "/compare/evals/run", body(&["a.gguf"], text)).await.0, 409);
    call(&r, "POST", "/compare/evals/cancel", None).await;
    let v = wait(&["cancelled"]).await;
    assert!(v["sides"][0]["rows"].as_array().unwrap().iter().all(|r| r["status"] == "cancelled"));
    *TEST_BACKEND.lock().unwrap() = None;
    let _ = std::fs::remove_dir_all(&r.dir);
}
