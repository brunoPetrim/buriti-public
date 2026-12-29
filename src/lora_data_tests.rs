//! Tests of the LoRA data pipeline (A24-LORAP1). Pure: no model, no network, no tokenizer. Planted bugs (`BURITI_PLANT_A24_LORAP1=<n>`,
//! see `lora_data::plant`) and the test that must fail with each:
//!   1 the CSV header is read as data            -> csv_header_is_detected_by_names_and_not_invented
//!   2 duplicates are kept                       -> duplicates_are_removed_and_counted
//!   3 the validation list is always empty       -> the_split_is_disjoint_covers_all_and_follows_the_ten_percent_rule
//!   4 the split ignores the seed                -> the_split_is_deterministic_for_a_seed_and_changes_with_it
//!   5 an example without an assistant answer is kept -> jsonl_both_shapes_roles_and_bad_lines
//!   6 the cap of examples is not applied        -> caps_cut_the_examples_the_size_and_the_text
//!   7 the text example loses half of its tail   -> text_chunks_lose_nothing_and_make_continuation_examples
//!   8 the trailing question without an answer of a saved chat is kept -> saved_chats_become_conversations_that_end_with_an_answer
//!   9 a long text is not cut                    -> caps_cut_the_examples_the_size_and_the_text

use super::*;

fn caps() -> Caps {
    Caps::default()
}

fn ok(kind: &str, text: &str) -> Parsed {
    parse(kind, text, &caps()).unwrap_or_else(|e| panic!("{kind}: {e:?}"))
}

fn codes(p: &Parsed) -> Vec<&'static str> {
    p.warnings.iter().map(|w| w.code).collect()
}

#[test]
fn jsonl_both_shapes_roles_and_bad_lines() {
    let text = [
        r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello!"}]}"#,
        r#"{"prompt":"Two plus two?","completion":"Four."}"#,
        r#"{"instruction":"Name a colour","response":"Red."}"#,
        r#"{"messages":[{"role":"human","content":"Q"},{"role":"gpt","content":[{"type":"text","text":"A part"},{"type":"text","text":"B part"}]}]}"#,
        "",
        "this is not json",
        r#"{"messages":[{"role":"user","content":"only a question"}]}"#,
        r#"{"messages":[{"role":"tool","content":"x"},{"role":"assistant","content":"y"}]}"#,
        r#"{"messages":[{"role":"user"}]}"#,
        r#"[1,2,3]"#,
        r#"{"prompt":"","completion":"orphan answer"}"#,
        r#"{"prompt":"Q?","completion":"   "}"#,
    ]
    .join("\n");
    let p = ok("jsonl", &text);
    let prompts: Vec<String> = p.examples.iter().map(|e| e.prompt()).collect();
    let answers: Vec<String> = p.examples.iter().map(|e| e.answer()).collect();
    assert_eq!(prompts, vec!["Hi", "Two plus two?", "Name a colour", "Q"]);
    assert_eq!(answers, vec!["Hello!", "Four.", "Red.", "A part\nB part"]);
    assert_eq!(p.examples[0].msgs[0].role, "system");
    assert_eq!(p.examples[3].msgs[0].role, "user");
    assert_eq!(p.examples[3].msgs[1].role, "assistant");
    // every example has an assistant answer (an example with none cannot teach anything)
    assert!(p.examples.iter().all(|e| e.msgs.iter().any(|m| m.role == "assistant")), "an example without an answer was kept");
    let c = codes(&p);
    assert!(c.contains(&"bad_rows") && c.contains(&"bad_roles") && c.contains(&"empty_answers"), "{c:?}");
    let bad = p.warnings.iter().find(|w| w.code == "bad_rows").unwrap();
    assert_eq!(bad.vars["first"], 6, "the first bad line is line 6");
    assert!(bad.vars["n"].as_u64().unwrap() >= 3);
    assert_eq!(bad.text_key, "lora_warn_bad_rows");
}

#[test]
fn jsonl_with_nothing_usable_is_an_error_with_a_code() {
    let e = parse("jsonl", "garbage\n{\"a\":1}\n", &caps()).unwrap_err();
    assert_eq!(e.code, "err_lora_data_empty");
    let e = parse("zip", "x", &caps()).unwrap_err();
    assert_eq!(e.code, "err_lora_data_kind");
    let e = parse("text", "", &caps()).unwrap_err();
    assert_eq!(e.code, "err_lora_data_empty");
}

#[test]
fn csv_header_is_detected_by_names_and_not_invented() {
    // a header, columns in the other order: picked by name
    let p = ok("csv", "answer,question\nFour.,Two plus two?\nRed.,Name a colour\n");
    assert_eq!(p.examples.len(), 2);
    assert_eq!(p.examples[0].prompt(), "Two plus two?");
    assert_eq!(p.examples[0].answer(), "Four.");
    // no header: the first row is data and the first column is the prompt
    let p = ok("csv", "What is 2+2?,Four\nWhat is 3+3?,Six\n");
    assert_eq!(p.examples.len(), 2);
    assert_eq!(p.examples[0].prompt(), "What is 2+2?");
    // the header words of other languages
    let p = ok("csv", "pergunta;resposta\nOi?;Olá!\n");
    assert_eq!(p.examples.len(), 1);
    assert_eq!(p.examples[0].answer(), "Olá!");
    // a header with more columns: the two named ones are used
    let p = ok("csv", "id,prompt,notes,completion\n1,Q1,x,A1\n2,Q2,y,A2\n");
    assert_eq!(p.examples.iter().map(|e| e.prompt()).collect::<Vec<_>>(), vec!["Q1", "Q2"]);
    assert_eq!(p.examples.iter().map(|e| e.answer()).collect::<Vec<_>>(), vec!["A1", "A2"]);
}

#[test]
fn csv_delimiters_quotes_line_breaks_and_short_rows() {
    assert_eq!(detect_delimiter("a;b;c\n"), ';');
    assert_eq!(detect_delimiter("a\tb\n"), '\t');
    assert_eq!(detect_delimiter("a,b;c\n"), ',');
    assert_eq!(detect_delimiter("\"a;b;c\",d\n"), ',', "a delimiter inside quotes does not count");
    let rows = csv_rows("a,\"b,\"\"c\"\"\nd\",e\r\nf,g\n", ',');
    assert_eq!(rows, vec![vec!["a".to_string(), "b,\"c\"\nd".to_string(), "e".to_string()], vec!["f".to_string(), "g".to_string()]]);
    // blank lines are skipped, a last row without a final newline is kept
    assert_eq!(csv_rows("a,b\n\n\nc,d", ',').len(), 2);
    let p = ok("csv", "question,answer\nQ1,A1\nonly one cell\nQ3,A3\n");
    assert_eq!(p.examples.len(), 2);
    let w = p.warnings.iter().find(|w| w.code == "bad_rows").expect("a short row is counted");
    assert_eq!(w.vars["n"], 1);
    // an empty prompt is a bad row, an empty answer an empty answer
    let p = ok("csv", "question,answer\n,A1\nQ2,\nQ3,A3\n");
    assert_eq!(p.examples.len(), 1);
    assert!(codes(&p).contains(&"bad_rows") && codes(&p).contains(&"empty_answers"));
}

#[test]
fn text_chunks_lose_nothing_and_make_continuation_examples() {
    let para = |n: usize| (0..n).map(|i| format!("word{i}")).collect::<Vec<_>>().join(" ");
    let text = format!("{}\n\n{}\n\n{}\r\n\r\n{}", para(60), para(40), para(300), para(55));
    let chunks = chunks_of(&text, 600);
    let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    let joined: Vec<String> = chunks.iter().flat_map(|c| words(c)).collect();
    assert_eq!(joined, words(&text), "the chunks hold exactly the words of the text, in order");
    assert!(chunks.iter().all(|c| c.chars().count() <= 600), "a chunk is longer than the limit: {:?}", chunks.iter().map(|c| c.len()).collect::<Vec<_>>());
    assert!(chunks.len() >= 4);
    // a continuation example: the prompt is the instruction plus the beginning, the answer the rest; nothing is lost
    let ex = text_examples(&text, 600);
    assert!(!ex.is_empty());
    let mut rebuilt: Vec<String> = Vec::new();
    for e in &ex {
        assert_eq!(e.msgs.len(), 2);
        assert_eq!(e.msgs[0].role, "user");
        assert!(e.msgs[0].content.starts_with(CONTINUE_PROMPT));
        let head = e.msgs[0].content.trim_start_matches(CONTINUE_PROMPT).trim().to_string();
        rebuilt.extend(words(&head));
        rebuilt.extend(words(&e.msgs[1].content));
        assert!(head.chars().count() >= 20 && e.msgs[1].content.chars().count() >= 20);
    }
    assert_eq!(rebuilt, joined, "the head and the tail of the examples together are the whole text");
    // a text with no spaces at all and a very short text do not loop or panic
    let blob = "x".repeat(5000);
    assert!(chunks_of(&blob, 600).iter().all(|c| c.len() <= 600));
    assert!(text_examples("too short", 600).is_empty());
    let p = ok("text", &text);
    assert_eq!(p.examples.len(), text_examples(&text, CHUNK_CHARS).len(), "the loader chunks with CHUNK_CHARS");
}

#[test]
fn duplicates_are_removed_and_counted() {
    let line = r#"{"prompt":"Q","completion":"A"}"#;
    let other = r#"{"prompt":"Q2","completion":"A"}"#;
    let p = ok("jsonl", &format!("{line}\n{other}\n{line}\n{line}\n"));
    assert_eq!(p.examples.len(), 2, "the repeated example must be removed");
    let w = p.warnings.iter().find(|w| w.code == "duplicates").expect("a duplicates warning");
    assert_eq!(w.vars["n"], 2);
    // the same text with a different role order is another example
    assert_ne!(example_hash(&p.examples[0]), example_hash(&p.examples[1]));
}

#[test]
fn caps_cut_the_examples_the_size_and_the_text() {
    let small = Caps { max_bytes: 1 << 20, max_examples: 3, max_item_chars: 20 };
    let lines: Vec<String> = (0..10).map(|i| format!(r#"{{"prompt":"Question number {i}","completion":"{}"}}"#, "a".repeat(50))).collect();
    let p = parse("jsonl", &lines.join("\n"), &small).unwrap();
    assert_eq!(p.examples.len(), 3, "only max_examples are kept");
    assert!(codes(&p).contains(&"capped"));
    assert!(p.examples.iter().all(|e| e.answer().chars().count() <= 20), "a long text must be cut to max_item_chars");
    let t = p.warnings.iter().find(|w| w.code == "truncated").expect("a truncation warning");
    assert!(t.vars["n"].as_u64().unwrap() >= 3 && t.vars["max"] == 20);
    // cut on a character boundary (multibyte text does not panic)
    let multi = format!(r#"{{"prompt":"Q","completion":"{}"}}"#, "\u{e9}\u{1f600}".repeat(30));
    let p = parse("jsonl", &multi, &small).unwrap();
    assert_eq!(p.examples[0].answer().chars().count(), 20);
    // the size cap is an error with the limit in it
    let tiny = Caps { max_bytes: 10, max_examples: 10, max_item_chars: 10 };
    let e = parse("text", "this is longer than ten bytes", &tiny).unwrap_err();
    assert_eq!(e.code, "err_lora_data_big");
}

#[test]
fn the_split_is_disjoint_covers_all_and_follows_the_ten_percent_rule() {
    assert_eq!(valid_count(0), 0);
    assert_eq!(valid_count(19), 0, "below 20 examples nothing is held out");
    assert_eq!(valid_count(20), 2);
    assert_eq!(valid_count(100), 10);
    assert_eq!(valid_count(104), 10);
    assert_eq!(valid_count(105), 11);
    assert!(valid_count(25) >= 1);
    for n in [0usize, 1, 7, 19, 20, 21, 55, 100, 1234] {
        let (t, v) = split_indices(n, 7);
        assert_eq!(t.len() + v.len(), n);
        assert_eq!(v.len(), valid_count(n), "n = {n}");
        let mut all: Vec<usize> = t.iter().chain(v.iter()).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..n).collect::<Vec<_>>(), "the two lists must hold every example once (n = {n})");
        assert!(t.windows(2).all(|w| w[0] < w[1]) && v.windows(2).all(|w| w[0] < w[1]), "both lists are ascending");
    }
}

#[test]
fn the_split_is_deterministic_for_a_seed_and_changes_with_it() {
    let a = split_indices(200, 11);
    assert_eq!(a, split_indices(200, 11));
    let b = split_indices(200, 12);
    assert_ne!(a.1, b.1, "another seed must hold out other examples");
    assert_ne!(a.1, (0..20).collect::<Vec<_>>(), "the validation examples are shuffled, not the first ones");
    let ex: Vec<Example> = (0..30).map(|i| Example { msgs: vec![Msg { role: "user".into(), content: format!("q{i}") }, Msg { role: "assistant".into(), content: "a".into() }] }).collect();
    let (t, v) = split_indices(ex.len(), 3);
    let (pt, pv) = (pick(&ex, &t), pick(&ex, &v));
    assert_eq!(pt.len() + pv.len(), 30);
    assert!(pv.iter().all(|e| !pt.contains(e)));
}

fn chat(msgs: &[(&str, &str)]) -> crate::history::Chat {
    crate::history::Chat {
        id: "0123456789abcdef".into(),
        custom_title: false,
        adapter: String::new(),
        title: "t".into(),
        created: 1,
        updated: 1,
        messages: msgs.iter().map(|(r, c)| crate::history::Message { role: r.to_string(), content: c.to_string(), attachments: vec![] }).collect(),
        model: String::new(),
    }
}

#[test]
fn saved_chats_become_conversations_that_end_with_an_answer() {
    let chats = vec![
        chat(&[("user", "Hello"), ("assistant", "Hi there"), ("user", "Bye"), ("assistant", "Goodbye"), ("user", "unanswered")]),
        chat(&[("user", "Nobody answers")]),
        chat(&[("system", "Be kind"), ("user", "Q"), ("assistant", "A")]),
        chat(&[("user", "Q"), ("note", "a note"), ("assistant", "A2")]),
    ];
    let p = from_chats(&chats, &caps()).unwrap();
    assert_eq!(p.examples.len(), 3, "a chat with no answer is skipped");
    let last = &p.examples[0].msgs;
    assert_eq!(last.len(), 4, "the trailing question without an answer is dropped");
    assert_eq!(last.last().unwrap().role, "assistant");
    assert!(p.examples.iter().all(|e| e.msgs.last().unwrap().role == "assistant"));
    assert_eq!(p.examples[1].msgs[0].role, "system");
    assert_eq!(p.examples[2].msgs.len(), 2, "an unknown role is dropped, not the whole chat");
    let e = from_chats(&[chat(&[("user", "x")])], &caps()).unwrap_err();
    assert_eq!(e.code, "err_lora_data_empty");
}

#[test]
fn a_folder_of_text_files_is_read_in_name_order() {
    let dir = std::env::temp_dir().join(format!("buriti-lora-folder-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("b.txt"), "second file").unwrap();
    std::fs::write(dir.join("a.TXT"), "first file").unwrap();
    std::fs::write(dir.join("c.md"), "not a txt").unwrap();
    std::fs::write(dir.join("sub").join("d.txt"), "inside a folder").unwrap();
    let t = read_folder_text(&dir, 1 << 20).unwrap();
    assert_eq!(t, "first file\n\nsecond file");
    let e = read_folder_text(&dir, 5).unwrap_err();
    assert_eq!(e.code, "err_lora_data_big");
    std::fs::remove_file(dir.join("a.TXT")).unwrap();
    std::fs::remove_file(dir.join("b.txt")).unwrap();
    assert_eq!(read_folder_text(&dir, 1 << 20).unwrap_err().code, "err_lora_data_folder_empty");
    assert_eq!(read_folder_text(&dir.join("missing"), 1 << 20).unwrap_err().code, "err_lora_data_folder");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn few_examples_warn_and_the_sample_is_short() {
    let lines: Vec<String> = (0..7).map(|i| format!(r#"{{"prompt":"Q{i}","completion":"{}"}}"#, "z".repeat(400))).collect();
    let p = ok("jsonl", &lines.join("\n"));
    let w = p.warnings.iter().find(|w| w.code == "few_examples").expect("fewer than 50 examples warn");
    assert_eq!((w.vars["n"].as_u64(), w.vars["min"].as_u64()), (Some(7), Some(50)));
    assert_eq!(w.text_key, "lora_warn_few");
    let s = sample(&p.examples, 5);
    assert_eq!(s.len(), 5);
    assert!(s[0]["answer"].as_str().unwrap().chars().count() <= 301, "the sample cuts long answers");
    assert_eq!(s[0]["prompt"], "Q0");
    // 50 examples: no warning
    let many: Vec<String> = (0..60).map(|i| format!(r#"{{"prompt":"Q{i}","completion":"A{i}"}}"#)).collect();
    assert!(!codes(&ok("jsonl", &many.join("\n"))).contains(&"few_examples"));
}

#[test]
fn garbage_never_panics() {
    let long_line = "{".repeat(100_000);
    let inputs: Vec<String> = vec![
        String::new(),
        "\u{feff}".into(),
        "\0\0\0".into(),
        "\"".into(),
        "\"\"\"\"\n\"".into(),
        long_line,
        "\u{1f600}".repeat(5000),
        "a,\"b\nc".into(),
        "{\"messages\":[{\"role\":\"user\",\"content\":null},{\"role\":null}]}".into(),
        "\n\n\n".into(),
    ];
    for kind in ["jsonl", "csv", "text"] {
        for t in &inputs {
            let _ = parse(kind, t, &caps());
        }
    }
}
