//! "Things only you can see": the questions of the battery that no program can answer (is the icon in the menu bar, does the voice sound right).
//! The page shows them while the battery runs and after it, each with Yes / No / Not tried and an optional comment; the answers go into the
//! report and never stop or fail anything. The texts of the page are `hm_eye_<id>` (34 languages); the English ones here are for the report.

use serde_json::{json, Value};

/// Characters of a comment, counted as the user sees them (not bytes).
pub const COMMENT_MAX: usize = 300;

pub struct Eye {
    pub id: &'static str,
    /// the systems it applies to (`std::env::consts::OS`); empty = all
    pub os: &'static [&'static str],
    pub text: &'static str,
}

const fn all(id: &'static str, text: &'static str) -> Eye {
    Eye { id, os: &[], text }
}

pub const EYES: &[Eye] = &[
    all("opened", "The downloaded program opened (the comment says what the system warned)"),
    Eye { id: "menubar", os: &["macos"], text: "The Buriti icon is in the menu bar at the top of the screen" },
    Eye { id: "tray", os: &["windows", "linux"], text: "The Buriti icon is in the tray, next to the clock" },
    all("menu", "The menu of the icon opens, is in the right language, and its items work"),
    all("autostart", "Start with the system: after a new login Buriti was running"),
    all("readable", "The pages are readable: nothing cut, overlapping or too small"),
    all("language", "Another language changes the whole page at once"),
    all("dark", "The dark theme is readable in every screen that was opened"),
    all("keyboard", "Windows close with Esc and the Tab key reaches every button"),
    all("speech", "A spoken answer sounds right (language and accent)"),
    all("recording", "A recording of the user's voice was transcribed right"),
    all("picture", "A generated picture matches its text"),
    all("files", "The file picker opened and a model or a file could be chosen"),
    all("phone", "A phone or a second computer opened the page from the QR code or the address and could chat"),
    all("stop", "The stop button ended an answer at once"),
    all("reader", "A screen reader read the chat, the buttons and the notices"),
];

pub fn applies(e: &Eye, os: &str) -> bool {
    e.os.is_empty() || e.os.contains(&os)
}

pub fn for_os(os: &str) -> impl Iterator<Item = &'static Eye> + '_ {
    EYES.iter().filter(move |e| applies(e, os))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub id: &'static str,
    /// `yes`, `no` or `not_tried`
    pub value: &'static str,
    pub comment: String,
}

#[derive(Debug, PartialEq)]
pub enum Refused {
    /// an unknown question or answer
    Unknown,
    TooLong,
}

fn value_of(s: &str) -> Option<&'static str> {
    ["yes", "no", "not_tried"].into_iter().find(|v| *v == s)
}

pub fn word(value: &str) -> &'static str {
    match value {
        "yes" => "Yes",
        "no" => "No",
        _ => "Not tried",
    }
}

/// One answer of the page: `{id, value, comment}`. The comment stays as typed, on one line (control characters become spaces).
pub fn parse(v: &Value, os: &str) -> Result<Answer, Refused> {
    let id = v["id"].as_str().unwrap_or("");
    let eye = for_os(os).find(|e| e.id == id).ok_or(Refused::Unknown)?;
    let value = value_of(v["value"].as_str().unwrap_or("")).ok_or(Refused::Unknown)?;
    let raw = v["comment"].as_str().unwrap_or("");
    if raw.chars().count() > COMMENT_MAX && !plant(3) {
        return Err(Refused::TooLong);
    }
    let comment: String = raw.chars().map(|c| if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') { ' ' } else { c }).collect();
    Ok(Answer { id: eye.id, value, comment: comment.trim().to_string() })
}

/// Puts `new` in the list: the answer to the same question is replaced, the others stay.
pub fn merge(list: &mut Vec<Answer>, new: Answer) {
    if plant(1) {
        list.clear();
    }
    match list.iter_mut().find(|a| a.id == new.id) {
        Some(a) => *a = new,
        None => list.push(new),
    }
}

/// The table of the report: answer, question, comment (last, so that no character of it can break the table).
pub fn table(list: &[Answer], os: &str) -> Vec<String> {
    if list.is_empty() {
        return vec!["No question was answered.".to_string()];
    }
    let mut v = vec!["answer    | question | comment".to_string()];
    for e in EYES {
        if let Some(a) = list.iter().find(|a| a.id == e.id) {
            let comment = if plant(2) { "" } else { &a.comment };
            v.push(format!("{:<9} | {} | {comment}", word(a.value), e.text).trim_end().to_string());
        }
    }
    let open: Vec<&str> = for_os(os).filter(|e| !list.iter().any(|a| a.id == e.id)).map(|e| e.id).collect();
    if !open.is_empty() {
        v.push(format!("Not answered: {}", open.join(", ")));
    }
    v
}

/// The same for the JSON block and the page; `clean` is the privacy cleaning of the report.
pub fn to_json(list: &[Answer], clean: &dyn Fn(&str) -> String) -> Value {
    json!(list
        .iter()
        .map(|a| json!({ "id": a.id, "question": EYES.iter().find(|e| e.id == a.id).map_or("", |e| e.text), "value": a.value, "comment": clean(&a.comment) }))
        .collect::<Vec<_>>())
}

/// Test-only, `BURITI_PLANT_A68_EYES=<n>`: 1 an answer throws the others away, 2 the comment is missing in the report, 3 a comment longer than the limit
/// is accepted. Never true outside tests.
fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A68_EYES").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(id: &str, value: &str, comment: &str) -> Value {
        json!({ "id": id, "value": value, "comment": comment })
    }

    #[test]
    fn a_question_belongs_to_its_system_and_ids_are_unique() {
        let ids = |os: &'static str| for_os(os).map(|e| e.id).collect::<Vec<_>>();
        assert!(ids("macos").contains(&"menubar") && !ids("macos").contains(&"tray"));
        assert!(ids("linux").contains(&"tray") && !ids("windows").contains(&"menubar"));
        for (i, e) in EYES.iter().enumerate() {
            assert!(!EYES[..i].iter().any(|x| x.id == e.id), "{} twice", e.id);
        }
        assert_eq!(parse(&a("tray", "yes", ""), "macos"), Err(Refused::Unknown));
    }

    /// Fails with plant 3.
    #[test]
    fn a_comment_is_limited_in_characters_and_kept_as_typed() {
        let ok = "\u{e9}".repeat(COMMENT_MAX);
        assert_eq!(parse(&a("dark", "no", &ok), "macos").unwrap().comment, ok, "characters, not bytes");
        assert_eq!(parse(&a("dark", "no", &format!("{ok}x")), "macos"), Err(Refused::TooLong));
        let html = "<img src=x onerror=alert(1)> a | b & \"c\"";
        assert_eq!(parse(&a("dark", "no", html), "macos").unwrap().comment, html);
        assert_eq!(parse(&a("dark", "no", "one\ntwo\u{2028}three\u{1b}"), "macos").unwrap().comment, "one two three");
        for bad in [a("nothing", "yes", ""), a("dark", "maybe", ""), json!({}), json!(3)] {
            assert_eq!(parse(&bad, "macos"), Err(Refused::Unknown));
        }
    }

    /// Fails with plants 1 and 2.
    #[test]
    fn every_answer_stays_and_the_table_shows_it() {
        let mut l = vec![];
        for (id, v, c) in [("dark", "yes", ""), ("speech", "no", "sounds European"), ("dark", "no", "grey on grey")] {
            merge(&mut l, parse(&a(id, v, c), "macos").unwrap());
        }
        assert_eq!(l.len(), 2);
        let t = table(&l, "macos").join("\n");
        assert!(t.contains("No        | The dark theme") && t.contains("| grey on grey") && t.contains("| sounds European"), "{t}");
        assert!(t.contains("Not answered: opened, menubar"), "{t}");
        assert!(!t.contains("tray"), "{t}");
    }
}
