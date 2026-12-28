//! Where the pictures and the sound clips of ONE request sit in the text (ROADMAP 62), so that their order survives from the request to the prompt.
//!
//! `ChatRequest` lists pictures and clips by message only. The routes also leave a mark in the message text, one per piece, exactly where it
//! belongs; the prompt builders of both engines turn the marks into media (`place`, `split`). A message without marks keeps the usual place of its
//! model. The marks are private-use text, removed from what the person typed, so they cannot be forged.
//!
//! - `/v1/chat/completions` (and the routes built on it): the content parts keep the order they were written in, with one kind of media or both, joined as llama.cpp b13683 does (`common/chat.cpp`,
//!   `concat_content_parts`): a newline between two TEXT parts, nothing before or after a media marker.
//! - `/api/chat` (the page): marks only when a message has both kinds. The text sits right before the sound, and the picture before or after both as it was attached first or
//!   last (`messages[i].media_order`). Picture first gives `picture, text, sound`, the layout the Gemma 4 card asks for and the one a message
//!   with a single kind has always had here.

use serde_json::{json, Value};

use crate::{audio::ChatAudio, engine::ChatMsg, image::ChatImage};

pub(crate) const IMAGE: &str = "\u{E000}buriti-media-image\u{E000}";
pub(crate) const AUDIO: &str = "\u{E000}buriti-media-audio\u{E000}";

/// What the routes answer when the model or the request cannot have audio next to something else (the text did not change with ROADMAP 62).
pub const REFUSED: &str = "Audio cannot be combined with `tools` or images in this version.";

/// Planted defects (`BURITI_PLANT_A69_G4MIX=n`, test build only): 1 the picture and the clip change places in the prompt, 2 the vectors are written
/// pictures first whatever the prompt says (audio vectors at the image place), 3 the cache key leaves the audio out, 4 `/v1` adds a newline
/// around a media part, 5 the page's order is ignored, 6 a typed mark is not removed, 7 with one kind of media the written order is ignored,
/// 8 llama-server gets the media before the text whatever the marks say.
#[cfg(test)]
pub fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A69_G4MIX").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Image,
    Audio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part<'a> {
    Text(&'a str),
    Media(What),
}

/// The text without any mark (repeated, because removing one can join the halves of another).
pub fn scrub(text: &str) -> String {
    let mut out = text.to_string();
    while !plant(6) && (out.contains(IMAGE) || out.contains(AUDIO)) {
        out = out.replace(IMAGE, "").replace(AUDIO, "");
    }
    out
}

/// The pieces of a message, in order; empty texts are left out.
pub fn split(mut text: &str) -> Vec<Part<'_>> {
    let mut out = Vec::new();
    loop {
        let hit = match (text.find(IMAGE), text.find(AUDIO)) {
            (Some(i), Some(a)) if i < a => Some((i, What::Image, IMAGE)),
            (_, Some(a)) => Some((a, What::Audio, AUDIO)),
            (Some(i), None) => Some((i, What::Image, IMAGE)),
            (None, None) => None,
        };
        let Some((at, what, mark)) = hit else { break };
        if at > 0 {
            out.push(Part::Text(&text[..at]));
        }
        out.push(Part::Media(what));
        text = &text[at + mark.len()..];
    }
    if !text.is_empty() {
        out.push(Part::Text(text));
    }
    out
}

/// Where the media of a message goes when it has no marks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usual {
    Before,
    After,
}

/// The text of a message with `n` pieces of ONE kind, each written as `marker`: where the marks are, or at the usual place when there are none (or
/// they are not `n`, which no route produces). A `marker` typed by the person is removed.
pub fn place(text: &str, n: usize, marker: &str, usual: Usual) -> String {
    let clean = |t: &str| {
        let mut t = t.to_string();
        while t.contains(marker) {
            t = t.replace(marker, "");
        }
        t
    };
    let parts = split(text);
    if n > 0 && !plant(7) && parts.iter().filter(|p| matches!(p, Part::Media(_))).count() == n {
        return parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => clean(t),
                Part::Media(_) => marker.to_string(),
            })
            .collect();
    }
    let (text, marks) = (clean(&scrub(text)), marker.repeat(n));
    match usual {
        Usual::Before => marks + &text,
        Usual::After => text + &marks,
    }
}

fn part_type(p: &Value) -> Option<&str> {
    p.get("type").and_then(Value::as_str)
}

fn has_part(body: &Value, kind: &str) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|ms| ms.iter().any(|m| m.get("content").and_then(Value::as_array).is_some_and(|ps| ps.iter().any(|p| part_type(p) == Some(kind)))))
}

/// `/v1`: when the body has pictures or sound, joins the text of each user message into one part that carries the marks. Returns `true` when it has
/// both kinds. The media parts stay behind it (the usual code takes them out and checks them), and so does a part of an unknown type (refused later).
pub fn mark_v1(body: &mut Value) -> bool {
    let (pictures, sound) = (has_part(body, "image_url"), has_part(body, "input_audio"));
    if !pictures && !sound {
        return false;
    }
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else { return false };
    for m in messages.iter_mut().filter(|m| m.get("role").and_then(Value::as_str) == Some("user")) {
        let Some(content) = m.get_mut("content") else { continue };
        if let Some(clean) = content.as_str().map(scrub) {
            *content = Value::String(clean);
            continue;
        }
        let Some(parts) = content.as_array_mut() else { continue };
        let (mut text, mut after_media, mut rest) = (String::new(), false, Vec::new());
        for p in std::mem::take(parts) {
            let mark = match part_type(&p) {
                Some("image_url") => Some(IMAGE),
                Some("input_audio") => Some(AUDIO),
                _ => None,
            };
            if let Some(mark) = mark {
                if plant(4) && !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(mark);
                after_media = true;
                rest.push(p);
            } else if matches!(part_type(&p), Some("text") | None) {
                if !after_media && !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&scrub(p.get("text").and_then(Value::as_str).unwrap_or("")));
                after_media = false;
            } else {
                rest.push(p);
            }
        }
        rest.insert(0, json!({ "type": "text", "text": text }));
        *parts = rest;
    }
    pictures && sound
}

/// `/api/chat`: the marks of the messages that carry both kinds, when the request does. `raw` = `messages` of the body (`media_order` lists `"image"`
/// and `"audio"` in the order they were attached; missing or unknown = the picture first).
pub fn from_page(mut messages: Vec<ChatMsg>, raw: &Value, images: &[ChatImage], audios: &[ChatAudio]) -> Vec<ChatMsg> {
    if images.is_empty() && audios.is_empty() {
        return messages;
    }
    for (i, m) in messages.iter_mut().enumerate().filter(|(_, m)| m.role == "user") {
        let text = scrub(&m.content);
        let pictures = IMAGE.repeat(images.iter().filter(|x| x.msg == i).count());
        let sounds = AUDIO.repeat(audios.iter().filter(|x| x.msg == i).count());
        m.content = if pictures.is_empty() || sounds.is_empty() {
            text // one kind: the engine's usual place for it
        } else if raw[i]["media_order"][0] == "audio" && !plant(5) {
            format!("{text}{sounds}{pictures}")
        } else {
            format!("{pictures}{text}{sounds}")
        };
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined(body: &Value, i: usize) -> String {
        body["messages"][i]["content"][0]["text"].as_str().unwrap().to_string()
    }

    #[test]
    fn media_order_v1_keeps_the_written_order_and_joins_like_llama_cpp() {
        let (im, au) = (json!({ "type": "image_url" }), json!({ "type": "input_audio" }));
        let t = |s: &str| json!({ "type": "text", "text": s });
        let mut b = json!({ "messages": [
            { "role": "system", "content": "s" },
            { "role": "user", "content": [t("a"), t("b"), au, t("c"), im, t("d"), t("e")] },
            { "role": "assistant", "content": "ok" },
            { "role": "user", "content": format!("x{IMAGE}y") },
            { "role": "user", "content": [im, au] },
        ] });
        assert!(mark_v1(&mut b));
        assert_eq!(joined(&b, 1), format!("a\nb{AUDIO}c{IMAGE}d\ne"));
        assert_eq!(b["messages"][1]["content"].as_array().unwrap().len(), 3, "the media parts stay for the code that reads them");
        assert_eq!(b["messages"][3]["content"], "xy", "a typed mark is removed");
        assert_eq!(joined(&b, 4), format!("{IMAGE}{AUDIO}"));
        assert_eq!((&b["messages"][0]["content"], &b["messages"][2]["content"]), (&json!("s"), &json!("ok")));
        // one kind only: the same marks, but the answer says it is not a mix
        for (part, mark) in [(im, IMAGE), (au, AUDIO)] {
            let mut one = json!({ "messages": [{ "role": "user", "content": [t("a"), part, t("b")] }] });
            assert!(!mark_v1(&mut one));
            assert_eq!(joined(&one, 0), format!("a{mark}b"));
        }
        // no media: nothing is touched, not even a typed mark
        let mut none = json!({ "messages": [{ "role": "user", "content": [t("a"), t(IMAGE)] }] });
        let before = none.clone();
        assert!(!mark_v1(&mut none));
        assert_eq!(none, before);
        // an unknown part is still there to be refused
        let mut odd = json!({ "messages": [{ "role": "user", "content": [{ "type": "image_url" }, { "type": "input_audio" }, { "type": "video_url" }] }] });
        assert!(mark_v1(&mut odd));
        assert!(odd["messages"][0]["content"].as_array().unwrap().iter().any(|p| p["type"] == "video_url"));
    }

    #[test]
    fn media_order_place_uses_the_marks_or_the_usual_place() {
        let go = |text: &str, n: usize, usual: Usual| place(text, n, "<M>", usual);
        for mark in [IMAGE, AUDIO] {
            for usual in [Usual::Before, Usual::After] {
                assert_eq!(go(&format!("a{mark}b{mark}"), 2, usual), "a<M>b<M>", "where it was written");
                assert_eq!(go(&format!("a<M>b{mark}c"), 1, usual), "ab<M>c", "a typed marker is removed");
            }
        }
        assert_eq!(go("a<M>b", 2, Usual::Before), "<M><M>ab");
        assert_eq!(go("a<M>b", 1, Usual::After), "ab<M>");
        assert_eq!(go("a<<M>M>b", 0, Usual::After), "ab", "a marker made by removing another");
        assert_eq!(go(&format!("a{IMAGE}b"), 2, Usual::Before), "<M><M>ab", "marks that do not match are never left in the text");
    }

    #[test]
    fn media_order_split_and_scrub() {
        use Part::{Media, Text};
        assert_eq!(split(&format!("a{AUDIO}{IMAGE}b")), vec![Text("a"), Media(What::Audio), Media(What::Image), Text("b")]);
        assert_eq!(split("plain"), vec![Text("plain")]);
        assert!(split("").is_empty());
        let (head, tail) = IMAGE.split_at(5);
        assert_eq!(scrub(&format!("x{head}{AUDIO}{tail}y")), "xy", "a mark made by removing another");
    }

    #[test]
    fn media_order_of_the_page() {
        let m = |s: &str| ChatMsg { role: "user".into(), content: s.into() };
        let im = |msg: usize| ChatImage { msg, grid: (0, 0), tiles: vec![], size: None };
        let au = |msg: usize| ChatAudio { msg, wav: vec![], samples: vec![] };
        let go = |order: Value, i: usize, a: usize| {
            let raw = json!([{ "media_order": order }, {}]);
            from_page(vec![m("one"), m("two")], &raw, &[im(i)], &[au(a)]).into_iter().map(|m| m.content).collect::<Vec<_>>()
        };
        assert_eq!(go(json!(["image", "audio"]), 0, 0), [format!("{IMAGE}one{AUDIO}"), "two".into()]);
        assert_eq!(go(json!(["audio", "image"]), 0, 0), [format!("one{AUDIO}{IMAGE}"), "two".into()]);
        assert_eq!(go(Value::Null, 0, 0), [format!("{IMAGE}one{AUDIO}"), "two".into()]);
        assert_eq!(go(json!(["audio", "image"]), 0, 1), ["one", "two"], "one kind in each message: no marks");
        // one kind in the request: no marks, and a typed one is removed; no media: untouched
        let typed = format!("a{IMAGE}");
        assert_eq!(from_page(vec![m(&typed)], &json!([{}]), &[im(0)], &[])[0].content, "a");
        assert_eq!(from_page(vec![m(&typed)], &json!([{}]), &[], &[])[0].content, typed);
    }
}
