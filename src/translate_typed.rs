//! D129: "typed content" for translation models, in the own engine.
//!
//! The chat template of TranslateGemma (`tokenizer.chat_template` of the GGUF) takes a user message whose `content` is a list
//! with ONE part `{"type":"text","source_lang_code":"en","target_lang_code":"pt-BR","text":"..."}` and writes the long
//! translator instruction itself. OpenAI-style libraries can send that shape, so the API turns it into the text the template
//! produces, but only when the loaded model's template has `source_lang_code` (`Engine::typed_translation`); for every other
//! model the part is flattened to its `text` exactly as before. The wording below is copied from that template (read as data):
//!
//! ```text
//! 'You are a professional ' + S + ' (' + sc + ') to ' + T + ' (' + tc + ') translator. Your goal is to accurately convey the
//! meaning and nuances of the original ' + S + ' text while adhering to ' + T + ' grammar, vocabulary, and cultural
//! sensitivities.\n'
//! 'Produce only the ' + T + ' translation, without any additional explanations or commentary. Please translate the
//! following ' + S + ' text into ' + T + ':\n\n\n' + (text | trim)
//! ```
//!
//! The rest of the prompt (`<start_of_turn>user\n` ... `<end_of_turn>\n<start_of_turn>model\n`) is what the Gemma chat format
//! already writes. Not ported: `image` parts, a system message and several turns (the template itself refuses a system
//! message, and its assistant branch has a whitespace quirk), so those are refused with a coded error instead.

use serde_json::Value;

use crate::{errcode::coded, translate_langs::LANGS};

/// What a chat template must contain for the typed content to apply.
pub const TEMPLATE_MARKER: &str = "source_lang_code";

/// The name the template gives a code: it turns `_` into `-` and looks the code up exactly (case-sensitive).
pub fn lang_name(code: &str) -> Option<(String, &'static str)> {
    let code = code.replace('_', "-");
    LANGS.iter().find(|(c, _)| *c == code).map(|(_, n)| (code.clone(), *n))
}

/// The content of the user turn the template renders for one typed text part.
pub fn instruction(source: &str, target: &str, text: &str) -> Result<String, String> {
    let unknown = |c: &str| coded("err_typed_lang", &[c], format!("Unknown language code '{c}' for this translation model."));
    let (sc, sn) = lang_name(source).ok_or_else(|| unknown(source))?;
    let (tc, tn) = lang_name(target).ok_or_else(|| unknown(target))?;
    Ok(format!(
        "You are a professional {sn} ({sc}) to {tn} ({tc}) translator. Your goal is to accurately convey the meaning and nuances of the original {sn} text while adhering to {tn} grammar, vocabulary, and cultural sensitivities.\nProduce only the {tn} translation, without any additional explanations or commentary. Please translate the following {sn} text into {tn}:\n\n\n{}",
        text.trim()
    ))
}

fn bad_part() -> String {
    coded(
        "err_typed_part",
        &[],
        "A message with source_lang_code or target_lang_code must have `content` as a list with exactly one part of type \"text\" that has source_lang_code, target_lang_code and a non-empty text (all strings).",
    )
}

fn has_codes(p: &Value) -> bool {
    p.get("source_lang_code").is_some() || p.get("target_lang_code").is_some()
}

/// Replaces the typed user message of `body["messages"]` by its plain instruction. `Ok(false)` = nothing typed (the body is
/// untouched); `Ok(true)` = rewritten. Typed content must be the only message of the request.
pub fn rewrite(body: &mut Value) -> Result<bool, String> {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else { return Ok(false) };
    let typed = |m: &Value| m.get("role").and_then(Value::as_str) == Some("user") && m.get("content").and_then(Value::as_array).is_some_and(|a| a.iter().any(has_codes));
    if !messages.iter().any(typed) {
        return Ok(false);
    }
    if messages.len() != 1 {
        return Err(coded("err_typed_only", &[], "Typed translation content must be the only message of the request (no system message, no earlier turns)."));
    }
    let parts = messages[0]["content"].as_array().expect("checked above");
    if parts.len() != 1 {
        return Err(bad_part());
    }
    let p = &parts[0];
    let field = |k: &str| p.get(k).and_then(Value::as_str);
    let (Some("text"), Some(src), Some(tgt), Some(text)) = (field("type"), field("source_lang_code"), field("target_lang_code"), field("text")) else {
        return Err(bad_part());
    };
    if text.trim().is_empty() {
        return Err(bad_part());
    }
    let content = instruction(src, tgt, text)?;
    messages[0]["content"] = Value::String(content);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn typed(src: &str, tgt: &str, text: &str) -> Value {
        json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": src, "target_lang_code": tgt, "text": text }] }] })
    }

    #[test]
    fn table_has_the_template_entries() {
        assert_eq!(LANGS.len(), 581);
        assert_eq!(lang_name("pt-BR"), Some(("pt-BR".into(), "Portuguese")));
        assert_eq!(lang_name("pt_BR"), Some(("pt-BR".into(), "Portuguese")), "the template turns _ into -");
        assert_eq!(lang_name("en").unwrap().1, "English");
        assert_eq!(lang_name("nb").unwrap().1, "Norwegian Bokm\u{e5}l");
        assert!(lang_name("xx").is_none() && lang_name("PT-br").is_none() && lang_name("").is_none());
    }

    #[test]
    fn renders_the_instruction_of_the_template() {
        let mut b = typed("en", "pt-BR", "  How are you?\n ");
        assert!(rewrite(&mut b).unwrap());
        let want = "You are a professional English (en) to Portuguese (pt-BR) translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to Portuguese grammar, vocabulary, and cultural sensitivities.\nProduce only the Portuguese translation, without any additional explanations or commentary. Please translate the following English text into Portuguese:\n\n\nHow are you?";
        assert_eq!(b["messages"][0]["content"], want);
        // `_` is written with `-` in the instruction
        let mut b = typed("pt_BR", "en", "Oi");
        rewrite(&mut b).unwrap();
        assert!(b["messages"][0]["content"].as_str().unwrap().starts_with("You are a professional Portuguese (pt-BR) to English (en) translator."));
    }

    #[test]
    fn untyped_content_is_left_alone() {
        for body in [
            json!({ "messages": [{ "role": "user", "content": "hi" }] }),
            json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "hi" }] }] }),
            json!({ "messages": [{ "role": "system", "content": "s" }, { "role": "user", "content": [{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }] }] }),
            json!({ "model": "x" }),
        ] {
            let mut b = body.clone();
            assert!(!rewrite(&mut b).unwrap());
            assert_eq!(b, body, "must not be touched");
        }
        // a typed part in an assistant message is not ours to rewrite either
        let mut b = json!({ "messages": [{ "role": "assistant", "content": [{ "type": "text", "source_lang_code": "en", "target_lang_code": "pt", "text": "a" }] }] });
        let before = b.clone();
        assert!(!rewrite(&mut b).unwrap());
        assert_eq!(b, before);
    }

    #[test]
    fn invalid_typed_parts_give_coded_errors() {
        let code = |b: &mut Value| crate::errcode::parse(&rewrite(b).unwrap_err()).map(|(c, _, _)| c).unwrap();
        assert_eq!(code(&mut typed("en", "xx", "a")), "err_typed_lang");
        assert_eq!(code(&mut typed("EN", "pt", "a")), "err_typed_lang");
        assert_eq!(code(&mut typed("en", "pt", "   ")), "err_typed_part");
        let mut two = json!({ "messages": [{ "role": "user", "content": [
            { "type": "text", "source_lang_code": "en", "target_lang_code": "pt", "text": "a" },
            { "type": "text", "text": "b" }] }] });
        assert_eq!(code(&mut two), "err_typed_part");
        let mut image = typed("en", "pt", "a");
        image["messages"][0]["content"][0]["type"] = json!("image");
        assert_eq!(code(&mut image), "err_typed_part");
        let mut missing = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": "en", "text": "a" }] }] });
        assert_eq!(code(&mut missing), "err_typed_part");
        let mut num = typed("en", "pt", "a");
        num["messages"][0]["content"][0]["text"] = json!(5);
        assert_eq!(code(&mut num), "err_typed_part");
        let mut sys = json!({ "messages": [{ "role": "system", "content": "s" }, typed("en", "pt", "a")["messages"][0].clone()] });
        assert_eq!(code(&mut sys), "err_typed_only");
        // the unknown code is named in the arguments
        let e = rewrite(&mut typed("en", "klingon", "a")).unwrap_err();
        assert_eq!(crate::errcode::parse(&e).unwrap().1, ["klingon"]);
    }
}

/// The three requests the comparison with llama-server uses (`dump_typed_prompts` and `tg-typed-check.ps1`).
#[cfg(test)]
pub fn cases() -> [(&'static str, &'static str, &'static str); 3] {
    [("en", "pt-BR", "How are you?"), ("pt_BR", "en", "  Onde fica a esta\u{e7}\u{e3}o de trem?\n"), ("de", "zh-Hans", "Das Wetter ist heute sch\u{f6}n.")]
}
