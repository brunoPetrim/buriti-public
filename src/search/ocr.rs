//! Text of pictures and scanned PDF pages for the document search (ROADMAP 26): the model loaded NOW, if it reads images
//! (GLM-OCR, Granite Docling, Qwen3-VL, SmolVLM...), transcribes each picture. Nothing is downloaded and no model is swapped.
//! Every file read this way keeps the name of the model that read it (`FileRec::read_by`), shown with the answer.

use std::{
    sync::{atomic::Ordering::SeqCst, Arc},
    time::Duration,
};

use futures_util::StreamExt;

use super::{store::Progress, walk::Kind};
use crate::{
    engine::{ChatMsg, ChatRequest, Engine, SamplingOpts},
    errcode::coded,
    image::VisionCaps,
    recipes::api::{sse_piece, Piece},
    server::{active, Shared},
    v1_images::{to_chat_image_turned, RawImage},
};

/// First character of a text made by a vision model: `\u{1}<model>\n<text>`. Removed (and recorded) by `store::read_one`.
pub const MARK: char = '\u{1}';
/// Pages of one scanned PDF that are read (each page is one full model answer).
pub const MAX_OCR_PAGES: usize = 30;
const MAX_PAGE_CHARS: usize = 20_000;
const MAX_TOKENS: u32 = 2_048;

/// Splits the mark off: (model that read it, text). A text without a mark is returned unchanged.
pub fn take_mark(t: String) -> (Option<String>, String) {
    #[cfg(test)]
    if crate::photos::plant(11) {
        return (None, t);
    }
    if let Some(rest) = t.strip_prefix(MARK) {
        if let Some((model, text)) = rest.split_once('\n') {
            return (Some(model.to_string()), text.to_string());
        }
    }
    (None, t)
}

/// What to ask each family of model (the own words of the OCR models; a plain instruction for the others).
pub fn prompt_for(model: &str) -> &'static str {
    let m = model.to_ascii_lowercase();
    if m.contains("glm-ocr") {
        "Text Recognition:"
    } else if m.contains("docling") {
        "Convert this page to docling."
    } else {
        "Transcribe all the text in this image exactly, in reading order. Then describe in one short line what the image shows. Output only that."
    }
}

/// Granite Docling answers in DocTags (`<text><loc_1>...`): only the text between the tags is kept.
pub fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        match c {
            '<' => inside = true,
            '>' if inside => {
                inside = false;
                out.push(' ');
            }
            _ if !inside => out.push(c),
            _ => {}
        }
    }
    out.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

fn no_vision() -> String {
    coded("err_search_novision", &[], "Reading images needs a loaded model that accepts images (for example GLM-OCR or Qwen3-VL). Load one and update the index.")
}

fn failed(e: impl std::fmt::Display) -> String {
    let e = e.to_string();
    coded("err_search_ocr", &[&e], format!("The model could not read the image: {e}"))
}

struct Loaded {
    engine: Arc<dyn Engine>,
    caps: VisionCaps,
    model: String,
}

pub struct Ocr {
    loaded: Option<Loaded>,
    rt: tokio::runtime::Handle,
}

impl Ocr {
    /// The loaded model, if it reads images (without one, every picture is recorded as a problem).
    pub async fn open(st: &Shared) -> Ocr {
        let engine = active(st).await;
        let _ = engine.wake().await;
        let loaded = match (engine.status().await.state == "ready", engine.vision()) {
            (true, Some(caps)) => {
                let s = st.settings.read().await;
                let model = s.model_file(&st.paths).ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).unwrap_or_else(|| "model".into());
                drop(s);
                Some(Loaded { engine, caps, model })
            }
            _ => None,
        };
        Ocr { loaded, rt: tokio::runtime::Handle::current() }
    }

    /// The reader of the index build when images were asked for (blocking: call from `spawn_blocking`).
    pub fn read(&self, bytes: &[u8], kind: Kind, progress: &Progress) -> Result<String, String> {
        match kind {
            Kind::Image => {
                let l = self.loaded.as_ref().ok_or_else(no_vision)?;
                let text = self.one(l, bytes.to_vec(), 0, progress)?;
                marked(&l.model, text)
            }
            Kind::Pdf => {
                let plain = super::walk::doc_via_child(bytes, kind);
                if matches!(&plain, Ok(t) if !t.trim().is_empty()) {
                    return plain;
                }
                // no text layer: the page images, when the PDF has them
                let Ok(first) = crate::pdf_scan::scan_via_child(bytes, 1) else { return plain };
                let l = self.loaded.as_ref().ok_or_else(no_vision)?;
                let pages = first.pages.min(MAX_OCR_PAGES);
                let total = first.pages;
                let mut next = Some(first);
                let mut out = String::new();
                for p in 1..=pages {
                    if progress.cancel.load(SeqCst) {
                        return Err(coded("err_cancelled", &[], "cancelled"));
                    }
                    let img = match next.take() {
                        Some(i) => i,
                        None => match crate::pdf_scan::scan_via_child(bytes, p) {
                            Ok(i) => i,
                            Err(_) => continue, // a page without a readable picture
                        },
                    };
                    let text = self.one(l, img.data, img.rotate, progress)?;
                    if !text.trim().is_empty() {
                        out.push_str(&format!("[page {p}]\n{}\n\n", text.trim()));
                    }
                }
                if total > pages && !out.is_empty() {
                    out.push_str(&format!("[only the first {pages} of {total} pages were read]\n"));
                }
                marked(&l.model, out)
            }
            _ => super::walk::doc_via_child(bytes, kind),
        }
    }

    fn one(&self, l: &Loaded, data: Vec<u8>, rotate: u32, progress: &Progress) -> Result<String, String> {
        let image = to_chat_image_turned(&RawImage { msg: 0, data, overview_only: false }, l.caps, rotate).map_err(failed)?;
        let req = ChatRequest {
            messages: vec![ChatMsg { role: "user".into(), content: prompt_for(&l.model).to_string() }],
            temperature: Some(0.0),
            max_tokens: Some(MAX_TOKENS),
            stop: vec![],
            sampling: SamplingOpts { enable_thinking: Some(false), ..Default::default() },
            images: vec![image],
            audios: vec![],
            constraint: None,
        };
        let text = self.rt.block_on(async {
            let mut s = l.engine.chat(req).await?;
            let mut buf: Vec<u8> = vec![];
            let mut text = String::new();
            'stream: loop {
                if progress.cancel.load(SeqCst) {
                    return Err(coded("err_cancelled", &[], "cancelled"));
                }
                match tokio::time::timeout(Duration::from_millis(200), s.next()).await {
                    Err(_) => continue,
                    Ok(None) => break,
                    Ok(Some(Err(e))) => return Err(e.to_string()),
                    Ok(Some(Ok(b))) => {
                        buf.extend_from_slice(&b);
                        while let Some(pos) = buf.iter().position(|&c| c == b'\n') {
                            let line: Vec<u8> = buf.drain(..=pos).collect();
                            match sse_piece(String::from_utf8_lossy(&line).trim())? {
                                Piece::Text(t) => text.push_str(&t),
                                Piece::Done => break 'stream,
                                Piece::Skip => {}
                            }
                            if text.chars().count() > MAX_PAGE_CHARS {
                                break 'stream;
                            }
                        }
                    }
                }
            }
            Ok::<String, String>(text)
        })?;
        let text = if l.model.to_ascii_lowercase().contains("docling") { strip_tags(&text) } else { text };
        Ok(text.replace(MARK, " "))
    }
}

fn marked(model: &str, text: String) -> Result<String, String> {
    if text.trim().is_empty() {
        return Ok(String::new()); // recorded as "no text in this file"
    }
    Ok(format!("{MARK}{}\n{text}", model.replace('\n', " ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mark_tags_and_prompt() {
        let (m, t) = take_mark(marked("glm-ocr.gguf", "a\nb".into()).unwrap());
        assert_eq!((m.as_deref(), t.as_str()), (Some("glm-ocr.gguf"), "a\nb"));
        assert_eq!(take_mark("plain\ntext".into()), (None, "plain\ntext".to_string()));
        assert_eq!(marked("m", "  ".into()).unwrap(), "");
        assert_eq!(strip_tags("<doctag><text><loc_1><loc_2>Hello world</text></doctag>"), "Hello world");
        assert_eq!(prompt_for("GLM-OCR-Q8_0.gguf"), "Text Recognition:");
        assert_eq!(prompt_for("granite-docling-258M.gguf"), "Convert this page to docling.");
        assert!(prompt_for("Qwen3VL-2B.gguf").starts_with("Transcribe"));
    }
}
