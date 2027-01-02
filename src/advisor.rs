//! "Tell me what you want to do" (ROADMAP item 65): the tier-zero model advisor of the Models screen. No model, no download, no network:
//! a keyword and synonym matcher (the port of `docs/specs/model-advisor/baseline.js`, which beat an embedder on the held-out sets, D312)
//! over the catalog, filtered by what fits this computer. It only says "fits and is built for", never "best": the catalog holds no quality data.
//!
//! Status of an answer: `ok`; `general` (no task recognised: general chat models, and the screen says so); `empty`; `image` / `video`
//! (creation has its own screens); `unsupported` (nothing here does it); `none_fits` (models for the task exist, none fits).
//! What the text says is used only to answer this request: it is not stored and not logged.

use axum::{extract::State, Json};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

use crate::{
    catalog::{self, CatalogEntry},
    server::Shared,
};

/// Planted defects for the tests (`BURITI_PLANT_A29_ADVISOR=<n>`), test builds only. 1: a model that does not fit is offered; 2: the RAM the
/// person wrote is ignored; 3: a specialised task falls back to chat models; 4: no penalty for the very small quantizations; 5: a request
/// nothing here can do is answered with chat models; 6: two quantizations of one model both show; 7: a short word matches inside a longer one;
/// 8: an empty request is answered.
fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A29_ADVISOR").is_ok_and(|v| v == _n.to_string())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// What the matcher needs to know about the computer.
pub struct Machine {
    /// total RAM in GB (None = unknown), used only where the fit check says "unknown"
    pub ram_gb: Option<f32>,
    pub threads: usize,
    /// the own engine serves: a model it cannot run is not offered, an experimental one is marked and ranked lower
    pub native_engine: bool,
}

#[derive(Debug, Serialize)]
pub struct Suggestion {
    pub id: &'static str,
    /// codes the screen turns into sentences (`adv_r_<code>`)
    pub reasons: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct Advice {
    pub status: &'static str,
    /// the memory the person wrote, in GB; only models that need no more are offered
    pub stated_gb: Option<f32>,
    pub suggestions: Vec<Suggestion>,
}

const SHOWN: usize = 3;

// ------------------------------------------------------------------------------------------------ the request

/// Lower case and without the accents of Latin letters (so "codigo" matches the accented form); other scripts stay as they are.
fn norm(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| !('\u{300}'..='\u{36f}').contains(c))
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'ı' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            'ý' | 'ÿ' => 'y',
            'ş' => 's',
            'ğ' => 'g',
            c => c,
        })
        .collect()
}

/// Is one of the words in the (normalised) text? A short word in Latin letters must start a word ("ocr" is not in "democracia").
fn has(q: &str, words: &[&str]) -> bool {
    words.iter().any(|w| {
        let w = norm(w);
        if w.is_ascii() && w.len() <= 4 && !plant(7) {
            q.match_indices(w.as_str()).any(|(i, _)| !q[..i].chars().next_back().is_some_and(char::is_alphanumeric))
        } else {
            q.contains(w.as_str())
        }
    })
}

const COMPLETE: &[&str] = &["autocompletar", "autocompletado", "autocomplet", "completion de code", "code completion", "vervollst", "fill in the middle", "fill-in", "автодополн", "補完", "إكمال", "补全", "completion", "completar codigo"];
const CODE: &[&str] = &["code", "codigo", "python", "javascript", "program", "debug", "coding", "kod", "код", "программ", "コード", "プログラ", "كود", "شيفرة", "برمج", "代码", "编程", "कोड", "प्रोग्राम", "kodlama", "kode"];
const TRANSLATE: &[&str] = &["translat", "traduc", "traduz", "uebersetz", "ubersetz", "перев", "翻訳", "ترجم", "翻译", "अनुवाद", "ceviri", "terjemah", "traduire"];
const REASON: &[&str] = &["math", "matemat", "mathe", "математ", "数学", "رياضيات", "गणित", "reason", "raciocin", "razon", "raisonn", "nachdenk", "logic", "logica", "logik", "рассужд", "логик", "論理", "考え", "يفكر", "المنطق", "推理", "step by step", "passo a passo", "paso a paso", "etape par etape", "schritt fuer schritt", "по шагам", "段階", "خطوة بخطوة", "think", "reflechit"];
const OCR: &[&str] = &["ocr", "scan", "escane", "digitaliz", "receipt", "recibo", "factura", "fatura", "notas fiscais", "nota fiscal", "rechnung", "чек", "счет", "領収書", "書類", "فواتير", "إيصالات", "ممسوح", "发票", "收据", "отсканир"];
const VISION: &[&str] = &["foto", "photo", "imagem", "imagen", "image", "picture", "screenshot", "bild", "изображен", "картинк", "фотограф", "画像", "写真", "صور", "图片", "图像", "चित्र", "resim", "gambar"];
const AUDIO: &[&str] = &["audio", "transcri", "grabacion", "gravac", "enregistrement", "aufnahme", "запис", "音声", "録音", "文字起こし", "تسجيل", "تفريغ", "语音", "录音", "voice", "speech", "podcast", "rekaman", "ऑडियो"];
const EMBED: &[&str] = &["semant", "семантическ", "セマンティック", "دلالي", "语义", "anlamsal", "embedding", "similarity", "search my documents", "search in my documents", "buscar nos meus documentos", "procurar nos meus documentos", "buscar en mis documentos"];
const RERANK: &[&str] = &["rerank", "reordenar", "reorden", "reclass", "neu ordnen", "neu zu ordnen", "переранж", "並べ替え", "إعادة ترتيب", "重排", "relevanc", "pertinen", "relevanz", "релевантн", "関連度", "الصلة"];
const TINY: &[&str] = &["tiny", "tiniest", "smallest", "pequeno", "small", "modest", "so para testar", "solo para probar", "juste pour essayer", "nur zum ausprobieren", "просто попробовать", "試せる", "للتجربة", "just to try", "tout petit", "winzig", "самая маленькая", "一番小さい", "أصغر", "muy pequeno", "bem pequeno"];
/// Words of an ordinary chat request: with none of them and no task word the screen says that it recognised nothing in particular.
const CHAT: &[&str] = &["write", "writing", "email", "e-mail", "summar", "resum", "question", "pergunta", "pregunta", "answer", "respond", "chat", "convers", "talk", "help", "ajud", "ayud", "aide", "hilf", "explain", "explic", "explique", "erklar", "learn", "estud", "study", "aprend", "homework", "dever", "tarea", "recipe", "receita", "receta", "letter", "carta", "story", "historia", "escrev", "escrib", "ecrire", "schreib", "lettre", "brief", "advice", "conselho", "idea", "ideia", "напис", "вопрос", "объясн", "書", "質問", "要約", "写作", "总结", "问题", "اكتب", "سؤال", "لخص", "लिख", "सवाल", "tulis", "yaz"];

const DRAW: &[&str] = &["draw", "desenh", "dibuj", "zeichne", "dessine", "нарису"];
const MAKE: &[&str] = &["create", "make", "generate", "criar", "cria ", "crie ", "gerar", "gere ", "fazer", "faca ", "hacer", "crear", "generar", "creer", "generer", "faire", "erstell", "generier", "создать", "создай", "сгенерир", "作", "生成", "أنشئ", "إنشاء", "बना"];
const PICTURE: &[&str] = &["image", "imagem", "imagen", "picture", "photo", "foto", "logo", "bild", "картинк", "изображен", "画像", "图片", "图像", "صورة", "चित्र", "gambar"];
const VIDEO: &[&str] = &["video", "видео", "视频", "動画", "فيديو", "वीडियो"];
/// Things no model of the program does.
const NOTHING: &[&str] = &["text to speech", "text-to-speech", "tts", "read aloud", "ler em voz alta", "voice clon", "clone my voice", "clonar voz", "clonar minha voz", "clonar mi voz", "compose music", "make music", "create music", "compor musica", "criar musica", "crear musica", "search the internet", "search the web", "pesquisar na internet", "buscar na internet", "buscar en internet", "chercher sur internet", "im internet such", "order pizza", "order a pizza", "pedir pizza", "pedir uma pizza", "buy ticket", "comprar passagem"];

fn needs_non_english(q: &str) -> bool {
    let foreign_script = q.chars().any(|c| matches!(u32::from(c), 0x0370..=0x06ff | 0x0900..=0x109f | 0x1200..=0x137f | 0x1780..=0x17ff | 0x3040..=0x30ff | 0x4e00..=0x9fff | 0xac00..=0xd7af));
    if foreign_script {
        return true;
    }
    const EN: &[&str] = &["the", "and", "for", "with", "my", "i", "have", "want", "need", "which", "can", "is", "to", "of", "on", "an", "only"];
    const OTHER: &[&str] = &["de", "para", "em", "uma", "quero", "tenho", "preciso", "que", "com", "el", "los", "quiero", "tengo", "necesito", "una", "mi", "je", "le", "les", "des", "pour", "veux", "ich", "und", "ein", "mein", "habe", "moechte", "fuer", "saya", "dan", "untuk", "yang", "ve", "bir", "icin", "um", "meu", "mon", "un", "dans", "est", "ist", "der", "die", "das", "zum", "nur"];
    let toks = || q.split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit())).filter(|t| !t.is_empty());
    if toks().filter(|t| OTHER.contains(t)).count() > toks().filter(|t| EN.contains(t)).count() {
        return true;
    }
    const NAMES: &[&str] = &["portugu", "spanish", "german", "hindi", "arabic", "japanese", "chinese", "french", "turkish", "indonesian", "russian", "idioma", "languages", "language"];
    NAMES.iter().any(|n| q.contains(n))
}

/// A letter that would make "gb"/"go" part of a longer word. Only Latin and Cyrillic: Japanese or Chinese text is written right after the
/// unit ("4GBのPC"), and those characters are "alphabetic" too.
fn continues_word(c: char) -> bool {
    c.is_alphabetic() && (c <= '\u{024F}' || ('\u{0400}'..='\u{04FF}').contains(&c))
}

/// "8 GB", "8gb", "8 Go", "8 gigas", "8 ГБ": the first number followed by a unit.
fn parse_gb(q: &str) -> Option<f32> {
    let chars: Vec<char> = q.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_digit() || ((chars[i] == '.' || chars[i] == ',') && chars.get(i + 1).is_some_and(char::is_ascii_digit))) {
            i += 1;
        }
        let number: String = chars[start..i].iter().map(|&c| if c == ',' { '.' } else { c }).collect();
        let rest: String = chars[i..].iter().skip_while(|c| c.is_whitespace()).take(8).collect();
        let exact = ["gb", "go", "гб"].iter().any(|u| rest.strip_prefix(u).is_some_and(|after| !after.chars().next().is_some_and(continues_word)));
        if exact || ["gig", "ギガ", "جيجا"].iter().any(|u| rest.starts_with(u)) {
            if let Some(n) = number.parse::<f32>().ok().filter(|n| (1.0..=2048.0).contains(n)) {
                return Some(n);
            }
        }
    }
    None
}

#[derive(Default)]
struct Intents {
    complete: bool,
    code: bool,
    translate: bool,
    reason: bool,
    ocr: bool,
    vision: bool,
    audio: bool,
    embed: bool,
    rerank: bool,
    tiny: bool,
    chat: bool,
}

/// What the words of the request and the chosen task buttons (`chat`, `docs`, `img`, `audio`, `code`, `translate`) ask for.
fn intents(q: &str, chips: &[String]) -> Intents {
    let chip = |n: &str| chips.iter().any(|c| c == n);
    Intents {
        complete: has(q, COMPLETE),
        code: has(q, CODE) || chip("code"),
        translate: has(q, TRANSLATE) || chip("translate"),
        reason: has(q, REASON),
        ocr: has(q, OCR) || chip("docs"),
        vision: has(q, VISION) || chip("img"),
        audio: has(q, AUDIO) || chip("audio"),
        embed: has(q, EMBED) || chip("docs"),
        rerank: has(q, RERANK),
        tiny: has(q, TINY),
        chat: has(q, CHAT) || chip("chat"),
    }
}

/// A request for something the chat catalog does not do. Only when the request names no other task.
fn outside(q: &str, it: &Intents) -> Option<&'static str> {
    if it.code || it.complete || it.translate || it.audio || it.ocr || it.embed || it.rerank {
        return None;
    }
    if has(q, NOTHING) {
        return Some("unsupported");
    }
    if has(q, MAKE) && has(q, VIDEO) {
        return Some("video");
    }
    if has(q, DRAW) || (has(q, MAKE) && has(q, PICTURE)) {
        return Some("image");
    }
    None
}

// ------------------------------------------------------------------------------------------------ the models

/// base code models (completion and fill-in-the-middle): never offered for chat or for "write code", only for autocomplete
pub(crate) const COMPLETION_ONLY: &[&str] = &["qwen2.5-coder-1.5b-base", "starcoder2-3b", "starcoder2-7b", "deepseek-coder-1.3b-base", "granite-3b-code-base", "codegemma-2b"];
/// built to read scans and pages
const READS_DOCUMENTS: &[&str] = &["glm-ocr", "granite-docling-258m", "qwen3vl-2b", "qwen3vl-4b"];
/// image models that are not for general chat
const IMAGE_ONLY: &[&str] = &["glm-ocr", "granite-docling-258m", "smolvlm-500m", "qwen3vl-2b", "qwen3vl-4b"];
/// reasoning models without a thinking switch in the catalog
const STRONG_REASONING: &[&str] = &["phi-4", "phi-4-mini", "phi-3.5-mini", "phi-3.1-mini"];
/// quantizations of two or three bits (and fewer): they fit, and answer clearly worse
const LOW_BITS: &[&str] = &["-iq1s", "-iq1m", "-iq2", "-q1", "-q2", "-q3"];

/// Never suggested: non-commercial licences. Licences with other limits stay: the screen shows the limit (owner, 2026-12-20).
fn left_out(e: &CatalogEntry) -> bool {
    e.non_commercial
}

/// The number of languages the catalog states (0 = none stated).
fn lang_count(e: &CatalogEntry) -> u32 {
    if e.langs == "EN" {
        return 1;
    }
    e.langs.trim_end_matches('+').parse().unwrap_or(0)
}

/// The score of a model for a request with the reasons behind it; None = not built for it.
fn score(e: &CatalogEntry, it: &Intents, non_english: bool) -> Option<(f32, Vec<&'static str>)> {
    let mmproj = catalog::mmproj_for(e.id);
    let hears = mmproj.is_some_and(|m| m.hears_audio());
    let sees = mmproj.is_some_and(|m| !m.hears_audio()) && e.id != "granite-docling-258m";
    let completion = COMPLETION_ONLY.contains(&e.id);
    let audio_only = hears && mmproj.is_some_and(|m| !m.audio_languages.is_empty());
    let chat = !e.embedding && !e.translation && !completion && !audio_only && !IMAGE_ONLY.contains(&e.id);
    let thinks = e.thinking || STRONG_REASONING.contains(&e.id);
    let code_intent = it.code && !it.complete;
    let (mut s, mut why) = (0.0f32, Vec::new());
    let mut add = |ok: bool, points: f32, code: &'static str| {
        if ok {
            s += points;
            why.push(code);
        }
    };
    add(it.complete && completion, 14.0, "complete");
    add(it.translate && e.translation, 10.0, "translate");
    add(it.ocr && READS_DOCUMENTS.contains(&e.id), 10.0, "ocr");
    add(it.vision && sees, 10.0, "vision");
    add(it.audio && hears, if audio_only { 11.0 } else { 10.0 }, "audio");
    add(it.embed && e.embedding && !e.rerank && !e.decision && !e.translation, 10.0, "embed");
    add(it.rerank && e.rerank, 10.0, "rerank");
    add(code_intent && e.coding && !completion, 15.0, "code");
    add(code_intent && chat && !e.coding && thinks, 9.0, "code");
    add(it.reason && chat && thinks, 8.0, "reason");
    // tasks only a specialised model can do: a chat model is no answer to them
    let specialised = it.complete || it.ocr || it.vision || it.audio || it.embed || it.rerank;
    let general = !specialised && !it.translate && !it.code && !it.reason;
    add(general && chat && !e.coding, 10.0, "general");
    if s == 0.0 {
        // any chat model can try a translation, a program or a problem, after the ones built for it
        if !(chat && !e.coding && (!specialised || plant(3))) {
            return None;
        }
        s = 1.0;
        why.push("general");
    }
    if non_english && !(code_intent && e.coding) {
        let n = lang_count(e);
        if n >= 30 {
            s += 4.0;
            why.push("lang");
        } else if e.english_best || n == 1 {
            s -= 6.0;
            why.push("english");
        } else {
            s -= 2.0;
        }
    }
    let ram = e.min_ram_gb as f32;
    if it.tiny {
        s += (12.0 - ram.min(12.0)) * 0.3;
        why.push("small");
    } else {
        s += ram.min(16.0) * 0.05;
    }
    Some((s, why))
}

/// The answer. `pool` is the catalog (a part of it in the tests); `verdict` is the fit check of this computer for one model
/// ("fits", "tight", "no_fit" or "unknown").
pub fn advise(text: &str, chips: &[String], pool: &[&CatalogEntry], m: &Machine, verdict: &dyn Fn(&CatalogEntry) -> &'static str) -> Advice {
    let q = norm(text);
    let answer = |status, stated_gb| Advice { status, stated_gb, suggestions: Vec::new() };
    if q.trim().is_empty() && chips.is_empty() && !plant(8) {
        return answer("empty", None);
    }
    let it = intents(&q, chips);
    let stated = if plant(2) { None } else { parse_gb(&q) };
    if chips.is_empty() && !plant(5) {
        if let Some(status) = outside(&q, &it) {
            return answer(status, stated);
        }
    }
    let non_english = needs_non_english(&q);
    let small_cpu_limit: u64 = if m.threads <= 4 { 1_200_000_000 } else if m.threads <= 8 { 2_200_000_000 } else { u64::MAX };
    let mut built_for_it = false;
    let mut found: Vec<(f32, &CatalogEntry, Vec<&'static str>)> = Vec::new();
    for &e in pool {
        if left_out(e) || (m.native_engine && catalog::native_state(e) == "no") {
            continue;
        }
        let Some((mut s, mut why)) = score(e, &it, non_english) else { continue };
        built_for_it = true;
        let v = verdict(e);
        if (v == "no_fit" && !plant(1)) || stated.is_some_and(|gb| e.min_ram_gb as f32 > gb) {
            continue;
        }
        if v == "unknown" && m.ram_gb.is_some_and(|gb| e.min_ram_gb as f32 > gb + 0.5) {
            continue;
        }
        if v == "tight" {
            s -= 0.5;
            why.push("tight");
        }
        if e.size > small_cpu_limit {
            s -= 1.0;
            why.push("slow");
        }
        if m.native_engine && catalog::native_state(e) == "experimental" {
            s -= 2.0;
            why.push("experimental");
        }
        if LOW_BITS.iter().any(|x| e.id.ends_with(x)) && !plant(4) {
            s -= 5.0;
            why.push("lowbits");
        }
        found.push((s, e, why));
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.released.cmp(a.1.released)));
    // one row per model: two quantizations of the same one are not two suggestions
    let mut seen: Vec<&str> = Vec::new();
    let suggestions: Vec<Suggestion> = found
        .into_iter()
        .filter(|(_, e, _)| {
            let base = e.name.split(" (").next().unwrap_or(e.name);
            let new = !seen.contains(&base) || plant(6);
            seen.push(base);
            new
        })
        .take(SHOWN)
        .map(|(_, e, reasons)| Suggestion { id: e.id, reasons })
        .collect();
    let recognised = !chips.is_empty() || it.complete || it.code || it.translate || it.reason || it.ocr || it.vision || it.audio || it.embed || it.rerank || it.tiny || it.chat;
    let status = if suggestions.is_empty() {
        if built_for_it { "none_fits" } else { "unsupported" }
    } else if recognised {
        "ok"
    } else {
        "general"
    };
    Advice { status, stated_gb: stated, suggestions }
}

// ------------------------------------------------------------------------------------------------ the route

#[derive(Deserialize)]
pub struct Request {
    #[serde(default)]
    text: String,
    #[serde(default)]
    tasks: Vec<String>,
}

/// `POST /api/advisor {text, tasks}`.
pub async fn handler(State(st): State<Shared>, Json(r): Json<Request>) -> Json<Advice> {
    let fit_ctx = crate::fit_api::context(&st, &Default::default()).await;
    let verdicts: HashMap<&str, &'static str> = catalog::CATALOG
        .iter()
        .map(|e| {
            let v: Value = fit_ctx.catalog_json(e, &st.paths);
            let v = match v["verdict"].as_str() {
                Some("fits") => "fits",
                Some("tight") => "tight",
                Some("no_fit") => "no_fit",
                _ => "unknown",
            };
            (e.id, v)
        })
        .collect();
    let (total_mb, _) = crate::fit::machine_ram(0);
    let machine = Machine {
        ram_gb: (total_mb > 0).then(|| total_mb as f32 / 1024.0),
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        native_engine: fit_ctx.engine == crate::fit::EngineKind::Native,
    };
    let text: String = r.text.chars().take(2000).collect();
    let tasks: Vec<String> = r.tasks.into_iter().take(8).collect();
    let pool: Vec<&CatalogEntry> = catalog::CATALOG.iter().collect();
    Json(advise(&text, &tasks, &pool, &machine, &|e| verdicts.get(e.id).copied().unwrap_or("unknown")))
}

#[cfg(test)]
#[path = "advisor_tests.rs"]
mod tests;
