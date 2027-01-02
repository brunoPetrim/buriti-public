//! The engine side of a folder tokenizer read through `hfmodel::tokjson` (round a34, ROADMAP item 142).
//!
//! `hfmodel::tokwire` writes `tokenizer.ggml.model = "buriti-json"` plus the text of `tokenizer.json` into the metadata of the virtual
//! GGUF of a model folder whose tokenizer the metadata converter refuses. `Tokenizer::from_gguf` hands such a file to `from_json_meta`
//! here. What changes against a GGUF tokenizer, and what does not:
//!
//! * encoding (`encode_text`), the bytes of one token for streaming (`token_bytes`), `lookup_text` and the first-space rule
//!   (`strips_first_space`) come from `tokjson`; every other method works on the vocabulary arrays the loader wrote (`vocab`,
//!   `to_id`, `types`, `specials`, `eos`), so the special-token lookups, the FIM markers, `is_special` and `vocab_size` keep working;
//! * the chat prompt is ALWAYS the generic Jinja path (`chat_generic`) on the template of the folder; with no template the "chat" is
//!   the plain `Vicuna` text of the engine; tool calls are refused (`ToolSupport::not_implemented`);
//! * text typed by a user is never read as a special token: `tokjson` is called with `parse_special = false`, and the added tokens
//!   that are not marked special in the file but that the chat template writes itself (`<think>`, `<tool_call>`, ...) are marked
//!   special before the tokenizer is used, so `tokjson` does not look for them in the text either; the template's own pieces get
//!   them as ids through `specials` (see `generic_prompt`);
//! * the BOS id is added by the chat path from `tokenizer.ggml.add_bos_token` (the file's `add_bos_token`, else a BOS in the
//!   post-processor template); `encode_text` never adds one (the post-processor is not run).

use std::collections::HashMap;

use super::{Chat, Tokenizer};
use crate::hfmodel::tokjson::Tokenizer as Tj;
use crate::hfmodel::tokwire::{plant, KEY_CONFIG, KEY_EOS_IDS, KEY_JSON, KEY_SPECIAL_MAP};
use crate::native::chat_generic::GenericChat;
use crate::native::gguf::Gguf;

/// The `tokjson` tokenizer of the folder and what the engine precomputes from it.
pub(super) struct JsonBackend {
    pub(super) tok: Tj,
    /// the bytes of every id for streaming (`Tj::piece_bytes`, empty for a special token and for a hole)
    pub(super) bytes: Vec<Vec<u8>>,
    pub(super) strips_first: bool,
}

impl JsonBackend {
    /// Ids of a text typed by a user (or a piece of a template that holds no special token): no BOS, no special-token parsing.
    pub(super) fn encode(&self, text: &str) -> Vec<u32> {
        match self.tok.encode(text, false, plant(7)) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("[native] tokenizer.json could not encode a text: {}", crate::errcode::english(&e));
                Vec::new()
            }
        }
    }
}

/// The streaming bytes of ids `0..n` (a hole of the vocabulary, type 5, writes nothing).
fn bytes_table(tok: &Tj, types: &[u8], n: usize) -> Vec<Vec<u8>> {
    (0..n as u32).map(|id| if types.get(id as usize) == Some(&5) { Vec::new() } else { tok.piece_bytes(id) }).collect()
}

impl Tokenizer {
    /// True when this tokenizer is the folder's own `tokenizer.json` read through `tokjson` (tests and diagnostics).
    #[allow(dead_code)]
    pub(crate) fn uses_tokjson(&self) -> bool {
        self.json.is_some()
    }

    pub(super) fn from_json_meta(g: &Gguf) -> Result<Tokenizer, String> {
        let text = |k: &str| g.meta.get(k).and_then(|v| v.as_str());
        let meta_id = |k: &str| g.meta.get(k).and_then(|v| v.as_u64()).map(|x| x as u32);
        let json_text = text(KEY_JSON).ok_or("GGUF without tokenizer.buriti.json")?;
        let mut tok = Tj::from_json_str(json_text, text(KEY_CONFIG), text(KEY_SPECIAL_MAP))?;
        let tokens = g.meta.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("GGUF without tokenizer.ggml.tokens")?;
        let vocab: Vec<String> = tokens.iter().map(|t| t.as_str().unwrap_or("").to_string()).collect();
        if vocab.is_empty() {
            return Err("tokenizer.ggml.tokens is empty".into());
        }
        let mut to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            to_id.entry(t.clone()).or_insert(i as u32);
        }
        let types: Vec<u8> = match g.meta.get("tokenizer.ggml.token_type").and_then(|v| v.map_arr(|x| x.as_u64().unwrap_or(1) as u8)) {
            Some(t) => t,
            None => vec![1; vocab.len()],
        };

        // the bytes of a token are those of the file's own flags: computed BEFORE the template's delimiters are marked special
        // (a `<think>` the model writes must reach the text), except in the planted bug 8
        let mut bytes = if plant(8) { Vec::new() } else { bytes_table(&tok, &types, vocab.len()) };
        let strips_first = tok.strips_first_space();

        // the tokens the template writes itself must never be found in typed text (project rule): mark them special
        let tmpl = text("tokenizer.chat_template").unwrap_or("");
        if !plant(9) {
            let ids: Vec<u32> = tok.added_tokens().into_iter().filter(|(c, _, special)| !*special && !c.is_empty() && tmpl.contains(c.as_str())).map(|(_, id, _)| id).collect();
            tok.mark_special(&ids);
        }
        if plant(8) {
            bytes = bytes_table(&tok, &types, vocab.len());
        }
        let mut specials: Vec<(String, u32)> = tok.added_tokens().into_iter().filter(|(c, id, special)| *special && !c.is_empty() && (*id as usize) < vocab.len()).map(|(c, id, _)| (c, id)).collect();
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));

        // end of generation: the ids the loader collected, the first one first
        let mut eos: Vec<u32> = match g.meta.get(KEY_EOS_IDS).and_then(|v| v.as_arr()) {
            Some(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
            None => Vec::new(),
        };
        if let Some(e) = meta_id("tokenizer.ggml.eos_token_id") {
            if !eos.contains(&e) {
                eos.insert(0, e);
            }
        }
        eos.retain(|e| (*e as usize) < vocab.len());
        let first_eos = *eos.first().ok_or("tokenizer.json folder without an end-of-generation token")?;
        let bos_id = meta_id("tokenizer.ggml.bos_token_id").filter(|b| (*b as usize) < vocab.len());
        let add_bos = bos_id.is_some() && g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(false);

        // the chat: the template of the folder through the generic Jinja path; none = plain text
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        let generic = if tmpl.trim().is_empty() {
            None
        } else {
            let bos_text = bos_id.and_then(|i| vocab.get(i as usize).cloned());
            let eos_text = vocab.get(first_eos as usize).cloned().unwrap_or_default();
            match GenericChat::new(tmpl, bos_id, bos_text, eos_text) {
                Ok(c) => Some(c),
                Err(why) => {
                    eprintln!("[native] the chat template of the tokenizer.json folder cannot be used: {}", crate::errcode::english(&why));
                    return Err(crate::errcode::coded("err_chat_template", &[arch], format!("the chat template of the model (architecture '{arch}') is not a supported format; use llama.cpp")));
                }
            }
        };

        eprintln!("[native] tokenizer: the tokenizer.json of the folder (generic reader), {} tokens", vocab.len());
        Ok(Tokenizer {
            vocab,
            to_id,
            merge_rank: HashMap::new(),
            specials,
            byte_enc: ['\0'; 256],
            byte_dec: HashMap::new(),
            eos,
            chat: Chat::Vicuna { bos: bos_id.unwrap_or(0), eos: first_eos },
            generic,
            digit_group: 1,
            types,
            spm: None,
            user_tokens: Vec::new(),
            add_bos,
            gpt4o: false,
            starcoder: false,
            gpt2plain: false,
            tekken: false,
            num3: false,
            think_marks: None,
            fim_meta: None,
            code_pre: 0,
            gemma2: false,
            tool_support: crate::tools::ToolSupport::not_implemented("tokenizer.json folder, generic chat template"),
            typed_translation: false,
            qwen35: false,
            empty_think_gen: false,
            reasoning_sys: false,
            effort_sys: false,
            preserve_default: false,
            literal_think: false,
            think_history: false,
            think_after_query: false,
            gen_tag_lines: false,
            k2_pre: false,
            q4_tpl: None,
            ignore_merges: false,
            minicpm5_pre: false,
            laguna: false,
            mellum: false,
            vision_marks: None,
            ds_llm: false,
            joyai_pre: false,
            gemma4: false,
            json: Some(Box::new(JsonBackend { tok, bytes, strips_first })),
        })
    }
}
