//! Prompt de chat com imagem para o motor próprio (D58, M6): marcador `<__media__>` -> ids do bloco de imagem (fatias e visão
//! geral, `Tokenizer::idefics3_image_ids`), posições dos vetores de imagem, chave (hash) da imagem para o KV cache e os
//! embeddings (torre) calculados sob demanda.

use sha2::{Digest, Sha256};

use super::{
    mmproj::Mmproj,
    tower::{encode, normalize_u8, EncodeOpts},
};
use crate::{
    engine::ChatMsg,
    image::{ChatImage, VisionCaps},
    media_order::{place, Usual},
    native::tokenizer::{Tokenizer, IMAGE_MARKER},
};

pub struct ImagePrompt {
    /// posição (no prompt) de cada vetor de imagem, na ordem dos blocos
    pub slots: Vec<usize>,
    /// identifica o conteúdo das imagens; 0 nunca é uma chave válida
    pub key: u64,
    images: Vec<ChatImage>,
}

/// Capacidade que o motor anuncia à interface para este mmproj.
pub fn caps(mm: &Mmproj, max_grid: usize) -> VisionCaps {
    // Idefics3 files that carry `preproc_image_size` (Granite Docling) use the longest-edge rule: the grid is as large as it allows
    let le = mm.hp.preproc_image_size;
    if le >= mm.hp.image_size && mm.hp.image_size > 0 {
        return VisionCaps { tile: mm.hp.image_size, per_tile: mm.hp.n_tokens(), max_grid: le / mm.hp.image_size, longest_edge: le, fit: None };
    }
    VisionCaps { tile: mm.hp.image_size, per_tile: mm.hp.n_tokens(), max_grid, longest_edge: 0, fit: None }
}

/// Chave (64 bits do SHA-256) do conteúdo: grade e bytes de todos os blocos, em ordem.
pub fn image_key(images: &[ChatImage]) -> u64 {
    let mut h = Sha256::new();
    for im in images {
        h.update([im.grid.0 as u8, im.grid.1 as u8, im.msg as u8]);
        for t in &im.tiles {
            h.update(t);
        }
    }
    let d = h.finalize();
    u64::from_le_bytes(d[..8].try_into().unwrap()) | 1
}

/// Monta os ids do prompt. A imagem vai onde a marca de `media_order` está (`/v1`) ou ANTES do texto da mensagem (como a interface do llama.cpp); qualquer `<__media__>`
/// digitado pelo usuário é removido (não pode criar posições de imagem sem embedding).
pub fn build_prompt(tok: &Tokenizer, per_tile: usize, msgs: &[ChatMsg], images: &[ChatImage]) -> Result<(Vec<u32>, ImagePrompt), String> {
    let slot = tok.image_slot_id().ok_or("this model has no image format")?;
    if images.iter().any(|im| im.size.is_some()) {
        return Err("this model takes the image as tiles".into());
    }
    if images.iter().any(|im| im.msg >= msgs.len()) {
        return Err("the image points to a message that does not exist".into());
    }
    let mut order: Vec<&ChatImage> = images.iter().collect();
    order.sort_by_key(|im| im.msg); // o k-ésimo marcador do prompt é a k-ésima imagem na ordem das mensagens
    let clean = mark_messages(msgs, &order);
    let expand = |k: usize| -> Vec<u32> {
        let im = order[k];
        tok.idefics3_image_ids(im.grid.0, im.grid.1, per_tile).unwrap_or_default()
    };
    let ids = tok.chat_prompt_images(&clean, Some(&expand));
    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == slot).map(|(i, _)| i).collect();
    let want: usize = order.iter().map(|im| im.n_tiles() * per_tile).sum();
    if slots.len() != want {
        return Err(format!("the prompt has {} image positions, expected {want}", slots.len()));
    }
    Ok((ids, ImagePrompt { slots, key: image_key(images), images: order.into_iter().cloned().collect() }))
}

/// The messages with every typed `<__media__>` removed and one marker per image: where `media_order` marked it, or at the start of the message
/// (shared with Qwen3-VL).
pub(super) fn mark_messages(msgs: &[ChatMsg], images: &[&ChatImage]) -> Vec<ChatMsg> {
    msgs.iter()
        .enumerate()
        .map(|(i, m)| {
            // one marker per image of the message (several images in one message are allowed on `/v1`)
            let n = images.iter().filter(|im| im.msg == i).count().min(if crate::v1_images::plant_img(4) { 1 } else { usize::MAX });
            ChatMsg { role: m.role.clone(), content: place(&m.content, n, IMAGE_MARKER, Usual::Before) }
        })
        .collect()
}

impl ImagePrompt {
    /// Embeddings de todos os vetores de imagem (`slots.len() × proj_dim`), bloco a bloco, na ordem das posições.
    pub fn embeddings(&self, mm: &Mmproj) -> Result<Vec<f32>, String> {
        let hp = &mm.hp;
        let mut out = Vec::with_capacity(self.slots.len() * hp.proj_dim);
        for im in &self.images {
            for t in &im.tiles {
                out.extend(encode(mm, &normalize_u8(t, hp.mean, hp.std), EncodeOpts::default(), None)?);
            }
        }
        Ok(out)
    }
}
