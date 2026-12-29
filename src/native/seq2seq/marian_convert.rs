//! The downloaded folder of an Opus-MT model (`model.safetensors`, `source.spm`, `vocab.json`, `config.json`, all from the official
//! repository) -> ONE GGUF of our own with the architecture `marian`, read by `marian.rs`. No Python and no pickle: only repositories with
//! official safetensors are in the catalogue.
//!
//! The matrices are written in Q8_0 (one byte per weight and a little more), everything else in F32. The file is written one block of rows
//! at a time, so the memory used does not depend on the size of the model, and under a temporary name until it was read back.
//!
//! What a folder must say is checked against `configuration_marian.py` and `modeling_marian.py` of transformers v4.57.1: a variant this
//! engine does not implement (pre-norm, learned positions, separate embeddings, another activation) is refused, never run wrong.

use std::{
    io::{BufWriter, Write},
    path::Path,
};

use rayon::prelude::*;
use serde_json::Value as Json;

use super::{
    marian::{supports, Act},
    marian_tok::is_language_token,
    opus_plant, spm,
};
use crate::{
    hfmodel::safetensors::{StDir, StDtype, StTensor},
    native::{
        gguf::{Dtype, Gguf},
        quant::f16_to_f32,
    },
    quantize::{header, kernels},
};

const ALIGN: usize = 32;
/// Rows converted at once.
const ROWS: usize = 256;
const MAX_JSON: u64 = 64 << 20;

/// What the folder does not say.
pub struct Info<'a> {
    pub name: &'a str,
    pub license: &'a str,
    pub source: &'a str,
    /// language code of the window -> language token (`""`: the model has one target language)
    pub targets: &'a [(&'a str, &'a str)],
}

fn read(dir: &Path, name: &str) -> Result<Vec<u8>, String> {
    let p = dir.join(name);
    let len = std::fs::metadata(&p).map_err(|e| format!("{name}: {e}"))?.len();
    if len > MAX_JSON {
        return Err(format!("{name} is too large"));
    }
    std::fs::read(&p).map_err(|e| format!("{name}: {e}"))
}

fn kv_array(key: &str, elem: u32, n: usize, raw: impl Iterator<Item = u8>) -> Vec<u8> {
    let mut e = Vec::new();
    e.extend_from_slice(&(key.len() as u64).to_le_bytes());
    e.extend_from_slice(key.as_bytes());
    e.extend_from_slice(&9u32.to_le_bytes());
    e.extend_from_slice(&elem.to_le_bytes());
    e.extend_from_slice(&(n as u64).to_le_bytes());
    e.extend(raw);
    e
}

struct Shape {
    n_enc: usize,
    n_dec: usize,
    d: usize,
    enc_ff: usize,
    dec_ff: usize,
    enc_heads: usize,
    dec_heads: usize,
    positions: usize,
    vocab: usize,
    start: usize,
    eos: usize,
    pad: usize,
    act: String,
    scale: bool,
}

/// Reads `config.json` and refuses what `marian.rs` does not implement.
fn shape(c: &Json) -> Result<Shape, String> {
    let num = |k: &str| c.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok()).filter(|v| *v < 1 << 24).ok_or_else(|| format!("config.json has no valid {k}"));
    let flag = |k: &str, default: bool| c.get(k).and_then(Json::as_bool).unwrap_or(default);
    if c.get("model_type").and_then(Json::as_str) != Some("marian") {
        return Err("config.json is not of a Marian model".to_string());
    }
    // the defaults of `MarianConfig`; `normalize_before`, `add_final_layer_norm` and `normalize_embedding` come from older files of the family
    if flag("normalize_before", false) || flag("add_final_layer_norm", false) || flag("normalize_embedding", false) || !flag("static_position_embeddings", true) || !flag("share_encoder_decoder_embeddings", true) || !flag("tie_word_embeddings", true) {
        return Err("this variant of Marian is not supported".to_string());
    }
    let act = c.get("activation_function").and_then(Json::as_str).unwrap_or("gelu").to_string();
    if Act::parse(&act).is_none() {
        return Err(format!("the activation '{act}' is not supported"));
    }
    let vocab = num("vocab_size")?;
    if c.get("decoder_vocab_size").and_then(Json::as_u64).is_some_and(|v| v != vocab as u64) {
        return Err("the two sides of the model have different vocabularies, which is not supported".to_string());
    }
    let s = Shape {
        n_enc: num("encoder_layers")?,
        n_dec: num("decoder_layers")?,
        d: num("d_model")?,
        enc_ff: num("encoder_ffn_dim")?,
        dec_ff: num("decoder_ffn_dim")?,
        enc_heads: num("encoder_attention_heads")?,
        dec_heads: num("decoder_attention_heads")?,
        positions: num("max_position_embeddings")?,
        vocab,
        start: num("decoder_start_token_id")?,
        eos: num("eos_token_id")?,
        pad: num("pad_token_id")?,
        act,
        scale: flag("scale_embedding", false),
    };
    if s.start >= vocab || s.eos >= vocab || s.pad >= vocab || !(1..=64).contains(&s.n_enc) || !(1..=64).contains(&s.n_dec) || s.d == 0 {
        return Err("config.json has inconsistent numbers".to_string());
    }
    Ok(s)
}

/// `vocab.json`: every id from 0 to `n - 1` exactly once.
fn vocabulary(v: &Json, n: usize) -> Result<Vec<String>, String> {
    let o = v.as_object().filter(|o| o.len() == n).ok_or("vocab.json does not have the size the model says")?;
    let mut out = vec![String::new(); n];
    let mut seen = vec![false; n];
    for (t, id) in o {
        let id = id.as_u64().map(|i| i as usize).filter(|i| *i < n && !seen[*i]).ok_or("vocab.json has an invalid or repeated id")?;
        seen[id] = true;
        out[id] = t.clone();
    }
    Ok(out)
}

/// One tensor of the output: (name here, name in the safetensors, columns, rows or 0 for a vector).
type Item = (String, String, usize, usize);

fn items(s: &Shape) -> Vec<Item> {
    let mut v: Vec<Item> = vec![("token_embd.weight".into(), "model.shared.weight".into(), s.d, s.vocab), ("output.bias".into(), "final_logits_bias".into(), s.vocab, 0)];
    let lin = |v: &mut Vec<Item>, to: String, from: String, rows: usize, cols: usize| {
        v.push((format!("{to}.weight"), format!("{from}.weight"), cols, rows));
        v.push((format!("{to}.bias"), format!("{from}.bias"), rows, 0));
    };
    let norm = |v: &mut Vec<Item>, to: String, from: String| {
        v.push((format!("{to}.weight"), format!("{from}.weight"), s.d, 0));
        v.push((format!("{to}.bias"), format!("{from}.bias"), s.d, 0));
    };
    for (short, long, layers, ff) in [("enc", "encoder", s.n_enc, s.enc_ff), ("dec", "decoder", s.n_dec, s.dec_ff)] {
        for i in 0..layers {
            let (to, from) = (format!("{short}.blk.{i}"), format!("model.{long}.layers.{i}"));
            let kinds: &[(&str, &str)] = if short == "enc" { &[("attn", "self_attn")] } else { &[("attn", "self_attn"), ("cross_attn", "encoder_attn")] };
            for (a, b) in kinds {
                for (x, y) in [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "out_proj")] {
                    lin(&mut v, format!("{to}.{a}_{x}"), format!("{from}.{b}.{y}"), s.d, s.d);
                }
                norm(&mut v, format!("{to}.{a}_norm"), format!("{from}.{b}_layer_norm"));
            }
            lin(&mut v, format!("{to}.ffn_up"), format!("{from}.fc1"), ff, s.d);
            lin(&mut v, format!("{to}.ffn_down"), format!("{from}.fc2"), s.d, ff);
            norm(&mut v, format!("{to}.ffn_norm"), format!("{from}.final_layer_norm"));
        }
    }
    v
}

fn to_f32(ty: StDtype, b: &[u8]) -> Result<Vec<f32>, String> {
    Ok(match ty {
        StDtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        StDtype::F16 => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        StDtype::BF16 => b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
        _ => return Err("the weights are not floating point numbers".to_string()),
    })
}

/// Converts the folder `dir` into the file `out` (written as `<out>.tmp` first).
pub fn convert(dir: &Path, out: &Path, info: &Info) -> Result<(), String> {
    let json = |name: &str| -> Result<Json, String> { serde_json::from_slice(&read(dir, name)?).map_err(|e| format!("{name}: {e}")) };
    let s = shape(&json("config.json")?)?;
    let tokens = vocabulary(&json("vocab.json")?, s.vocab)?;
    let unk = tokens.iter().position(|t| t == "<unk>").ok_or("vocab.json has no <unk>")?;
    let src = spm::parse(&read(dir, "source.spm")?)?;
    for (_, t) in info.targets {
        if !t.is_empty() && (!is_language_token(t) || !tokens.iter().any(|x| x == t)) {
            return Err(format!("the vocabulary has no language token {t}"));
        }
    }
    let st = StDir::open(dir)?;

    // the plan: every tensor is there, with the shape the configuration asks for
    let list = items(&s);
    let mut found: Vec<&StTensor> = Vec::with_capacity(list.len());
    let mut types: Vec<Dtype> = Vec::with_capacity(list.len());
    for (_, from, cols, rows) in &list {
        let t = st.get(from).ok_or_else(|| format!("the model has no tensor {from}"))?;
        let ok = if *rows > 0 { t.shape == [*rows, *cols] } else { t.shape == [*cols] || t.shape == [1, *cols] };
        if !ok {
            return Err(format!("the tensor {from} has the shape {:?}", t.shape));
        }
        found.push(t);
        types.push(if *rows > 0 && cols % 32 == 0 { Dtype::Q8_0 } else { Dtype::F32 });
    }
    let mut kv = vec![
        header::kv_str("general.architecture", "marian"),
        header::kv_str("general.name", info.name),
        header::kv_str("general.license", info.license),
        header::kv_str("general.source.url", info.source),
        header::kv_str("marian.activation", &s.act),
    ];
    let numbers = [
        ("block_count", s.n_enc),
        ("decoder_block_count", s.n_dec),
        ("embedding_length", s.d),
        ("feed_forward_length", s.enc_ff),
        ("decoder_feed_forward_length", s.dec_ff),
        ("attention.head_count", s.enc_heads),
        ("decoder_attention.head_count", s.dec_heads),
        ("context_length", s.positions),
        ("scale_embedding", usize::from(s.scale)),
        ("decoder_start_token_id", s.start),
        ("eos_token_id", s.eos),
        ("padding_token_id", s.pad),
        ("unknown_token_id", unk),
        ("source.add_dummy_prefix", usize::from(src.add_dummy_prefix)),
        ("source.remove_extra_whitespaces", usize::from(src.remove_extra_whitespaces)),
        ("source.whitespace_as_suffix", usize::from(src.whitespace_as_suffix)),
        ("source.byte_fallback", usize::from(src.byte_fallback)),
    ];
    kv.extend(numbers.iter().map(|(k, v)| header::kv_u32(&format!("marian.{k}"), *v as u32)));
    let targets: Vec<String> = info.targets.iter().map(|(c, t)| format!("{c}={t}")).collect();
    for (k, v) in [("tokens", &tokens), ("source.pieces", &src.pieces), ("targets", &targets)] {
        kv.push(header::kv_arr_str(&format!("marian.{k}"), &v.iter().map(String::as_str).collect::<Vec<_>>()));
    }
    kv.push(kv_array("marian.source.scores", 6, src.scores.len(), src.scores.iter().flat_map(|x| x.to_le_bytes())));
    kv.push(kv_array("marian.source.types", 0, src.types.len(), src.types.iter().copied()));
    if !src.charsmap.is_empty() {
        kv.push(kv_array("marian.source.charsmap", 0, src.charsmap.len(), src.charsmap.iter().copied()));
    }

    let dims: Vec<Vec<u64>> = list.iter().map(|(_, _, c, r)| if *r > 0 { vec![*c as u64, *r as u64] } else { vec![*c as u64] }).collect();
    let mut at = 0u64;
    let mut infos = Vec::with_capacity(list.len());
    for (i, (name, _, cols, rows)) in list.iter().enumerate() {
        infos.push(header::OutTensor { name, dims: &dims[i], ty: types[i].ggml_id(), offset: at });
        at += ((kernels::row_size(types[i], *cols) * (*rows).max(1)) as u64).div_ceil(ALIGN as u64) * ALIGN as u64;
    }
    let tmp = out.with_extension("gguf.tmp");
    let written = write(&tmp, &header::build(3, &kv, &infos, ALIGN), &st, &list, &found, &types);
    let res = written.and_then(|()| {
        // read back before it gets its name
        let whole = Gguf::open_header(&tmp).map(|g| supports(&g) && g.tensors.len() == list.len())?;
        if !whole {
            return Err("the converted file is not complete".to_string());
        }
        std::fs::rename(&tmp, out).map_err(|e| e.to_string()) // the file is closed again here: Windows does not rename an open one
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

fn write(path: &Path, head: &[u8], st: &StDir, list: &[Item], found: &[&StTensor], types: &[Dtype]) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let mut f = BufWriter::with_capacity(1 << 20, std::fs::File::create(path).map_err(io)?);
    f.write_all(head).map_err(io)?;
    for (i, (_, from, cols, rows)) in list.iter().enumerate() {
        let (t, ty, rows) = (found[i], types[i], (*rows).max(1));
        let elem = t.dtype.size().ok_or("the weights are not floating point numbers")?;
        let (src_row, dst_row) = (cols * elem, kernels::row_size(ty, *cols));
        let bytes = st.bytes(t);
        if bytes.len() != src_row * rows {
            return Err(format!("the tensor {from} is not complete"));
        }
        for block in bytes.chunks(src_row * ROWS) {
            let vals = to_f32(t.dtype, block)?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(format!("the tensor {from} has a value that is not a number"));
            }
            let mut buf = vec![0u8; block.len() / src_row * dst_row];
            buf.par_chunks_mut(dst_row).zip(vals.par_chunks(*cols)).for_each(|(o, x)| match ty {
                Dtype::Q8_0 => kernels::quantize_row(ty, x, o),
                _ => o.chunks_exact_mut(4).zip(x).for_each(|(o, v)| o.copy_from_slice(&v.to_le_bytes())),
            });
            f.write_all(&buf).map_err(io)?;
        }
        let end = dst_row * rows;
        // planted 14: the padding between two tensors is forgotten
        let pad = if opus_plant(14) { 0 } else { end.div_ceil(ALIGN) * ALIGN - end };
        f.write_all(&[0u8; ALIGN][..pad]).map_err(io)?;
    }
    f.flush().map_err(io)?;
    f.get_ref().sync_all().map_err(io)
}
