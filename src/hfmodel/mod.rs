//! Models in Hugging Face folders: float safetensors and MLX affine quantization, loaded by the own engine through an
//! in-memory GGUF (`native::gguf::Gguf::from_parts`). Compiled on every platform; the product refuses MLX outside macOS in
//! `gate.rs` only (see docs/MLX-CONTRACTS.md for the owner of every file and the contracts between them).
//!
//! SKELETON (S0): every function below that is not marked "real" returns the coded error `err_not_implemented` until the
//! task that owns the file fills it in. Nothing here is reachable from a GGUF model: the call sites in `config.rs`,
//! `server.rs`, `native/` and `fit.rs` are no-ops (false / empty / `Ok(())`) until `folder.rs` and `gate.rs` are implemented.

// the skeleton is not called from the product yet (T1..T8 wire it); remove when `arch`/`gate` are reached from `server.rs`
#![allow(dead_code)]

pub mod arch; // config.json + safetensors -> virtual GGUF
pub mod folder; // folder validation, listing, sizes, resolve
pub mod gate; // mlx_supported(), checks at the product entry points
pub mod mlx; // MLX affine -> Q4_1
pub mod safetensors;
pub mod tokenizer; // tokenizer.json -> GGUF tokenizer metadata
pub mod tokjson; // generic tokenizer from tokenizer.json (BPE, Unigram, WordPiece; normalizers, pre-tokenizers, post-processors)
pub mod tokwire; // the loader side of tokjson: folders the metadata converter refuses (ROADMAP 142)
#[cfg(test)]
mod tokwire_tests;
#[cfg(test)]
pub mod testkit;
#[cfg(test)]
pub mod testkit_mlx;
#[cfg(test)]
pub mod testkit_model;
#[cfg(test)]
pub mod testkit_tok;
#[cfg(test)]
mod inspect_tests; // synthetic folders: the import checks
#[cfg(test)]
mod real_tests; // ignored real-model validation (agent V), needs downloaded folders

/// Opens a model folder as a GGUF held in memory (everything owned, no mmap kept). Used by `Model::load_with` when the path is a directory.
pub fn open_dir(dir: &std::path::Path) -> Result<crate::native::gguf::Gguf, String> {
    arch::build_virtual_gguf(dir, &arch::BuildOpts::default())
}

/// The error of every function of the skeleton that is not written yet (code `err_not_implemented`).
pub(crate) fn unimplemented(what: &str) -> String {
    crate::errcode::coded("err_not_implemented", &[what], format!("not implemented yet: {what}"))
}
