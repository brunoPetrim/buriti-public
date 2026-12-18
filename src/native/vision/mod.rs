//! Visão no motor próprio (protótipo, D50): leitor do `mmproj`, torre SigLIP em f32 e conector
//! Idefics3 (SmolVLM). **Ainda não está ligado ao modelo de linguagem nem ao servidor**: nada daqui é
//! chamado pelo caminho de conversa (por isso o `allow(dead_code)`). O desenho completo, o plano de
//! validação contra o llama.cpp e o que falta estão em `docs/VISAO-MOTOR-PROPRIO.md`.
//!
//! Contrato com o navegador: a decodificação, o redimensionamento e a conversão para RGB acontecem no
//! navegador (canvas); o Rust recebe `image_size × image_size × 3` bytes (RGB intercalado, 8 bits) e só
//! normaliza (`tower::normalize_u8`). Nenhum decodificador de imagem existe no servidor.
#![allow(dead_code)]

pub mod diag;
pub mod gemma4v;
pub mod gemm;
pub mod glm4v;
pub mod lanczos;
pub mod mmproj;
pub mod ops;
pub mod prompt;
pub mod qwen3vl;
pub mod tower;

/// The vision encoder next to a model: SmolVLM's (D58) or Qwen3-VL's (D105) with the image size rule in force.
pub enum Tower {
    Smol(mmproj::Mmproj),
    Qwen(qwen3vl::QwenMmproj, crate::image::FitRule),
    /// GLM-OCR (glm4v projector): one resized image, no DeepStack, plain M-RoPE text model
    Glm(glm4v::GlmMmproj, crate::image::FitRule),
    /// Gemma 4 E2B/E4B (a20 G4VIS): one resized image, 3x3 pooled, no 3D positions
    G4(gemma4v::G4Mmproj, crate::image::FitRule),
}

#[cfg(test)]
mod qwen3vl_tests;

#[cfg(test)]
mod glm4v_tests;

#[cfg(test)]
mod gemma4v_tests;

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use mmproj::Mmproj;
#[allow(unused_imports)]
pub use tower::{encode, normalize_u8, Bug, EncodeOpts};
