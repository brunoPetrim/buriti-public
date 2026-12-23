//! Text to speech: the front ends (text normalisation and grapheme-to-phoneme conversion) that
//! the future "Audio generation" tab needs before any acoustic model. Pure Rust, no crate, no
//! espeak-ng (a GPL C library that users must never need, see CLAUDE.md).
//!
//! Only the Brazilian Portuguese front end exists today (`g2p::pt`).

// nothing calls the front end yet (the "Audio generation" tab comes later): keep the build quiet
#![allow(dead_code)]

pub mod g2p;
