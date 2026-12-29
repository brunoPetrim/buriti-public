//! The two files of the speaker models, downloaded together into `models/diar/speakers/` (each with its SHA-256 checked, one atomic rename).
//!
//! Which ones and why (checked on the Hugging Face API on 2026-12-28; sizes and hashes are the ones it lists, NOT computed from the bytes here):
//! * segmentation: `onnx-community/pyannote-segmentation-3.0`, a community ONNX conversion of `pyannote/segmentation-3.0`. Both say MIT. The original is
//!   a PyTorch pickle behind a form ("gated"); the conversion downloads without an account and MIT allows passing it on.
//! * speaker vectors: `Wespeaker/wespeaker-voxceleb-resnet34-LM`, the makers' own ONNX file, CC BY 4.0: the credit must be shown.
//! Not chosen: `pyannote/speaker-diarization-community-1` (CC BY 4.0, but behind a form and in pickles), and its ONNX copies (no licence stated).

use std::path::{Path, PathBuf};

use crate::download::PartSpec;

/// The folder under `models/diar/`, and the id of the download job is `diar`.
pub(crate) const FOLDER: &str = "speakers";
pub(crate) const JOB: &str = "diar";

pub(crate) struct ModelFile {
    pub file: &'static str,
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub credits: &'static [&'static str],
}

pub(crate) static FILES: [ModelFile; 2] = [
    ModelFile {
        file: "segmentation.onnx",
        name: "pyannote segmentation 3.0",
        url: "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx",
        size: 5_986_908,
        sha256: "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25",
        license: "MIT",
        license_url: "https://huggingface.co/pyannote/segmentation-3.0",
        credits: &[
            "pyannote segmentation 3.0 by the pyannote project, MIT License: https://huggingface.co/pyannote/segmentation-3.0",
            "The ONNX file is a community conversion (Hugging Face, onnx-community/pyannote-segmentation-3.0), not the makers' own upload.",
        ],
    },
    ModelFile {
        file: "embedding.onnx",
        name: "WeSpeaker ResNet34-LM (VoxCeleb)",
        url: "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/f0c48c298fd835726c27956a5d617bad7115627e/voxceleb_resnet34_LM.onnx",
        size: 26_530_309,
        sha256: "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
        license: "CC-BY-4.0",
        license_url: "https://creativecommons.org/licenses/by/4.0/",
        credits: &["Speaker vectors: WeSpeaker ResNet34-LM by the WeSpeaker project, trained on VoxCeleb2, CC BY 4.0, used without changes: https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM"],
    },
];

pub(crate) fn folder(models: &Path) -> PathBuf {
    models.join("diar").join(FOLDER)
}

pub(crate) fn installed(models: &Path) -> bool {
    let dir = folder(models);
    FILES.iter().all(|f| dir.join(f.file).is_file())
}

pub(crate) fn total_size() -> u64 {
    FILES.iter().map(|f| f.size).sum()
}

/// The files of the download. `base`: the fake server of the tests, which replaces the Hugging Face origin.
pub(crate) fn specs(base: Option<&str>) -> Vec<PartSpec> {
    FILES
        .iter()
        .map(|f| {
            let url = match (base, f.url.strip_prefix(crate::hf::PUBLIC_BASE)) {
                (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
                _ => f.url.to_string(),
            };
            PartSpec { url, name: f.file.to_string(), size: f.size, sha256: f.sha256.to_string() }
        })
        .collect()
}
