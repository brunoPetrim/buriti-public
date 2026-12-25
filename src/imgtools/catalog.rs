//! The two models of the image tools. One folder per model under `models/imgtools/<id>/` with ONE file; the download is the existing
//! multi-file folder download (`.part` + SHA-256 per file + one atomic rename), so a folder of the right name is installed only when its
//! file is there and was verified.
//!
//! HASHES: `sha256` is EMPTY until the lead downloads the file and fills it (nothing was downloaded while this was written). While it is empty
//! the entry is `available() == false`, the page shows it as "not available yet" and the download route refuses it. Hugging Face showed these
//! values for the LFS files when the tree listing was read over HTTP (data, not a download; NOT checked against the real bytes):
//! u2netp.onnx 309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8 (4,574,861 bytes),
//! realesr-general-x4v3.onnx 1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112 (4,866,417 bytes).
//! The downloads go through Hugging Face only (the download client accepts no other host).

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    RemoveBg,
    Upscale,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::RemoveBg => "removebg",
            Kind::Upscale => "upscale",
        }
    }
}

pub struct ToolEntry {
    /// folder name under `models/imgtools/`
    pub id: &'static str,
    pub name: &'static str,
    pub kind: Kind,
    /// the file inside the folder
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    /// SHA-256 of the file, lowercase hex; EMPTY = to be filled by the lead (the entry cannot be downloaded)
    pub sha256: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    /// one plain sentence about what the licence asks of the user (English)
    pub license_note: &'static str,
    /// a limit of use that the card must show (empty = none; both licences here have none)
    pub limits: &'static str,
    pub credits: &'static [&'static str],
    /// RAM the model needs, in MiB (an estimate from the arithmetic, for the memory chip)
    pub min_ram_mb: u64,
    /// a plain, honest speed note (English): an ESTIMATE, nothing ran on the real weights
    pub speed_note: &'static str,
    pub experimental: bool,
}

impl ToolEntry {
    /// True when the entry can be downloaded: its hash is known.
    pub fn available(&self) -> bool {
        self.sha256.len() == 64 && self.sha256.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    }
}

const APACHE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";
const BSD3_URL: &str = "https://opensource.org/license/bsd-3-clause";

pub static CATALOG: &[ToolEntry] = &[
    ToolEntry {
        id: "u2netp",
        name: "U2-Netp (remove background)",
        kind: Kind::RemoveBg,
        file: "u2netp.onnx",
        // TODO(lead): pin the commit of the repository instead of `main` once the file is downloaded
        url: "https://huggingface.co/BritishWerewolf/U-2-Netp/resolve/main/onnx/model.onnx",
        size: 4_574_861,
        sha256: "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        license: "Apache License 2.0",
        license_url: APACHE_URL,
        license_note: "You may use, change and share it, also for money, keeping the licence text and the credits.",
        limits: "",
        credits: &[
            "U2-Net by Xuebin Qin et al., Apache License 2.0: https://github.com/xuebinqin/U-2-Net",
            "The ONNX file is a community repackaging (Hugging Face, BritishWerewolf/U-2-Netp) of the file of the rembg project, not the makers' own upload.",
            "The model was trained on the DUTS dataset, which has its own terms of use that this licence does not cover.",
        ],
        min_ram_mb: 400,
        speed_note: "Estimate, not measured: one pass over a 320 x 320 square, a few seconds on a laptop CPU.",
        experimental: true,
    },
    ToolEntry {
        id: "realesr-general-x4v3",
        name: "Real-ESRGAN general x4 v3 (upscale)",
        kind: Kind::Upscale,
        file: "realesr-general-x4v3.onnx",
        // TODO(lead): pin the commit of the repository instead of `main` once the file is downloaded
        url: "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx",
        size: 4_866_417,
        sha256: "1940a93ee08283a0a7286183186357b1688fe9fa8ede74604b424586aaddf112",
        license: "BSD 3-Clause License",
        license_url: BSD3_URL,
        license_note: "You may use, change and share it, also for money, keeping the copyright notice and the licence text.",
        limits: "",
        credits: &[
            "Real-ESRGAN by Xintao Wang et al., BSD 3-Clause License, copyright (c) 2021 Xintao Wang: https://github.com/xinntao/Real-ESRGAN",
            "The ONNX file is a community export (Hugging Face, CoderViking/realesr-general-x4v3-onnx) of the official weights, not the makers' own upload.",
        ],
        min_ram_mb: 1500,
        speed_note: "Estimate, not measured: slow. Every 128 x 128 piece of the picture is a heavy network pass, so a one megapixel picture takes minutes on a laptop CPU. You can stop it at any time.",
        experimental: true,
    },
];

pub fn all() -> Vec<&'static ToolEntry> {
    CATALOG.iter().collect()
}

pub fn find(id: &str) -> Option<&'static ToolEntry> {
    CATALOG.iter().find(|e| e.id == id)
}

/// The entry that serves a kind of tool.
pub fn for_kind(kind: Kind) -> &'static ToolEntry {
    CATALOG.iter().find(|e| e.kind == kind).unwrap_or(&CATALOG[0])
}

/// `models/imgtools/<id>`.
pub fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("imgtools").join(id)
}

/// The model file of an installed entry.
pub fn file_path(models: &Path, e: &ToolEntry) -> PathBuf {
    folder_of(models, e.id).join(e.file)
}

pub fn is_installed(models: &Path, e: &ToolEntry) -> bool {
    file_path(models, e).is_file()
}
