//! The models of the image tools. One folder per model under `models/imgtools/<id>/` with one file, or more (`extra`: SAM 2.1 has two graphs
//! and keeps the weights of each in a second file); the download is the existing multi-file folder download (`.part` + SHA-256 per file + one
//! atomic rename), so a folder of the right name is installed only when its files are there and were verified.
//!
//! a70 (2026-12-28): `ben3` is a second choice for the background and `sam21-hiera-tiny` selects one object. Their addresses are pinned to a
//! commit and their hashes are the ones Hugging Face gives for the files (the two small SAM graphs were also hashed locally: the same).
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
    /// select an object with points (a70)
    Select,
}

/// One more file of an entry.
pub struct ExtraFile {
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

fn is_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::RemoveBg => "removebg",
            Kind::Upscale => "upscale",
            Kind::Select => "select",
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
    /// the other files of the folder (empty for most entries)
    pub extra: &'static [ExtraFile],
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
    /// True when the entry can be downloaded: the hash of every file is known.
    pub fn available(&self) -> bool {
        is_hash(self.sha256) && self.extra.iter().all(|x| is_hash(x.sha256))
    }

    /// The bytes of all the files.
    pub fn total_size(&self) -> u64 {
        self.size + self.extra.iter().map(|x| x.size).sum::<u64>()
    }
}

const APACHE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";
const DINOV3_URL: &str = "https://ai.meta.com/resources/models-and-libraries/dinov3-license/";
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
        extra: &[],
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
        extra: &[],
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
    // after U2-Netp on purpose: `for_kind(RemoveBg)` gives the small and fast one
    ToolEntry {
        id: "ben3",
        name: "BEN3 (remove background, finer edges, slow)",
        kind: Kind::RemoveBg,
        file: "ben3.onnx",
        url: "https://huggingface.co/PramaLLC/BEN3/resolve/65375e59851e9ce58ca5033bfa44f4ff75aa00d5/ben3.onnx",
        size: 431_727_379,
        sha256: "a8aee342cb7742e95cf1a3251201608e0978701c6ddc39598ca1b6fce7ccd4f3",
        extra: &[],
        license: "MIT (built on DINOv3, DINOv3 License)",
        license_url: DINOV3_URL,
        license_note: "The makers publish it under the MIT licence, subject to the licence of DINOv3 by Meta, the model it is built on.",
        limits: "The DINOv3 License does not allow military, nuclear, espionage or weapons use, asks you to follow trade control laws, and asks for a copy of its text when the model is shared.",
        credits: &[
            "BEN3 by Prama LLC (Maxwell Meyer, Jack Spruyt), MIT licence: https://huggingface.co/PramaLLC/BEN3",
            "Built on DINOv3 (ViT-B/16) by Meta, DINOv3 License.",
            "This is the open version: it leaves out the final refinement step (the fusion network) of the makers' commercial version, so its edges are not the ones that version gives.",
        ],
        min_ram_mb: 3000,
        speed_note: "Slow: about 2 minutes for one photo on the test laptop (2-core i7 of 2016, one photo measured), whatever the size of the picture. It needs about 3 GB of free memory.",
        experimental: true,
    },
    ToolEntry {
        id: "sam21-hiera-tiny",
        name: "SAM 2.1 tiny (select an object)",
        kind: Kind::Select,
        file: "vision_encoder.onnx",
        url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/vision_encoder.onnx",
        size: 354_238,
        sha256: "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
        // the names must stay as they are: each graph names its weight file
        extra: &[
            ExtraFile {
                file: "vision_encoder.onnx_data",
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/vision_encoder.onnx_data",
                size: 134_084_864,
                sha256: "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
            },
            ExtraFile {
                file: SAM_DECODER,
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/prompt_encoder_mask_decoder.onnx",
                size: 213_114,
                sha256: "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
            },
            ExtraFile {
                file: "prompt_encoder_mask_decoder.onnx_data",
                url: "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/prompt_encoder_mask_decoder.onnx_data",
                size: 20_958_208,
                sha256: "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
            },
        ],
        license: "Apache License 2.0",
        license_url: APACHE_URL,
        license_note: "You may use, change and share it, also for money, keeping the licence text and the credits.",
        limits: "",
        credits: &[
            "SAM 2.1 (Hiera tiny) by Meta, Apache License 2.0: https://huggingface.co/facebook/sam2.1-hiera-tiny",
            "The ONNX files are the export of the onnx-community group of Hugging Face (onnx-community/sam2.1-hiera-tiny-ONNX), not the makers' own upload.",
        ],
        min_ram_mb: 1200,
        speed_note: "Opening a picture took 28 seconds on the test laptop (2-core i7 of 2016, one photo measured), once per picture; after that each point took about half a second.",
        experimental: true,
    },
];

/// The graph of SAM 2.1 that turns points into masks.
pub const SAM_DECODER: &str = "prompt_encoder_mask_decoder.onnx";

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
    let dir = folder_of(models, e.id);
    file_path(models, e).is_file() && e.extra.iter().all(|x| dir.join(x.file).is_file())
}
