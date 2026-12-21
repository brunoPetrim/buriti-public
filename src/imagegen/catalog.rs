//! The catalog of image models (Tier 1: the lightest, few steps). Every model runs ONLY in Buriti's own engine (`native` is always
//! true: there is no other engine for images). One folder per model under `models/imagegen/<id>/`; the download is the existing
//! multi-file folder download (`.part` + SHA-256 per file + one atomic rename of the folder), so a folder of the right name is
//! installed only when every file of the entry is there.
//!
//! Hashes are the `X-Linked-ETag` of the Hugging Face file (a SHA-256), read over HTTP by ig0 (`SPEC.md`), never from memory. Where a
//! hash is not known yet the entry is not listed: a download without a checked SHA-256 is refused by the download manager.

use std::path::{Path, PathBuf};

/// `concat!` that also takes a `const` base (the pinned revision URL is written once).
macro_rules! concat_url {
    (OPENRAIL_TEXT) => {
        "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/462165984030d82259a11f4367a4eed129e94a7b/LICENSE.md"
    };
    (OPENRAIL_M_TEXT) => {
        "https://huggingface.co/spaces/CompVis/stable-diffusion-license/resolve/14d42d09bffd871b1666a084fc954a50cff72ac0/license.txt"
    };
    (LCM, $rest:literal) => {
        concat!("https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7/resolve/a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5", $rest)
    };
    (SDXS, $rest:literal) => {
        concat!("https://huggingface.co/IDKiro/sdxs-512-dreamshaper/resolve/76f720262bb051da75666b22c902a78c8e16c763", $rest)
    };
    (SDXL_BASE, $rest:literal) => {
        concat!("https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/462165984030d82259a11f4367a4eed129e94a7b", $rest)
    };
    (LIGHTNING, $rest:literal) => {
        concat!("https://huggingface.co/ByteDance/SDXL-Lightning/resolve/c9a24f48e1c025556787b0c58dd67a091ece2e44", $rest)
    };
    (SDXL_TURBO, $rest:literal) => {
        concat!("https://huggingface.co/stabilityai/sdxl-turbo/resolve/71153311d3dbb46851df1931d3ca6e939de83304", $rest)
    };
    (FLUX2, $rest:literal) => {
        concat!("https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/e7b7dc27f91deacad38e78976d1f2b499d76a294", $rest)
    };
    (FLUX2_DIT, $rest:literal) => {
        concat!("https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/a09d5bb51ac4000ccd9643d10e9db3ed14200508", $rest)
    };
    (QWEN3_4B, $rest:literal) => {
        concat!("https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b", $rest)
    };
    (SD_TURBO, $rest:literal) => {
        concat!("https://huggingface.co/stabilityai/sd-turbo/resolve/b261bac6fd2cf515557d5d0707481eafa0485ec2", $rest)
    };
}

/// One file of a model folder.
pub struct ImgFile {
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub struct ImgEntry {
    /// folder name under `models/imagegen/`, also the `model` of `POST /v1/images/generations`
    pub id: &'static str,
    pub name: &'static str,
    /// architecture family, shown as a chip (`SD 2.1`, `SDXL`, ...)
    pub family: &'static str,
    pub files: &'static [ImgFile],
    /// the licence line the page must show next to the model
    pub license: &'static str,
    pub license_url: &'static str,
    /// one more plain sentence about what the licence asks of the user (English; the page shows `img_license_<id>` when a translation exists)
    pub license_note: &'static str,
    /// RAM the model needs while it generates (weights as the engine loads them, text encoder, UNet and VAE activations), in MiB
    pub min_ram_mb: u64,
    pub default_steps: u32,
    /// the most steps the model is meant for (a distilled model draws well in 1 to 4)
    pub max_steps: u32,
    /// the side of the default square picture, in pixels
    pub default_size: u32,
    /// the square sizes the model accepts (pixels per side)
    pub sizes: &'static [u32],
    /// default guidance scale (0 = a single UNet pass, the distilled "turbo" models)
    pub guidance: f32,
    /// a plain, honest speed estimate (English; the page shows `img_speed_<id>` when a translation exists). An ESTIMATE, not a measurement.
    pub speed_note: &'static str,
    /// true while the model has only been tested on synthetic models, never run on real weights: the page shows an "experimental" badge
    pub experimental: bool,
}

impl ImgEntry {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// True when the folder carries the small decoder next to the full one, so the page can offer the choice.
    pub fn has_fast_decoder(&self) -> bool {
        self.files.iter().any(|f| f.name == "vae_tiny.safetensors")
    }
}

/// The models offered (the image-generation study: sizes and SHA-256 read over HTTP, the `X-Linked-ETag` of each file at a pinned revision; the
/// small files were downloaded and hashed). The folder is FLAT (the download manager takes plain file names): the diffusers sub-folders
/// became file name prefixes (`unet/diffusion_pytorch_model.fp16.safetensors` is `unet.safetensors`). `SDXS-512-DreamShaper` reads the same flat names; its
/// `vae.safetensors` is the TAESD decoder (the pipeline tells it from the full VAE by `vae_config.json`).
pub static CATALOG: &[ImgEntry] = &[ImgEntry {
    id: "sd-turbo",
    name: "SD-Turbo (Stability AI)",
    family: "SD 2.1 Turbo",
    files: &[
        ImgFile { name: "unet.safetensors", url: concat_url!(SD_TURBO, "/unet/diffusion_pytorch_model.fp16.safetensors"), size: 1_731_904_736, sha256: "40ec400881e27d1376c7c95c5bd495f407b33756e80eb6365e301c33a07af6e5" },
        ImgFile { name: "text_encoder.safetensors", url: concat_url!(SD_TURBO, "/text_encoder/model.fp16.safetensors"), size: 680_820_392, sha256: "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f" },
        ImgFile { name: "vae.safetensors", url: concat_url!(SD_TURBO, "/vae/diffusion_pytorch_model.fp16.safetensors"), size: 167_335_342, sha256: "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a" },
        ImgFile { name: "vocab.json", url: concat_url!(SD_TURBO, "/tokenizer/vocab.json"), size: 1_059_962, sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349" },
        ImgFile { name: "merges.txt", url: concat_url!(SD_TURBO, "/tokenizer/merges.txt"), size: 524_619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a" },
        ImgFile { name: "text_encoder_config.json", url: concat_url!(SD_TURBO, "/text_encoder/config.json"), size: 618, sha256: "9f6935d3d41bf8ce49b1d7ed912b29e770649d1aa3f3972215284f9397cd97d2" },
        ImgFile { name: "unet_config.json", url: concat_url!(SD_TURBO, "/unet/config.json"), size: 1867, sha256: "ca09d494527ebe13343006e22b4468d45bf12aa34e76cf03639b6dbba1fb5c6d" },
        ImgFile { name: "vae_config.json", url: concat_url!(SD_TURBO, "/vae/config.json"), size: 655, sha256: "699a58ef7ecf3bffa201a507a3eaa3eed7efabab457ac547bf82df798b52a9be" },
        ImgFile { name: "scheduler_config.json", url: concat_url!(SD_TURBO, "/scheduler/scheduler_config.json"), size: 553, sha256: "5599066c725fc2747a201fa3165ad7c8c3de3be629ce325451752e8f94c0d1ae" },
        ImgFile { name: "LICENSE.md", url: concat_url!(SD_TURBO, "/LICENSE.md"), size: 11_852, sha256: "d6f6b1a4dce5c852bd6d7d9482d002baf0ccdb71e662250b73be9eec8764ee8d" },
    ],
    license: "Stability AI Community License",
    license_url: "https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md",
    license_note: "Free for personal and non-commercial use. Commercial use is free only for organizations with less than USD 1 million of yearly revenue and only after registering with Stability AI; the license also has an acceptable use policy and asks that anything you publish with the model says \"Powered by Stability AI\". Pictures can be wrong: the model cannot write readable text and faces may be distorted.",
    min_ram_mb: 3000,
    default_steps: 1,
    max_steps: 4,
    default_size: 512,
    sizes: &[256, 384, 512],
    guidance: 0.0,
    speed_note: "about 2 minutes for a 512 x 512 picture and about 30 seconds for 256 x 256 on a 2-core laptop processor (an estimate from the arithmetic of the model, not measured); a faster computer takes less",
    experimental: false,
},
ImgEntry {
    id: "sdxs-512-dreamshaper",
    name: "SDXS-512 DreamShaper",
    family: "SD 1.5 SDXS",
    files: &[
        ImgFile { name: "unet.safetensors", url: concat_url!(SDXS, "/unet/diffusion_pytorch_model.safetensors"), size: 1_263_018_648, sha256: "a9cb7932239b22d318f20d80c0062be5f06c9e96b620d3719db49b31f23927cf" },
        ImgFile { name: "text_encoder.safetensors", url: concat_url!(SDXS, "/text_encoder/model.safetensors"), size: 492_265_168, sha256: "5cd76eb3ed326974cfd66795384e890742dfdb5a80f5f4e4cb1547d51ec75d86" },
        ImgFile { name: "vae.safetensors", url: concat_url!(SDXS, "/vae/diffusion_pytorch_model.safetensors"), size: 9_793_292, sha256: "d7956d561b1efbd861ad9b03fd8f01510f9e87eddc07bdfd20837009433f6ee5" },
        ImgFile { name: "vocab.json", url: concat_url!(SDXS, "/tokenizer/vocab.json"), size: 1_059_962, sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349" },
        ImgFile { name: "merges.txt", url: concat_url!(SDXS, "/tokenizer/merges.txt"), size: 524_619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a" },
        ImgFile { name: "text_encoder_config.json", url: concat_url!(SDXS, "/text_encoder/config.json"), size: 724, sha256: "52e29b35e93261515dc07bf248ec8398a729e54f1886e946f8c095ede26be29b" },
        ImgFile { name: "unet_config.json", url: concat_url!(SDXS, "/unet/config.json"), size: 1725, sha256: "cd3c93365b0b198163761cc39e1949412b96be7cd200bc17ae25fd16a1f976b1" },
        ImgFile { name: "vae_config.json", url: concat_url!(SDXS, "/vae/config.json"), size: 635, sha256: "ad96f19ac8241278e5a472fe8bfec939bc80addea71c17f2501019b712cda23d" },
        ImgFile { name: "scheduler_config.json", url: concat_url!(SDXS, "/scheduler/scheduler_config.json"), size: 480, sha256: "91d57030b1a965f4878c952acaaa84d6956b640697b69fc642a13d3bf83e5e9c" },
        // the SDXS repository has no license file: this is the standard CreativeML Open RAIL++-M text (from the SDXL base repository, pinned), kept next to the weights
        ImgFile { name: "LICENSE.md", url: concat_url!(OPENRAIL_TEXT), size: 14_109, sha256: "19b6998b569b53ac1fc2158a8a3202c8699a9a4605b47075715d9c96be7fb6d0" },
    ],
    license: "CreativeML Open RAIL++-M",
    license_url: "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/LICENSE.md",
    license_note: "Free to use, including commercially, under the CreativeML Open RAIL++-M license (the model page tags it that way but ships no license file; the standard text is saved next to the model), which forbids a list of harmful uses and asks you to pass the same restrictions on if you share the model. The model was trained from Dreamshaper 8, which is licensed under the related CreativeML OpenRAIL-M license with the same kind of restrictions. The small decoder inside it (TAESD) is MIT licensed. Pictures can be wrong: faces and hands may be distorted and the model cannot write readable text.",
    min_ram_mb: 2500,
    default_steps: 1,
    max_steps: 1,
    default_size: 512,
    sizes: &[256, 384, 512],
    guidance: 0.0,
    speed_note: "about 20 seconds for a 512 x 512 picture and about 5 seconds for 256 x 256 on a 2-core laptop processor (an estimate from the arithmetic of the model, not measured; about six times less work than SD-Turbo); a faster computer takes less",
    experimental: false,
},
ImgEntry {
    id: "lcm-dreamshaper-v7",
    name: "LCM Dreamshaper v7",
    family: "SD 1.5 LCM",
    files: &[
        // the repository has only 32-bit weights (no fp16 file): the UNet alone is 3.4 GB
        ImgFile { name: "unet.safetensors", url: concat_url!(LCM, "/unet/diffusion_pytorch_model.safetensors"), size: 3_438_495_328, sha256: "7be468469c513f8614a73423aa009581295fbd8c903703450632b2275c0145a9" },
        ImgFile { name: "text_encoder.safetensors", url: concat_url!(LCM, "/text_encoder/model.safetensors"), size: 492_265_168, sha256: "66262104f5099c84ad0e6ec156acae57b2292caebd4d7b8699327fa745145b76" },
        ImgFile { name: "vae.safetensors", url: concat_url!(LCM, "/vae/diffusion_pytorch_model.safetensors"), size: 334_643_268, sha256: "6bb865b3478d73053007b8a76f114010e26f1a1d2ea02dc0261464caa4289c2d" },
        // the small decoder (TAESD, MIT; the same 9.8 MB file the SDXS folder ships, madebyollin/taesd, same SD 1.x latent space): decodes in about
        // an eighth of the time of the full decoder above; the picture page lets the user choose (default: the small one)
        ImgFile { name: "vae_tiny.safetensors", url: concat_url!(SDXS, "/vae/diffusion_pytorch_model.safetensors"), size: 9_793_292, sha256: "d7956d561b1efbd861ad9b03fd8f01510f9e87eddc07bdfd20837009433f6ee5" },
        ImgFile { name: "vae_tiny_config.json", url: concat_url!(SDXS, "/vae/config.json"), size: 635, sha256: "ad96f19ac8241278e5a472fe8bfec939bc80addea71c17f2501019b712cda23d" },
        ImgFile { name: "vocab.json", url: concat_url!(LCM, "/tokenizer/vocab.json"), size: 1_059_962, sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349" },
        ImgFile { name: "merges.txt", url: concat_url!(LCM, "/tokenizer/merges.txt"), size: 524_619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a" },
        ImgFile { name: "text_encoder_config.json", url: concat_url!(LCM, "/text_encoder/config.json"), size: 610, sha256: "52ecba4b372628a36c2f81ebb44168c4684c916e8379ecf7165d61746c326794" },
        ImgFile { name: "unet_config.json", url: concat_url!(LCM, "/unet/config.json"), size: 1734, sha256: "49af23f70a2c86813bf1840421207a5269f27b0cd00f26585957e18595cfb816" },
        ImgFile { name: "vae_config.json", url: concat_url!(LCM, "/vae/config.json"), size: 651, sha256: "227351a7b39cccf60b28d965af26cc0204a80a84a59f367df57b9ad5bdd27c59" },
        ImgFile { name: "scheduler_config.json", url: concat_url!(LCM, "/scheduler/scheduler_config.json"), size: 539, sha256: "53b92058338ac5bee0713c90078f5ae113fe4372ee4d0b728dc5ca6b02f10482" },
        // the model repository has no license file: this is the CreativeML Open RAIL-M text of its Stable Diffusion 1.5 / Dreamshaper base (the CompVis license page, pinned)
        ImgFile { name: "LICENSE.md", url: concat_url!(OPENRAIL_M_TEXT), size: 14_385, sha256: "be351ebe7ac01bcdbb018639aadcfd38f136b7dc3f2a3d4d3a24db51d1b210ef" },
    ],
    license: "MIT (model page) on a CreativeML OpenRAIL-M base",
    license_url: "https://huggingface.co/spaces/CompVis/stable-diffusion-license/blob/14d42d09bffd871b1666a084fc954a50cff72ac0/license.txt",
    license_note: "The model page tags the weights MIT, but they were distilled from Dreamshaper 7, a Stable Diffusion 1.5 fine-tune licensed under CreativeML OpenRAIL-M, so the use restrictions of that license (a list of harmful uses, to be passed on to anyone you share the model with) are kept next to the model. Free to use, including commercially. Pictures can be wrong: faces and hands may be distorted and the model cannot write readable text. The small picture decoder it can use for a faster last step (TAESD, 9.8 MB) is MIT licensed.",
    min_ram_mb: 4500,
    default_steps: 4,
    max_steps: 8,
    default_size: 512,
    sizes: &[256, 384, 512],
    guidance: 8.0,
    speed_note: "about 6 minutes for a 512 x 512 picture in 4 steps and about 2 minutes for 256 x 256 on a 2-core laptop processor (measured once on such a laptop while other programs were busy, so take it as a rough upper figure; the first picture is slower while the 3.4 GB of weights are read from the disk); fewer steps are faster and a faster computer takes less",
    experimental: false,
},
ImgEntry {
    id: "sdxl-lightning-4step",
    name: "SDXL-Lightning 4-step (ByteDance)",
    family: "SDXL Lightning",
    files: &[
        // the distilled UNet is ByteDance's file; everything else is the stock text encoders, decoder and configs of SDXL base 1.0 (the
        // Lightning repository does not repeat them). 5.1 GB for the UNet alone: the largest single file of any catalog model.
        ImgFile { name: "unet.safetensors", url: concat_url!(LIGHTNING, "/sdxl_lightning_4step_unet.safetensors"), size: 5_135_149_736, sha256: "39a90a8a2a25c1372633c1e8eb1a96f85eab937bcb58cfc6ec9baf66242ec23c" },
        ImgFile { name: "text_encoder.safetensors", url: concat_url!(SDXL_BASE, "/text_encoder/model.fp16.safetensors"), size: 246_144_152, sha256: "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd" },
        ImgFile { name: "text_encoder_2.safetensors", url: concat_url!(SDXL_BASE, "/text_encoder_2/model.fp16.safetensors"), size: 1_389_382_176, sha256: "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4" },
        ImgFile { name: "vae.safetensors", url: concat_url!(SDXL_BASE, "/vae/diffusion_pytorch_model.fp16.safetensors"), size: 167_335_342, sha256: "bcb60880a46b63dea58e9bc591abe15f8350bde47b405f9c38f4be70c6161e68" },
        // tokenizer and tokenizer_2 of the SDXL repository are the same two files (same git blob ids) as the SD-Turbo ones hashed above
        ImgFile { name: "vocab.json", url: concat_url!(SDXL_BASE, "/tokenizer/vocab.json"), size: 1_059_962, sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349" },
        ImgFile { name: "merges.txt", url: concat_url!(SDXL_BASE, "/tokenizer/merges.txt"), size: 524_619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a" },
        ImgFile { name: "text_encoder_config.json", url: concat_url!(SDXL_BASE, "/text_encoder/config.json"), size: 565, sha256: "39b8b2e4b1949e36969caa425b6c81c68bace99198dd9078ce05d16ad401fe7f" },
        ImgFile { name: "unet_config.json", url: concat_url!(SDXL_BASE, "/unet/config.json"), size: 1680, sha256: "30ebc70750223e59006f7f2b4e1e6c102570aa19a9c4ae3e1fbe7591332dbae6" },
        ImgFile { name: "vae_config.json", url: concat_url!(SDXL_BASE, "/vae/config.json"), size: 642, sha256: "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264" },
        ImgFile { name: "scheduler_config.json", url: concat_url!(SDXL_BASE, "/scheduler/scheduler_config.json"), size: 479, sha256: "af3e45a949aff8b8341ab8b811429ec03fee857a700a1d9477363e4fff9666e2" },
        ImgFile { name: "LICENSE.md", url: concat_url!(LIGHTNING, "/LICENSE.md"), size: 14_143, sha256: "58a5efadd5103ca0906bfc86817ad2d02ebd0856a79e5034756cadd02fa97066" },
        ImgFile { name: "LICENSE-sdxl-base.md", url: concat_url!(OPENRAIL_TEXT), size: 14_109, sha256: "19b6998b569b53ac1fc2158a8a3202c8699a9a4605b47075715d9c96be7fb6d0" },
    ],
    license: "CreativeML Open RAIL++-M",
    license_url: "https://huggingface.co/ByteDance/SDXL-Lightning/blob/c9a24f48e1c025556787b0c58dd67a091ece2e44/LICENSE.md",
    license_note: "Free to use, including commercially, under the CreativeML Open RAIL++-M license: it forbids a list of harmful uses and asks you to pass the same restrictions on if you share the model. The weights are ByteDance's distillation of Stability AI's SDXL base 1.0, which has the same license; both license texts are saved next to the model. The model is drawn for 1024 x 1024 pictures; smaller sizes are faster but less reliable. Pictures can be wrong: faces and hands may be distorted and the model cannot reliably write readable text. Experimental: the engine's SDXL path has been tested with small synthetic models, not yet compared with a reference picture.",
    min_ram_mb: 8000,
    default_steps: 4,
    max_steps: 4,
    default_size: 1024,
    sizes: &[512, 768, 1024],
    guidance: 0.0,
    speed_note: "about 20 to 40 minutes for a 1024 x 1024 picture, 10 to 20 for 768 x 768 and 4 to 10 for 512 x 512 on a 2-core laptop processor (an estimate from the layer sizes: about 4 trillion multiply-adds per step at 1024 plus 5 for the decoder; not measured); it needs about 8 GB of free memory and the first picture also reads 5 GB from the disk; a faster computer takes less",
    experimental: true,
},
ImgEntry {
    id: "sdxl-turbo",
    name: "SDXL-Turbo (Stability AI)",
    family: "SDXL Turbo",
    files: &[
        // UNet, text encoders (the same two files as SDXL base: same hashes), decoder, tokenizer and licence from the Turbo repository
        // (vocab.json, merges.txt and LICENSE.md have the git blob ids of the SD-Turbo ones hashed above)
        ImgFile { name: "unet.safetensors", url: concat_url!(SDXL_TURBO, "/unet/diffusion_pytorch_model.fp16.safetensors"), size: 5_135_149_760, sha256: "48fa46161a745f48d4054df3fe13804ee255486bca893403b60373c188fd1bdb" },
        ImgFile { name: "text_encoder.safetensors", url: concat_url!(SDXL_TURBO, "/text_encoder/model.fp16.safetensors"), size: 246_144_152, sha256: "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd" },
        ImgFile { name: "text_encoder_2.safetensors", url: concat_url!(SDXL_TURBO, "/text_encoder_2/model.fp16.safetensors"), size: 1_389_382_176, sha256: "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4" },
        ImgFile { name: "vae.safetensors", url: concat_url!(SDXL_TURBO, "/vae/diffusion_pytorch_model.fp16.safetensors"), size: 167_335_342, sha256: "02ee4bd18e5d16e7fe5fc5b85b4aefa2cba6db28897f674226c9d6ddd2f34f06" },
        ImgFile { name: "vocab.json", url: concat_url!(SDXL_TURBO, "/tokenizer/vocab.json"), size: 1_059_962, sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349" },
        ImgFile { name: "merges.txt", url: concat_url!(SDXL_TURBO, "/tokenizer/merges.txt"), size: 524_619, sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a" },
        // the configs are SDXL base's (pinned, hashed): Turbo's own differ only in `sample_size` and the diffusers version. The
        // scheduler file is saved as `scheduler_turbo.json`, which tells the engine to use the ancestral sampler (`sdxl.rs`)
        ImgFile { name: "text_encoder_config.json", url: concat_url!(SDXL_BASE, "/text_encoder/config.json"), size: 565, sha256: "39b8b2e4b1949e36969caa425b6c81c68bace99198dd9078ce05d16ad401fe7f" },
        ImgFile { name: "unet_config.json", url: concat_url!(SDXL_BASE, "/unet/config.json"), size: 1680, sha256: "30ebc70750223e59006f7f2b4e1e6c102570aa19a9c4ae3e1fbe7591332dbae6" },
        ImgFile { name: "vae_config.json", url: concat_url!(SDXL_BASE, "/vae/config.json"), size: 642, sha256: "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264" },
        ImgFile { name: "scheduler_turbo.json", url: concat_url!(SDXL_BASE, "/scheduler/scheduler_config.json"), size: 479, sha256: "af3e45a949aff8b8341ab8b811429ec03fee857a700a1d9477363e4fff9666e2" },
        ImgFile { name: "LICENSE.md", url: concat_url!(SDXL_TURBO, "/LICENSE.md"), size: 11_852, sha256: "d6f6b1a4dce5c852bd6d7d9482d002baf0ccdb71e662250b73be9eec8764ee8d" },
    ],
    license: "Stability AI Community License",
    license_url: "https://huggingface.co/stabilityai/sdxl-turbo/blob/71153311d3dbb46851df1931d3ca6e939de83304/LICENSE.md",
    license_note: "Free for personal and non-commercial use. Commercial use is free only for organizations with less than USD 1 million of yearly revenue and only after registering with Stability AI; the license also has an acceptable use policy and asks that anything you publish with the model says \"Powered by Stability AI\". It does not fit a computer with 8 GB of memory. Pictures are 512 x 512 and can be wrong: the model cannot write readable text and faces may be distorted. Experimental: tested with small synthetic models only, never run on the real weights.",
    min_ram_mb: 8000,
    default_steps: 1,
    max_steps: 4,
    default_size: 512,
    sizes: &[512],
    guidance: 0.0,
    speed_note: "about 3 to 6 minutes for a 512 x 512 picture in 1 step on a 2-core laptop processor and 1 to 2 minutes more for each extra step (an estimate from the arithmetic of the model, not measured); it needs about 8 GB of free memory, so it does not fit a computer with 8 GB, and the first picture also reads 7 GB from the disk; a faster computer takes less",
    experimental: true,
},
ImgEntry {
    id: "flux2-klein-4b",
    name: "FLUX.2 klein 4B (Black Forest Labs)",
    family: "FLUX.2 klein",
    files: &[
        // the community Q4_K_M of the transformer (original tensor names), the official Q4_K_M of Qwen3-4B (its bf16 weights are
        // byte for byte the text encoder of the model repository, checked on three tensors over HTTP) and the picture decoder
        ImgFile { name: "flux2-dit.gguf", url: concat_url!(FLUX2_DIT, "/flux-2-klein-4b-Q4_K_M.gguf"), size: 2_604_311_104, sha256: "0b25d143c8469b342bc5af3bce92b783bf6b0636d285f7b2f75e38af63af9a15" },
        ImgFile { name: "text_encoder.gguf", url: concat_url!(QWEN3_4B, "/Qwen3-4B-Q4_K_M.gguf"), size: 2_497_280_256, sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5" },
        ImgFile { name: "vae.safetensors", url: concat_url!(FLUX2, "/vae/diffusion_pytorch_model.safetensors"), size: 168_120_878, sha256: "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04" },
        ImgFile { name: "vae_config.json", url: concat_url!(FLUX2, "/vae/config.json"), size: 821, sha256: "0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948" },
        ImgFile { name: "LICENSE.md", url: concat_url!(FLUX2, "/LICENSE.md"), size: 9_584, sha256: "ca02bc51900ab07789d1b70283329e7137f5af98f5161c23a1c81fc38a4af1fe" },
        ImgFile { name: "LICENSE-qwen3.txt", url: concat_url!(QWEN3_4B, "/LICENSE"), size: 11_544, sha256: "5de36594c10839788a8c589443a8ef9d8b8d17c65a1b5807206ae037fc36c6bd" },
    ],
    license: "Apache 2.0",
    license_url: "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md",
    license_note: "Free to use, including commercially, under the Apache License 2.0: the image transformer and the picture decoder by Black Forest Labs (the 4B model only; the 9B one has a non-commercial license and is not offered) and the Qwen3-4B text encoder by the Qwen team; the license texts are saved next to the model. Pictures can be wrong: faces and hands may be distorted and written text may be unreadable. Experimental: tested with small synthetic models only, never run on the real weights.",
    min_ram_mb: 5000,
    default_steps: 4,
    max_steps: 4,
    default_size: 512,
    sizes: &[512, 768, 1024],
    guidance: 0.0,
    speed_note: "very slow on a processor: about 20 to 45 minutes for a 512 x 512 picture in 4 steps on a 2-core laptop and one to two hours for 1024 x 1024 (an estimate from the layer sizes, about 5 trillion multiply-adds per step at 512, not measured); it needs about 5 GB of free memory and reads 5 GB from the disk",
    experimental: true,
},
super::zimage::ENTRY];

#[cfg(test)]
pub static TEST_ENTRY: ImgEntry = ImgEntry {
    id: "test-tiny",
    name: "Test model",
    family: "TEST",
    files: &[
        ImgFile { name: "model.safetensors", url: "https://huggingface.co/test/test-tiny/resolve/0000000000000000000000000000000000000000/model.safetensors", size: 1000, sha256: "1111111111111111111111111111111111111111111111111111111111111111" },
        ImgFile { name: "vocab.json", url: "https://huggingface.co/test/test-tiny/resolve/0000000000000000000000000000000000000000/vocab.json", size: 100, sha256: "2222222222222222222222222222222222222222222222222222222222222222" },
    ],
    license: "Test licence",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    min_ram_mb: 1000,
    default_steps: 2,
    max_steps: 8,
    default_size: 256,
    sizes: &[256, 384, 512],
    guidance: 0.0,
    speed_note: "Test estimate.",
    experimental: false,
};

/// A test-only model that needs far more memory than any computer has (the RAM refusal).
#[cfg(test)]
pub static TEST_HUGE: ImgEntry = ImgEntry {
    id: "test-huge",
    name: "Test huge model",
    family: "TEST",
    files: &[ImgFile { name: "model.safetensors", url: "https://huggingface.co/test/test-huge/resolve/0000000000000000000000000000000000000000/model.safetensors", size: 1000, sha256: "3333333333333333333333333333333333333333333333333333333333333333" }],
    license: "Test licence",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    min_ram_mb: 100_000_000,
    default_steps: 1,
    max_steps: 4,
    default_size: 256,
    sizes: &[256],
    guidance: 0.0,
    speed_note: "Test estimate.",
    experimental: false,
};

/// Whether the page shows the "experimental" badge for this model (the planted bugs of the tests flip it: `BURITI_PLANT_A21_IMGEXP=1` always false, `=2` always true).
pub fn is_experimental(e: &ImgEntry) -> bool {
    #[cfg(test)]
    match std::env::var("BURITI_PLANT_A21_IMGEXP").as_deref() {
        Ok("1") => return false,
        Ok("2") => return true,
        _ => {}
    }
    e.experimental
}

/// Entries the tests add at run time (leaked, never removed).
#[cfg(test)]
pub static EXTRA: std::sync::Mutex<Vec<&'static ImgEntry>> = std::sync::Mutex::new(Vec::new());

pub fn all() -> Vec<&'static ImgEntry> {
    let mut v: Vec<&'static ImgEntry> = CATALOG.iter().collect();
    #[cfg(test)]
    {
        v.push(&TEST_ENTRY);
        v.push(&TEST_HUGE);
        v.extend(EXTRA.lock().unwrap().iter().copied());
    }
    v
}

pub fn find(id: &str) -> Option<&'static ImgEntry> {
    all().into_iter().find(|e| e.id == id)
}

/// The entry named by a `model` field of the `/v1` route: the id, the display name (any case) or the name of one of its files.
pub fn find_loose(s: &str) -> Option<&'static ImgEntry> {
    let s = s.trim();
    all().into_iter().find(|e| e.id == s || e.name.eq_ignore_ascii_case(s) || e.files.iter().any(|f| f.name == s))
}

/// `models/imagegen/<id>`.
pub fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("imagegen").join(id)
}

/// Installed = the folder holds every file of the entry (the download renames the folder into place only when all are verified).
pub fn is_installed(models: &Path, e: &ImgEntry) -> bool {
    let dir = folder_of(models, e.id);
    dir.is_dir() && e.files.iter().all(|f| dir.join(f.name).is_file())
}
