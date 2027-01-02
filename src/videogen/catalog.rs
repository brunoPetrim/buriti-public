//! The catalog of video models. Every model runs ONLY in Buriti's own engine. One folder per model under `models/videogen/<id>/`
//! (the existing multi-file folder download: `.part` + SHA-256 per file + one atomic rename of the folder), so a folder of the right
//! name is installed only when every file of the entry is there.
//!
//! Sizes and SHA-256 come from the Hugging Face tree API (plain metadata reads, 2026-12-18; the `lfs.oid` of each file at a pinned
//! revision), never from memory. An entry whose hashes are not all known has `files: &[]` and `downloadable: false`: it is a DATA row
//! (the page lists it as "not available yet"), and a download without a checked SHA-256 is refused anyway.

use std::path::{Path, PathBuf};

macro_rules! wan_url {
    (GGUF, $rest:literal) => {
        concat!("https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/57437632ddd08bdcbd1508c866aa22e126ed51d2", $rest)
    };
    (UMT5, $rest:literal) => {
        concat!("https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7", $rest)
    };
    (TOKENIZER, $rest:literal) => {
        concat!("https://huggingface.co/google/umt5-xxl/resolve/66cb9e7e85526fe440a945569e42c72fb6cbc0ad", $rest)
    };
    (LICENSE) => {
        "https://raw.githubusercontent.com/Wan-Video/Wan2.2/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt"
    };
}

/// One file of a model folder.
pub struct VidFile {
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// What the arithmetic of the time and memory verdicts needs (all from the Wan 2.2 study, section 3 and 4).
pub struct VidArch {
    /// hidden size, feed-forward size and number of blocks of the DiT
    pub dim: u64,
    pub ffn: u64,
    pub layers: u64,
    /// pixels per latent cell (VAE stride) and per DiT token (VAE stride times the 2x2 patch); frames per latent frame
    pub vae_stride: u32,
    pub token_stride: u32,
    pub frames_per_latent: u32,
    /// latent channels
    pub z: u32,
    /// VAE decode work in million FLOP per output pixel-frame (about 15.6, from the study's estimate, +-2x)
    pub vae_mflop_per_voxel: f64,
    /// text encoder work in GFLOP per prompt token (2 x non-embedding parameters)
    pub text_gflop_per_token: f64,
    /// resident sizes in MiB of the three parts as the engine loads them (the text encoder is freed before the DiT is loaded)
    pub text_mb: u64,
    pub dit_mb: u64,
    pub vae_mb: u64,
}

pub struct VidEntry {
    /// folder name under `models/videogen/`, also the `model` of the routes
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    pub files: &'static [VidFile],
    pub license: &'static str,
    pub license_url: &'static str,
    /// one more plain sentence about what the licence asks of the user (English)
    pub license_note: &'static str,
    /// false while the licence text of the model has not been read (such an entry is never downloadable)
    pub licence_confirmed: bool,
    /// false for data rows (hashes missing, engine path not started): listed, never offered for download
    pub downloadable: bool,
    pub arch: VidArch,
    pub frames_default: u32,
    /// the most frames; every count must be 4k+1
    pub frames_max: u32,
    pub fps: u32,
    pub steps_default: u32,
    pub steps_max: u32,
    pub guidance: f32,
    /// flow-matching shift of the timestep schedule (upstream 5.0)
    pub shift: f32,
    /// the sizes ("WxH") the model accepts, smallest first; every side is a multiple of `arch.token_stride`
    pub sizes: &'static [&'static str],
    pub default_size: &'static str,
    /// the smallest size ("WxH") at which the model gives a recognisable picture. Below it (either side smaller, see `below_min_size`)
    /// a clip is only repeated tiles: nothing is refused, the page and the routes WARN (owner, 2027-01-01)
    pub min_size: &'static str,
    /// sizes below `min_size` that are accepted all the same, smallest first (fast clips that test the engine, with the warning);
    /// never in `sizes`, so the Compare screen and the "Help us" battery do not pick them
    pub sizes_small: &'static [&'static str],
    /// a plain sentence about how long a clip is (English)
    pub seconds_note: &'static str,
    /// the container the page asks the writer for (`mp4`, `webp`, `apng`)
    pub format: &'static str,
    pub speed_note: &'static str,
    /// true while the engine of this model has never been compared with a reference
    pub experimental: bool,
}

impl VidEntry {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// The 5B model: Apache 2.0 licence text, dense DiT of 30 blocks, text-to-video and image-to-video in one model.
pub static CATALOG: &[VidEntry] = &[
    VidEntry {
        id: "wan2.2-ti2v-5b",
        name: "Wan 2.2 TI2V 5B (Q4_K_M)",
        family: "Wan 2.2",
        files: &[
            VidFile { name: "dit.gguf", url: wan_url!(GGUF, "/Wan2.2-TI2V-5B-Q4_K_M.gguf"), size: 3_433_116_000, sha256: "95b19697b7f98e65b0a543640e9ca7b4dfec32e2a6e3731e8e10708be52655e2" },
            VidFile { name: "text_encoder.gguf", url: wan_url!(UMT5, "/umt5-xxl-encoder-Q4_K_M.gguf"), size: 3_655_145_312, sha256: "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40" },
            VidFile { name: "vae.safetensors", url: wan_url!(GGUF, "/VAE/Wan2.2_VAE.safetensors"), size: 1_409_400_960, sha256: "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156" },
            VidFile { name: "spiece.model", url: wan_url!(TOKENIZER, "/spiece.model"), size: 4_548_313, sha256: "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458" },
            VidFile { name: "LICENSE.txt", url: wan_url!(LICENSE), size: 11_357, sha256: "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4" },
        ],
        license: "Apache License 2.0",
        license_url: "https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt",
        license_note: "Free to use, including commercially, under the Apache License 2.0; the publisher claims no rights over what you generate and says you are fully accountable for how you use it (no harmful, illegal or misleading content). The text encoder (umT5, Google) and its tokenizer are also tagged Apache 2.0 on their pages. The weights here are a community quantisation (QuantStack, Q4_K_M) of the official model. Videos can be wrong: motion may be odd, faces and hands distorted, and the model cannot write readable text.",
        licence_confirmed: true,
        downloadable: true,
        arch: VidArch { dim: 3072, ffn: 14336, layers: 30, vae_stride: 16, token_stride: 32, frames_per_latent: 4, z: 48, vae_mflop_per_voxel: 15.6, text_gflop_per_token: 9.0, text_mb: 3_486, dit_mb: 3_274, vae_mb: 1_344 },
        frames_default: 9,
        frames_max: 81,
        fps: 24,
        steps_default: 30,
        steps_max: 50,
        guidance: 5.0,
        shift: 5.0,
        sizes: &["480x256", "640x352", "832x480"],
        default_size: "480x256",
        // measured on the real weights (2026-12-31 and 2027-01-01, one run each): 160x96 and 320x192 gave repeated tiles, 480x256 a picture
        min_size: "480x256",
        sizes_small: &["160x96", "320x192"],
        seconds_note: "9 frames at 24 per second are about a third of a second; 81 frames are about 3.4 seconds. Frame counts must be 4k+1 (9, 13, 17, ... 81).",
        format: "mp4",
        speed_note: "very slow on a processor: the smallest clip that gives a picture (480x256, 9 frames, 30 steps) took 75 minutes on an old 2-core laptop and 23 minutes on a 4-core server processor (one run each); larger and longer clips take many hours or days; sizes below 480x256 are faster but give only repeated tiles, not a picture; the page shows the estimate for your computer before you start",
        experimental: true,
    },
    // DATA ROW (not downloadable): the two 14B experts of the A14B models. The HighNoise Q4_K_M hash is known (study VIDEO-WAN22 section 2.2),
    // the LowNoise one was not read, and the engine path (second VAE, expert switch) is not started.
    VidEntry {
        id: "wan2.2-t2v-a14b",
        name: "Wan 2.2 T2V A14B (data only)",
        family: "Wan 2.2",
        files: &[],
        license: "Apache License 2.0",
        license_url: "https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt",
        license_note: "Apache License 2.0 (stated for the whole Wan 2.2 family by the publisher). About 19 GB on disk for the two experts at Q4_K_M; made for large machines. Not available yet: the engine part for this model is not written and a hash is missing.",
        licence_confirmed: true,
        downloadable: false,
        arch: VidArch { dim: 5120, ffn: 13824, layers: 40, vae_stride: 8, token_stride: 16, frames_per_latent: 4, z: 16, vae_mflop_per_voxel: 4.0, text_gflop_per_token: 9.0, text_mb: 3_486, dit_mb: 9_203, vae_mb: 512 },
        frames_default: 17,
        frames_max: 81,
        fps: 16,
        steps_default: 40,
        steps_max: 50,
        guidance: 4.0,
        shift: 12.0,
        sizes: &["416x240", "832x480"],
        default_size: "416x240",
        min_size: "416x240",
        sizes_small: &[],
        seconds_note: "16 frames per second, up to 81 frames (about 5 seconds).",
        format: "mp4",
        speed_note: "hopeless on a laptop processor (days or weeks); meant for big machines",
        experimental: true,
    },
    // DATA ROW: Mochi 1. Hashes were not read in the studies and the licence text is NOT confirmed: it stays out of the downloadable list.
    VidEntry {
        id: "mochi-1-preview",
        name: "Mochi 1 preview (data only)",
        family: "Mochi",
        files: &[],
        license: "To be confirmed",
        license_url: "https://huggingface.co/genmo/mochi-1-preview",
        license_note: "The licence text has not been read yet, so this model is not offered. Text-to-video only; a 2024 research preview.",
        licence_confirmed: false,
        downloadable: false,
        arch: VidArch { dim: 3072, ffn: 12288, layers: 48, vae_stride: 8, token_stride: 16, frames_per_latent: 6, z: 12, vae_mflop_per_voxel: 6.0, text_gflop_per_token: 9.0, text_mb: 3_486, dit_mb: 10_000, vae_mb: 1_000 },
        frames_default: 13,
        frames_max: 163,
        fps: 30,
        steps_default: 64,
        steps_max: 64,
        guidance: 6.0,
        shift: 1.0,
        sizes: &["480x848"],
        default_size: "480x848",
        min_size: "480x848",
        sizes_small: &[],
        seconds_note: "30 frames per second.",
        format: "mp4",
        speed_note: "not available",
        experimental: true,
    },
];

#[cfg(test)]
pub static TEST_ENTRY: VidEntry = VidEntry {
    id: "test-vid",
    name: "Test video model",
    family: "TEST",
    files: &[
        VidFile { name: "dit.gguf", url: "https://huggingface.co/test/test-vid/resolve/0000000000000000000000000000000000000000/dit.gguf", size: 1000, sha256: "1111111111111111111111111111111111111111111111111111111111111111" },
        VidFile { name: "vae.safetensors", url: "https://huggingface.co/test/test-vid/resolve/0000000000000000000000000000000000000000/vae.safetensors", size: 100, sha256: "2222222222222222222222222222222222222222222222222222222222222222" },
    ],
    license: "Test licence",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    licence_confirmed: true,
    downloadable: true,
    arch: VidArch { dim: 64, ffn: 128, layers: 2, vae_stride: 16, token_stride: 32, frames_per_latent: 4, z: 48, vae_mflop_per_voxel: 15.6, text_gflop_per_token: 0.01, text_mb: 10, dit_mb: 10, vae_mb: 10 },
    frames_default: 9,
    frames_max: 17,
    fps: 8,
    steps_default: 2,
    steps_max: 6,
    guidance: 5.0,
    shift: 5.0,
    sizes: &["64x32", "96x64"],
    default_size: "64x32",
    min_size: "64x32",
    sizes_small: &["32x32"],
    seconds_note: "Test.",
    format: "mp4",
    speed_note: "Test estimate.",
    experimental: false,
};

/// A test-only model that needs far more memory than any computer has.
#[cfg(test)]
pub static TEST_HUGE: VidEntry = VidEntry {
    id: "test-vid-huge",
    name: "Test huge video model",
    family: "TEST",
    files: &[VidFile { name: "dit.gguf", url: "https://huggingface.co/test/test-vid-huge/resolve/0000000000000000000000000000000000000000/dit.gguf", size: 1000, sha256: "3333333333333333333333333333333333333333333333333333333333333333" }],
    license: "Test licence",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    licence_confirmed: true,
    downloadable: true,
    arch: VidArch { dim: 64, ffn: 128, layers: 2, vae_stride: 16, token_stride: 32, frames_per_latent: 4, z: 48, vae_mflop_per_voxel: 15.6, text_gflop_per_token: 0.01, text_mb: 10, dit_mb: 100_000_000, vae_mb: 10 },
    frames_default: 9,
    frames_max: 17,
    fps: 8,
    steps_default: 2,
    steps_max: 6,
    guidance: 5.0,
    shift: 5.0,
    sizes: &["64x32"],
    default_size: "64x32",
    min_size: "64x32",
    sizes_small: &[],
    seconds_note: "Test.",
    format: "mp4",
    speed_note: "Test estimate.",
    experimental: false,
};

/// A test-only model with files whose licence text was NOT confirmed (it must never be downloadable).
#[cfg(test)]
pub static TEST_UNCONFIRMED: VidEntry = VidEntry {
    id: "test-vid-unconfirmed",
    name: "Test unconfirmed licence",
    family: "TEST",
    files: &[VidFile { name: "dit.gguf", url: "https://huggingface.co/test/test-vid-unconfirmed/resolve/0000000000000000000000000000000000000000/dit.gguf", size: 1000, sha256: "4444444444444444444444444444444444444444444444444444444444444444" }],
    license: "To be confirmed",
    license_url: "https://example.org/license",
    license_note: "Test note.",
    licence_confirmed: false,
    downloadable: true,
    arch: VidArch { dim: 64, ffn: 128, layers: 2, vae_stride: 16, token_stride: 32, frames_per_latent: 4, z: 48, vae_mflop_per_voxel: 15.6, text_gflop_per_token: 0.01, text_mb: 10, dit_mb: 10, vae_mb: 10 },
    frames_default: 9,
    frames_max: 17,
    fps: 8,
    steps_default: 2,
    steps_max: 6,
    guidance: 5.0,
    shift: 5.0,
    sizes: &["64x32"],
    default_size: "64x32",
    min_size: "64x32",
    sizes_small: &[],
    seconds_note: "Test.",
    format: "mp4",
    speed_note: "Test estimate.",
    experimental: false,
};

pub fn all() -> Vec<&'static VidEntry> {
    let mut v: Vec<&'static VidEntry> = CATALOG.iter().collect();
    #[cfg(test)]
    {
        v.push(&TEST_ENTRY);
        v.push(&TEST_HUGE);
        v.push(&TEST_UNCONFIRMED);
    }
    v
}

/// The official default negative prompt of Wan 2.2 (`sample_neg_prompt` in `wan/configs/shared_config.py` of the Wan-Video/Wan2.2 repository; it is
/// Chinese on purpose: the text encoder was trained with it). Read from that file on 2026-12-18; not translated, not edited.
pub const WAN_DEFAULT_NEGATIVE: &str = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

/// Planted bugs of round a25 (tests only): 1 = no default for any model, 2 = the recipe forgets the negative prompt.
pub fn plant_neg(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A25_NEGPROMPT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// The negative prompt used when the request does not give one: the Wan family has an official long default; the others have none.
/// (The test entries stand for Wan in the tests.)
pub fn default_negative(family: &str) -> &'static str {
    if plant_neg(1) {
        return "";
    }
    if family.starts_with("Wan") || (cfg!(test) && family == "TEST") {
        WAN_DEFAULT_NEGATIVE
    } else {
        ""
    }
}

pub fn find(id: &str) -> Option<&'static VidEntry> {
    all().into_iter().find(|e| e.id == id)
}

/// The entry named by a `model` field: the id or the display name (any case).
pub fn find_loose(s: &str) -> Option<&'static VidEntry> {
    let s = s.trim();
    all().into_iter().find(|e| e.id == s || e.name.eq_ignore_ascii_case(s))
}

/// `models/videogen/<id>`.
pub fn folder_of(models: &Path, id: &str) -> PathBuf {
    models.join("videogen").join(id)
}

/// Installed = the entry has files and the folder holds every one of them.
pub fn is_installed(models: &Path, e: &VidEntry) -> bool {
    let dir = folder_of(models, e.id);
    !e.files.is_empty() && dir.is_dir() && e.files.iter().all(|f| dir.join(f.name).is_file())
}

/// Parses `"WxH"` into pixels.
pub fn parse_size(s: &str) -> Option<(u32, u32)> {
    let (w, h) = s.split_once('x')?;
    let (w, h) = (w.parse::<u32>().ok()?, h.parse::<u32>().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// A frame count the models accept: 4k+1 (1 + a whole number of latent frames) and at least 1.
pub fn frames_ok(frames: u32, frames_per_latent: u32) -> bool {
    let n = frames_per_latent.max(1);
    frames >= 1 && (frames - 1) % n == 0
}

// ------------------------------------------------------------------------------------------------ the smallest size that gives a picture

/// Test-only: `BURITI_PLANT_A76_VIDSIZE=<n>` plants defect `n` in the minimum-size warning (read once per process). 1 = no size is ever
/// below the minimum, 2 = a size counts as small only when BOTH sides are smaller, 3 = the job status forgets the warning, 4 = the
/// `/v1/videos` object forgets it, 5 = the small sizes are refused instead of accepted with the warning, 6 = the catalog does not mark
/// the small sizes, 7 = the estimate route forgets the warning. Never true outside tests.
pub(crate) fn size_plant(n: u32) -> bool {
    static P: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    cfg!(test) && *P.get_or_init(|| std::env::var("BURITI_PLANT_A76_VIDSIZE").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
}

/// THE rule of the minimum size (the only place it is written): a clip is below the minimum when EITHER side is smaller than the
/// same side of `min`. Measured on the real Wan 2.2 TI2V-5B weights, one run each: 160x96 and 320x192 gave repeated tiles, 480x256 gave
/// a recognisable picture. This is not a defect of the engine: the model never saw frames that small. Nothing is refused because of it.
pub fn below_min_size(min: (u32, u32), width: u32, height: u32) -> bool {
    if size_plant(1) {
        return false;
    }
    if size_plant(2) {
        return width < min.0 && height < min.1;
    }
    width < min.0 || height < min.1
}

/// The rule for an entry and a size; an entry whose `min_size` cannot be read has no minimum.
pub fn is_small(e: &VidEntry, width: u32, height: u32) -> bool {
    parse_size(e.min_size).is_some_and(|m| below_min_size(m, width, height))
}

/// A size the routes accept for this model: one of its sizes, or one of the small ones (accepted with the warning, never refused).
pub fn size_accepted(e: &VidEntry, size: &str) -> bool {
    e.sizes.contains(&size) || (!size_plant(5) && e.sizes_small.contains(&size))
}

/// The English words of the warning (the `/v1/videos` object carries them as they are).
pub fn small_size_english(e: &VidEntry, width: u32, height: u32) -> String {
    format!("Below {} this model does not give a recognisable picture: a clip of {width}x{height} is only repeated tiles. It still runs, and faster; use it to test, not to see a result.", e.min_size)
}

/// The warning of a clip below the minimum size, as a coded message the page translates (`err_vid_small_size`, arguments: the size
/// asked for and the minimum), the same shape as the words of the time verdict and the reason of the memory verdict. `None` = no warning.
pub fn size_warning(e: &VidEntry, width: u32, height: u32) -> Option<String> {
    if !is_small(e, width, height) {
        return None;
    }
    Some(crate::errcode::coded_owned("err_vid_small_size", vec![format!("{width}x{height}"), e.min_size.to_string()], small_size_english(e, width, height)))
}

/// Every size the routes accept, smallest first, with the tokens of one latent frame and the mark of the rule (the page marks the
/// small ones in its list): `[{ "size": "160x96", "tokens_per_frame": 15, "below_min": true }, ...]`.
pub fn size_marks(e: &VidEntry) -> serde_json::Value {
    let stride = e.arch.token_stride.max(1);
    let mut all: Vec<(u64, &str, u32, u32)> = e.sizes_small.iter().chain(e.sizes.iter()).filter_map(|s| parse_size(s).map(|(w, h)| (u64::from(w) * u64::from(h), *s, w, h))).collect();
    all.sort_by_key(|a| a.0);
    serde_json::Value::Array(all.into_iter().map(|(_, s, w, h)| serde_json::json!({ "size": s, "tokens_per_frame": (w / stride) * (h / stride), "below_min": is_small(e, w, h) && !size_plant(6) })).collect())
}

#[cfg(test)]
mod size_tests {
    use super::*;

    /// Fails with `BURITI_PLANT_A76_VIDSIZE=1` (never small) and `=2` (both sides needed).
    #[test]
    fn a76_a_size_is_small_when_either_side_is_below_the_minimum() {
        let min = (480, 256);
        for (w, h) in [(160u32, 96u32), (320, 192), (448, 256), (480, 224), (832, 224), (320, 480)] {
            assert!(below_min_size(min, w, h), "{w}x{h} is below 480x256");
        }
        for (w, h) in [(480u32, 256u32), (640, 352), (832, 480), (480, 832), (512, 256)] {
            assert!(!below_min_size(min, w, h), "{w}x{h} is not below 480x256");
        }
    }

    /// The real entry: the measured sizes. Fails with `=1`, `=5` (the small sizes are refused) and `=6` (not marked).
    #[test]
    fn a76_the_wan_5b_warns_below_480x256_accepts_the_small_sizes_and_marks_them() {
        let e = find("wan2.2-ti2v-5b").unwrap();
        assert_eq!((e.min_size, e.default_size), ("480x256", "480x256"), "the default is the smallest size that gives a picture");
        for (s, small) in [("160x96", true), ("320x192", true), ("480x256", false), ("640x352", false), ("832x480", false)] {
            let (w, h) = parse_size(s).unwrap();
            assert!(size_accepted(e, s), "{s} is accepted: nothing is refused for being small");
            assert_eq!(is_small(e, w, h), small, "{s}");
            assert_eq!(size_warning(e, w, h).is_some(), small, "{s}");
        }
        assert!(!size_accepted(e, "512x288") && !size_accepted(e, "96x96"), "a size the model does not list is still refused");
        let w = size_warning(e, 160, 96).unwrap();
        assert_eq!(crate::errcode::code_of(&w).as_deref(), Some("err_vid_small_size"));
        let (_, args, en) = crate::errcode::parse(&w).unwrap();
        assert_eq!(args, vec!["160x96".to_string(), "480x256".to_string()]);
        assert!(en.contains("480x256") && en.contains("160x96") && en.contains("repeated tiles"), "{en}");
        let marks = size_marks(e);
        let got: Vec<(String, u64, bool)> = marks.as_array().unwrap().iter().map(|m| (m["size"].as_str().unwrap().to_string(), m["tokens_per_frame"].as_u64().unwrap(), m["below_min"].as_bool().unwrap())).collect();
        assert_eq!(got, vec![("160x96".to_string(), 15, true), ("320x192".to_string(), 60, true), ("480x256".to_string(), 120, false), ("640x352".to_string(), 220, false), ("832x480".to_string(), 390, false)]);
    }

    /// The lists and the rule cannot disagree, for every entry: a small size is below the minimum, a normal one is not, the minimum is a
    /// normal size, and every size is a multiple of the token stride. Fails with `=1` and `=2` (the test entry's 32x32 has one side equal).
    #[test]
    fn a76_the_small_sizes_and_the_rule_agree_for_every_entry() {
        for e in all() {
            assert!(e.sizes.contains(&e.min_size), "{}: the minimum is one of the sizes", e.id);
            for s in e.sizes {
                let (w, h) = parse_size(s).unwrap();
                assert!(!is_small(e, w, h), "{}: {s} is a normal size", e.id);
            }
            for s in e.sizes_small {
                let (w, h) = parse_size(s).unwrap();
                assert!(is_small(e, w, h), "{}: {s} is listed as small", e.id);
                assert!(!e.sizes.contains(s), "{}: {s} is in both lists", e.id);
                assert_eq!((w % e.arch.token_stride, h % e.arch.token_stride), (0, 0), "{}: {s}", e.id);
            }
        }
    }
}
