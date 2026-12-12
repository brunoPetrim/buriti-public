//! Curated catalog of plain FLOAT Hugging Face safetensors models (bf16 / f16 folders) for the "Safetensors" tab. Data only; the
//! same shape as `catalog_mlx.rs` (every file pinned to a full commit revision in its URL, with its SHA-256 and size) and the same
//! verified downloader. Hashes: LFS files from the Hub listing (`?blobs=true`) at the pinned revision; small files stored in git
//! have no SHA-256 there, so they were downloaded once, checked against the git blob id of the listing and hashed (D145/D149/D189).
//!
//! `evidence` (shown on the card, never more than what was run):
//! * `validated`: compared with llama.cpp by logits in earlier work (D145 Qwen3-0.6B bf16, D154 Gemma 3 1B bf16).
//! * `tested`: ran and passed the checks of the Safetensors round (token ids against a GGUF tokenizer, greedy text, logits against a
//!   GGUF of the same model when one existed locally, converter round trip). NOT compared with llama.cpp.
//! A model that failed those checks is not listed. The folders live in `models/mlx/<id>` like every folder model.
#![allow(dead_code)]

pub use crate::catalog_mlx::MlxFile as StFile;

#[derive(Clone, Copy, Debug)]
pub struct StEntry {
    /// folder name under `models/mlx/` (plain `[A-Za-z0-9._-]{1,100}`)
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    /// month of release "YYYY-MM" (the lists of the Models page show the newest first)
    pub released: &'static str,
    /// engine architecture: qwen2 | qwen3 | llama | gemma3
    pub arch: &'static str,
    pub params_b: f32,
    /// the dtype of the weights as stored: "bf16" or "f16" (2 bytes per parameter)
    pub dtype: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub source_repo: &'static str,
    pub ctx: u32,
    /// number of languages as the GGUF catalog writes it ("" = not stated)
    pub langs: &'static str,
    /// filter uses: "chat" | "code"
    pub uses: &'static [&'static str],
    /// "validated" | "tested"
    pub evidence: &'static str,
    pub files: &'static [StFile],
    pub note_key: &'static str,
}

impl StEntry {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
    /// Bytes of the weights (the `*.safetensors` files); bf16/f16 is 2 bytes per parameter.
    pub fn weights_size(&self) -> u64 {
        self.files.iter().filter(|f| f.name.ends_with(".safetensors")).map(|f| f.size).sum()
    }
    /// Memory the engine needs for the weights: it holds the folder in memory as stored, so the weights size (the KV cache and
    /// activations come on top, the `fit` verdict counts them).
    pub fn ram_bytes(&self) -> u64 {
        self.weights_size()
    }
}

pub static ST_CATALOG: &[StEntry] = &[
    StEntry {
        id: "qwen3-0.6b-bf16",
        released: "2025-04",
        name: "Qwen3-0.6B (bf16)",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 0.60,
        dtype: "bf16",
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-0.6B-bf16",
        ctx: 40960,
        langs: "100+",
        uses: &["chat"],
        evidence: "validated",
        files: &[
            StFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-bf16/resolve/42096995f6402fde107068cf530136fe64b604f8/config.json", size: 784, sha256: "332d56de2e5cde28245ac8b1776639bf9f7ed55fc911dfd2399ae8872acee2a9" },
            StFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-bf16/resolve/42096995f6402fde107068cf530136fe64b604f8/model.safetensors", size: 1192134983, sha256: "bfe05e58f5acdecd38e5f3e64c82071682683a73db0e57fd437523885a49f2ff" },
            StFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-bf16/resolve/42096995f6402fde107068cf530136fe64b604f8/model.safetensors.index.json", size: 22148, sha256: "34238e9a50ea68c6c54c9d23a50f3839867ea8b5d63462121593571ebd37d64f" },
            StFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-bf16/resolve/42096995f6402fde107068cf530136fe64b604f8/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            StFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-bf16/resolve/42096995f6402fde107068cf530136fe64b604f8/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    StEntry {
        id: "gemma-3-1b-it-bf16",
        released: "2025-03",
        name: "Gemma 3 1B it (bf16)",
        family: "Gemma 3",
        arch: "gemma3",
        params_b: 1.30,
        dtype: "bf16",
        license: "Gemma Terms of Use",
        license_url: "https://ai.google.dev/gemma/terms",
        source_repo: "mlx-community/gemma-3-1b-it-bf16",
        ctx: 32768,
        langs: "",
        uses: &["chat"],
        evidence: "validated",
        files: &[
            StFile { name: "config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-bf16/resolve/60444cd9d4be58ce6995614c6551b4d8db047483/config.json", size: 945, sha256: "56f00abf203e8b1a104072f827d5984462f6f7cd3e9b5384f49e5842ac2cf1f9" },
            StFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-bf16/resolve/60444cd9d4be58ce6995614c6551b4d8db047483/model.safetensors", size: 2603791060, sha256: "8fdc602dfc5169e03d379baa2f5c4e239d92dee8685263c6f975e889356c9969" },
            StFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-bf16/resolve/60444cd9d4be58ce6995614c6551b4d8db047483/model.safetensors.index.json", size: 24837, sha256: "005396cb135c57458f9e51f8319414daf3d3d4259baa40b9a89d4bce60394c0e" },
            StFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-bf16/resolve/60444cd9d4be58ce6995614c6551b4d8db047483/tokenizer.json", size: 33384568, sha256: "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795" },
            StFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-bf16/resolve/60444cd9d4be58ce6995614c6551b4d8db047483/tokenizer_config.json", size: 1156999, sha256: "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1" },
        ],
        note_key: "",
    },
    StEntry {
        id: "qwen2.5-0.5b-instruct-bf16",
        released: "2024-09",
        name: "Qwen2.5-0.5B-Instruct (bf16)",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 0.49,
        dtype: "bf16",
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE",
        source_repo: "Qwen/Qwen2.5-0.5B-Instruct",
        ctx: 32768,
        langs: "29+",
        uses: &["chat"],
        evidence: "tested",
        files: &[
            StFile { name: "config.json", url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/config.json", size: 659, sha256: "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45" },
            StFile { name: "model.safetensors", url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors", size: 988097824, sha256: "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe" },
            StFile { name: "tokenizer.json", url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json", size: 7031645, sha256: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539" },
            StFile { name: "tokenizer_config.json", url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json", size: 7305, sha256: "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583" },
        ],
        note_key: "",
    },
    StEntry {
        id: "llama-3.2-1b-instruct-bf16",
        released: "2024-09",
        name: "Llama 3.2 1B Instruct (bf16)",
        family: "Llama 3.2",
        arch: "llama",
        params_b: 1.24,
        dtype: "bf16",
        license: "Llama 3.2 Community",
        license_url: "https://www.llama.com/llama3_2/license/",
        source_repo: "unsloth/Llama-3.2-1B-Instruct",
        ctx: 131072,
        langs: "8",
        uses: &["chat"],
        evidence: "tested",
        files: &[
            StFile { name: "chat_template.jinja", url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/5a8abab4a5d6f164389b1079fb721cfab8d7126c/chat_template.jinja", size: 3827, sha256: "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4" },
            StFile { name: "config.json", url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/5a8abab4a5d6f164389b1079fb721cfab8d7126c/config.json", size: 894, sha256: "dfb67fd8afe73a1c75245824ef9d64a6ba8983025447e3bf76aa1ea57ee46152" },
            StFile { name: "model.safetensors", url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/5a8abab4a5d6f164389b1079fb721cfab8d7126c/model.safetensors", size: 2471645608, sha256: "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f" },
            StFile { name: "tokenizer.json", url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/5a8abab4a5d6f164389b1079fb721cfab8d7126c/tokenizer.json", size: 17209920, sha256: "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b" },
            StFile { name: "tokenizer_config.json", url: "https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/5a8abab4a5d6f164389b1079fb721cfab8d7126c/tokenizer_config.json", size: 54669, sha256: "9ddd255c19fe319c8d4e891163540382e9fbda99f394674f2a929efc47d57458" },
        ],
        note_key: "",
    },
];

pub fn find(id: &str) -> Option<&'static StEntry> {
    ST_CATALOG.iter().find(|e| e.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// every entry says when the model came out ("YYYY-MM"): the Models page lists the newest first
    #[test]
    fn every_entry_has_a_release_month() {
        for e in ST_CATALOG.iter() {
            let b = e.released.as_bytes();
            let ok = b.len() == 7 && b[4] == b'-' && b[..4].iter().all(u8::is_ascii_digit) && b[5..].iter().all(u8::is_ascii_digit) && matches!(&e.released[5..], "01" | "02" | "03" | "04" | "05" | "06" | "07" | "08" | "09" | "10" | "11" | "12");
            assert!(ok, "{}: released {:?} is not a YYYY-MM month", e.id, e.released);
        }
    }

    fn is_hex(s: &str, n: usize) -> bool {
        s.len() == n && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    }

    #[test]
    fn the_catalog_is_well_formed() {
        assert!(ST_CATALOG.len() >= 4);
        for (i, e) in ST_CATALOG.iter().enumerate() {
            assert!(!e.id.is_empty() && e.id.len() <= 100 && !e.id.contains("..") && e.id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')), "{}", e.id);
            assert!(!e.id.ends_with(".partdir"));
            assert!(ST_CATALOG[i + 1..].iter().all(|o| o.id != e.id), "duplicate id {}", e.id);
            assert!(crate::catalog_mlx::find(e.id).is_none(), "{} collides with an MLX id", e.id);
            assert!(matches!(e.arch, "qwen2" | "qwen3" | "llama" | "gemma3" | "mistral"), "{}", e.id);
            assert!(matches!(e.dtype, "bf16" | "f16"), "{}", e.id);
            assert!(matches!(e.evidence, "validated" | "tested"), "{}", e.id);
            assert!(!e.uses.is_empty() && e.uses.iter().all(|u| matches!(*u, "chat" | "code")), "{}", e.id);
            assert!(e.ctx >= 1024 && e.params_b > 0.0 && e.license_url.starts_with("https://") && !e.license.is_empty());
            for need in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
                assert!(e.files.iter().any(|f| f.name == need), "{} lacks {need}", e.id);
            }
            assert!(e.files.iter().any(|f| f.name.ends_with(".safetensors")));
            assert!(e.weights_size() > 0 && e.weights_size() < e.total_size() + 1);
            // bf16/f16 is 2 bytes per parameter: the weights agree with the parameter count within 15% (tied embeddings, rounding of the count)
            let expect = e.params_b as f64 * 1e9 * 2.0;
            assert!((e.weights_size() as f64 - expect).abs() < expect * 0.15, "{}: {} bytes for {} B parameters", e.id, e.weights_size(), e.params_b);
            for (j, f) in e.files.iter().enumerate() {
                assert!(!f.name.is_empty() && !f.name.contains(['/', '\\', ':', '\0']) && !f.name.contains("..") && !f.name.starts_with('.') && !f.name.ends_with(".part"), "{}", f.name);
                assert!(e.files[j + 1..].iter().all(|o| !o.name.eq_ignore_ascii_case(f.name)));
                let rest = f.url.strip_prefix(&format!("https://huggingface.co/{}/resolve/", e.source_repo)).unwrap_or_else(|| panic!("url {}", f.url));
                let (rev, name) = rest.split_once('/').unwrap();
                assert!(is_hex(rev, 40), "unpinned revision in {}", f.url);
                assert_eq!(name, f.name);
                assert!(is_hex(f.sha256, 64) && f.size > 0, "{} {}", e.id, f.name);
            }
            let revs: std::collections::HashSet<&str> = e.files.iter().map(|f| f.url.split("/resolve/").nth(1).unwrap().split('/').next().unwrap()).collect();
            assert_eq!(revs.len(), 1, "{}", e.id);
        }
    }

    #[test]
    fn the_two_validated_models_are_the_ones_of_the_earlier_comparisons() {
        // D145 / D154: revisions and hashes of the manifests in tools/
        let q = find("qwen3-0.6b-bf16").unwrap();
        assert_eq!(q.evidence, "validated");
        let w = q.files.iter().find(|f| f.name == "model.safetensors").unwrap();
        assert_eq!(w.sha256, "bfe05e58f5acdecd38e5f3e64c82071682683a73db0e57fd437523885a49f2ff");
        assert!(w.url.contains("42096995f6402fde107068cf530136fe64b604f8"));
        let g = find("gemma-3-1b-it-bf16").unwrap();
        assert_eq!(g.evidence, "validated");
        assert_eq!(g.files.iter().find(|f| f.name == "model.safetensors").unwrap().sha256, "8fdc602dfc5169e03d379baa2f5c4e239d92dee8685263c6f975e889356c9969");
        assert!(ST_CATALOG.iter().filter(|e| e.evidence == "validated").count() == 2, "only the two models of earlier work are `validated`");
    }

    #[test]
    fn find_by_id() {
        assert!(find("qwen3-0.6b-bf16").is_some());
        assert!(find("mlx/qwen3-0.6b-bf16").is_none());
        assert!(find("qwen3-0.6b-4bit").is_none());
    }
}
