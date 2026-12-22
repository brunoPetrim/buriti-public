//! Curated catalog of MLX models (data only, generated from the research catalog of 2026-12-02; every file is pinned to a
//! commit revision in its URL and carries its SHA-256). Separate from `catalog.rs` (GGUF) on purpose. The data works on every
//! platform; only the actions are gated (`hfmodel::gate`).
//!
//! What is in: models the own engine can run in v1 (arch qwen2 / qwen3 / llama, 4-bit affine, group 64) with a licence that
//! allows redistribution of the link. 8-bit entries (D154) are requantized to Q8_0 at load. Gemma 3 1B (text model) is in since D154; left out on purpose: Phi, Gemma 3 4B and larger (RoPE scaling), the
//! DeepSeek-R1-0528 Qwen3 (rope yarn, `err_hf_rope`), Qwen2.5-3B (non-commercial licence), R1-Distill-Qwen-7B (no licence stated).
//! Only the files the loader reads are listed (config, tokenizer, chat template, safetensors and their index).
#![allow(dead_code)]

/// One file of a model folder (the loader needs only config.json, tokenizer.json, tokenizer_config.json and the safetensors).
#[derive(Clone, Copy, Debug)]
pub struct MlxFile {
    /// name inside the folder (plain file name, no directories)
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct MlxEntry {
    /// folder name under `models/mlx/` (plain `[A-Za-z0-9._-]{1,100}`)
    pub id: &'static str,
    pub name: &'static str,
    pub family: &'static str,
    /// month of release "YYYY-MM" (the lists of the Models page show the newest first)
    pub released: &'static str,
    /// engine architecture: qwen2 | qwen3 | llama
    pub arch: &'static str,
    pub params_b: f32,
    pub bits: u8,
    pub group: u16,
    pub license: &'static str,
    pub license_url: &'static str,
    pub source_repo: &'static str,
    pub ctx: u32,
    pub files: &'static [MlxFile],
    /// UI text key with the note of this model ("" = none)
    pub note_key: &'static str,
}

impl MlxEntry {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// Bytes of the weights (the `*.safetensors` files).
    pub fn weights_size(&self) -> u64 {
        self.files.iter().filter(|f| f.name.ends_with(".safetensors")).map(|f| f.size).sum()
    }
}

pub static MLX_CATALOG: &[MlxEntry] = &[
    MlxEntry {
        id: "qwen3-0.6b-4bit",
        released: "2025-04",
        name: "Qwen3-0.6B-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 0.60,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-0.6B-4bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/config.json", size: 937, sha256: "15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/model.safetensors", size: 335450584, sha256: "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/model.safetensors.index.json", size: 49731, sha256: "7b294141456f6904936db03c00bca50fb5f6198f652fe8483f9cd2a1018accfb" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-1.7b-4bit",
        released: "2025-04",
        name: "Qwen3-1.7B-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 1.70,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-1.7B-4bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/3b1b1768f8f8cf8351c712464f906e86c2b8269e/config.json", size: 937, sha256: "507a6701220524eb8b283425bf0856a9ae4f21f4052e563896ddd668994b1dc7" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/3b1b1768f8f8cf8351c712464f906e86c2b8269e/model.safetensors", size: 968080210, sha256: "0e86d9677e519323849eac1bc272caae88567a481ff188c431f70be543d9995f" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/3b1b1768f8f8cf8351c712464f906e86c2b8269e/model.safetensors.index.json", size: 49731, sha256: "1e3058d4ba4b04e4de35b74467725cbef90ff022198404218e48f21adc9cfa15" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/3b1b1768f8f8cf8351c712464f906e86c2b8269e/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit/resolve/3b1b1768f8f8cf8351c712464f906e86c2b8269e/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-4b-4bit",
        released: "2025-04",
        name: "Qwen3-4B-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 4.00,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-4B-4bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25/config.json", size: 937, sha256: "b5efdcf3b0035a3638e7228dad4d85f5c4a23f156eb7cdb0b44c8366a5d34d9b" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25/model.safetensors", size: 2263022529, sha256: "e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25/model.safetensors.index.json", size: 63924, sha256: "f7825defe5865d179c3b593173d37056be5f202dcb7153985cf74e75ecf1628b" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-4b-instruct-2507-4bit",
        released: "2025-08",
        name: "Qwen3-4B-Instruct-2507-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 4.02,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        ctx: 262144,
        files: &[
            MlxFile { name: "chat_template.jinja", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/chat_template.jinja", size: 4040, sha256: "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541" },
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/config.json", size: 938, sha256: "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/model.safetensors", size: 2263022417, sha256: "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/model.safetensors.index.json", size: 63964, sha256: "388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/resolve/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b/tokenizer_config.json", size: 5440, sha256: "4397cc477eb6d79715ccd2000accd6b3531928f30029665832fa1b255f24d2b9" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen3-8b-4bit",
        released: "2025-04",
        name: "Qwen3-8B-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 8.20,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-8B-4bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/545dc4251c05440727734bcd94334791f6ab0192/config.json", size: 939, sha256: "e5485285fd7e289e76e9cffa112f6dc2e3426519082f7db9b69041589f81a218" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/545dc4251c05440727734bcd94334791f6ab0192/model.safetensors", size: 4607835174, sha256: "f2d29621aab300336ad645567ff38c42aac755513006ef4e8a579cf7ef5256d8" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/545dc4251c05440727734bcd94334791f6ab0192/model.safetensors.index.json", size: 64065, sha256: "3fb25463b4078b1fc27159daa605190029c2e965f533bf0b1b594f96cbfceb8a" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/545dc4251c05440727734bcd94334791f6ab0192/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit/resolve/545dc4251c05440727734bcd94334791f6ab0192/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-14b-4bit",
        released: "2025-04",
        name: "Qwen3-14B-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 14.80,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-14B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-14B-4bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/config.json", size: 939, sha256: "a54ec18ffe24f3c909e9556471dc156ed9b3b61b872008831c7cba9d4768b4a5" },
            MlxFile { name: "model-00001-of-00002.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/model-00001-of-00002.safetensors", size: 5354381380, sha256: "5795efcfc7c96fd273e600562e8b111bfcc427415de9001d0a07e70cd99cff19" },
            MlxFile { name: "model-00002-of-00002.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/model-00002-of-00002.safetensors", size: 2953517134, sha256: "2814562d654fe2d541fd4682804a0ccaa400e79701872c8e9f5998cf9481fdf8" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/model.safetensors.index.json", size: 86266, sha256: "eb522fa2269e4a958bf625765bccde4a0677895a09eed23cdd8d1760dfc0259c" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-14B-4bit/resolve/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen2.5-0.5b-instruct-4bit",
        released: "2024-09",
        name: "Qwen2.5-0.5B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 0.49,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/config.json", size: 783, sha256: "b045e57ea90b8f1b35f89f954b176a5c1faa02bd0af2c89bcec191239d66cef4" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/model.safetensors", size: 278064920, sha256: "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/model.safetensors.index.json", size: 44209, sha256: "54001cb4c11197119c206dde28e7be08e5872aab6c6d271aed339ec77e84f870" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3/tokenizer_config.json", size: 7308, sha256: "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-1.5b-instruct-4bit",
        released: "2024-09",
        name: "Qwen2.5-1.5B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 1.54,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/config.json", size: 784, sha256: "636d3e2a15e8914b8cf82b05cc2288a811f9bd93c3bf1afc00cab701a70b47c0" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/model.safetensors", size: 868628559, sha256: "0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/model.safetensors.index.json", size: 51569, sha256: "6b98634d5044f0e2ad45228a374f8445904e571f1082392d08a6ce54f5d517ca" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/resolve/8b403126fc14f14cfc99bb4cfa72ecbc129ea677/tokenizer_config.json", size: 7308, sha256: "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-7b-instruct-4bit",
        released: "2024-09",
        name: "Qwen2.5-7B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 7.60,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-7B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/resolve/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed/config.json", size: 787, sha256: "1661a349986919d13820d3981623776138d50783d13e247cdc5b075a22b62698" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/resolve/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed/model.safetensors", size: 4284346255, sha256: "86110f368236b53cf4c2336f991a85703b17bcc60bb75f292b4002ec0219f071" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/resolve/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed/model.safetensors.index.json", size: 51711, sha256: "23cd562592dd96686d2e799eb02e4b578a4038b6045eaefe860d270cc060e24f" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/resolve/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit/resolve/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed/tokenizer_config.json", size: 7280, sha256: "4921d4cbae33349a9cb3b2ad3a7622efdea10a5d208c9f333c77b154aa714888" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-1.5b-instruct-4bit",
        released: "2024-09",
        name: "Qwen2.5-Coder-1.5B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 1.54,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/resolve/b3252a2f97102b1fb1571fec2c9b27219a8536be/config.json", size: 785, sha256: "0708e236aa7b7db3c01bf8a46200e1a92d57f20fa668a7c430154bd6a21cdba5" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/resolve/b3252a2f97102b1fb1571fec2c9b27219a8536be/model.safetensors", size: 868628559, sha256: "daeab4764fb420d161721791cf2e509e2de81a7af4223646e7bed2bf82c57b58" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/resolve/b3252a2f97102b1fb1571fec2c9b27219a8536be/model.safetensors.index.json", size: 51569, sha256: "6b98634d5044f0e2ad45228a374f8445904e571f1082392d08a6ce54f5d517ca" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/resolve/b3252a2f97102b1fb1571fec2c9b27219a8536be/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/resolve/b3252a2f97102b1fb1571fec2c9b27219a8536be/tokenizer_config.json", size: 7228, sha256: "dced901d401aa828f313a2baec70d0ce164653285812237b5285c7efd5b9e760" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-7b-instruct-4bit",
        released: "2024-09",
        name: "Qwen2.5-Coder-7B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 7.60,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/resolve/019cc73c45c770444708a6dd8690c66243cc5c80/config.json", size: 787, sha256: "08762352ba9fded858f24bdd7b8d2fe61aabe7bce1dfdb663db242d574c3e678" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/resolve/019cc73c45c770444708a6dd8690c66243cc5c80/model.safetensors", size: 4284346255, sha256: "56a3d94706833f753e6c6b47ea57af8ef638cd8cc1d74eca1142ba640b26060e" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/resolve/019cc73c45c770444708a6dd8690c66243cc5c80/model.safetensors.index.json", size: 51711, sha256: "23cd562592dd96686d2e799eb02e4b578a4038b6045eaefe860d270cc060e24f" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/resolve/019cc73c45c770444708a6dd8690c66243cc5c80/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/resolve/019cc73c45c770444708a6dd8690c66243cc5c80/tokenizer_config.json", size: 7308, sha256: "f7c61e32b7a17d19bf8e7037dcb74079a833e53ea9801f24008cac68458f03b7" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "llama-3.2-1b-instruct-4bit",
        released: "2024-09",
        name: "Llama-3.2-1B-Instruct-4bit",
        family: "Llama",
        arch: "llama",
        params_b: 1.24,
        bits: 4,
        group: 64,
        license: "Llama 3.2 Community License",
        license_url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit",
        source_repo: "mlx-community/Llama-3.2-1B-Instruct-4bit",
        ctx: 131072,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/resolve/08231374eeacb049a0eade7922910865b8fce912/config.json", size: 1121, sha256: "73bfb89e5a43c76ada2d7a9609862139578a71cfbb43e30bf5d4571026dd3741" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/resolve/08231374eeacb049a0eade7922910865b8fce912/model.safetensors", size: 695283921, sha256: "35e396644bca888eec399f9c0f843ec7fa78b8f8c5e06841661be62b4edf96dd" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/resolve/08231374eeacb049a0eade7922910865b8fce912/model.safetensors.index.json", size: 26159, sha256: "437f66af94c5f921f4fbe465341bdee4dc6a37ab8f29bbb12fd7caad577dedd7" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/resolve/08231374eeacb049a0eade7922910865b8fce912/tokenizer.json", size: 17209920, sha256: "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/resolve/08231374eeacb049a0eade7922910865b8fce912/tokenizer_config.json", size: 54558, sha256: "022d5ae3df4737998ab97d8f31ac2bcb4c06dd8ebe5a8aba2b4aceef1e5ea7d3" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "llama-3.2-3b-instruct-4bit",
        released: "2024-09",
        name: "Llama-3.2-3B-Instruct-4bit",
        family: "Llama",
        arch: "llama",
        params_b: 3.21,
        bits: 4,
        group: 64,
        license: "Llama 3.2 Community License",
        license_url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit",
        source_repo: "mlx-community/Llama-3.2-3B-Instruct-4bit",
        ctx: 131072,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/resolve/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/config.json", size: 1122, sha256: "c546925585e48f43890d9dc5150df4fec73dd3780d92961c5ace451934cc4cd6" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/resolve/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/model.safetensors", size: 1807496278, sha256: "d75e1ee0ea653cc5b76191ec934c7c0d568e94d4e47846619f1f4bc715b7b265" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/resolve/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/model.safetensors.index.json", size: 45720, sha256: "2ef31fa0b9dcda01f87835851d5e1d5a39ab6258ae618af6ea864c3747e556e4" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/resolve/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/tokenizer.json", size: 17209920, sha256: "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit/resolve/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e/tokenizer_config.json", size: 54558, sha256: "022d5ae3df4737998ab97d8f31ac2bcb4c06dd8ebe5a8aba2b4aceef1e5ea7d3" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "meta-llama-3.1-8b-instruct-4bit",
        released: "2024-07",
        name: "Meta-Llama-3.1-8B-Instruct-4bit",
        family: "Llama",
        arch: "llama",
        params_b: 8.03,
        bits: 4,
        group: 64,
        license: "Llama 3.1 Community License",
        license_url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        source_repo: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        ctx: 131072,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/241a666dad6cb93c8ff213d39a7f34a36bf26db4/config.json", size: 1017, sha256: "e809729d4bc2d0fa9a920c91165dfbf79875821c1b357df2aaf51bff07df382e" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/241a666dad6cb93c8ff213d39a7f34a36bf26db4/model.safetensors", size: 4517488999, sha256: "08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/241a666dad6cb93c8ff213d39a7f34a36bf26db4/model.safetensors.index.json", size: 52381, sha256: "9a76e05055778bb04cacb7aff616b378da0e57c87a181c932037a943efba5997" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/241a666dad6cb93c8ff213d39a7f34a36bf26db4/tokenizer.json", size: 9084449, sha256: "bbc1904d35169c542dffbe1f7589a5994ec7426d9e5b609d07bab876f32e97ab" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Meta-Llama-3.1-8B-Instruct-4bit/resolve/241a666dad6cb93c8ff213d39a7f34a36bf26db4/tokenizer_config.json", size: 55350, sha256: "0514fcf4017bff6ac7bba1cd68247b841060f3d942c2d428d929d5a932477085" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "mistral-7b-instruct-v0.3-4bit",
        released: "2024-05",
        name: "Mistral-7B-Instruct-v0.3-4bit",
        family: "Mistral",
        arch: "llama",
        params_b: 7.25,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        source_repo: "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/resolve/a4b8f870474b0eb527f466a03fbc187830d271f5/config.json", size: 721, sha256: "efc145d2f53d6d6ef2639be0556b4ecf6faac6cf8a7199ad2b7bb5ebcf443bdd" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/resolve/a4b8f870474b0eb527f466a03fbc187830d271f5/model.safetensors", size: 4077480215, sha256: "d7182d886f93a9efa73d6d556ee33ffe839a4e09e15965eeef46f295ab5b503d" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/resolve/a4b8f870474b0eb527f466a03fbc187830d271f5/model.safetensors.index.json", size: 52381, sha256: "525940738b16d210fdfd692a24752d050c15a50cbe208dd82b06204d640d687b" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/resolve/a4b8f870474b0eb527f466a03fbc187830d271f5/tokenizer.json", size: 1961548, sha256: "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/resolve/a4b8f870474b0eb527f466a03fbc187830d271f5/tokenizer_config.json", size: 138039, sha256: "e8fbcfef34d855dba2c7f1d91a2c5470cf493d00ecfd06488ce21e45325bc8ae" },
        ],
        note_key: "",
    },

    // Gemma 3 1B (D154)
    MlxEntry {
        id: "gemma-3-1b-it-4bit",
        released: "2025-03",
        name: "gemma-3-1b-it-4bit",
        family: "Gemma",
        arch: "gemma3",
        params_b: 1.00,
        bits: 4,
        group: 64,
        license: "Gemma Terms of Use",
        license_url: "https://ai.google.dev/gemma/terms",
        source_repo: "mlx-community/gemma-3-1b-it-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6/config.json", size: 1098, sha256: "8a92da3198f0d46af9d13b81f70950d3a673ddc2b2569fc3ea0d029cc3f9bf9e" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6/model.safetensors", size: 732577304, sha256: "229f1dfe07d60d4af01e7b2e356b3d33f00c2c1c1b02394d7b3a70e6700405de" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6/model.safetensors.index.json", size: 50542, sha256: "b479eca1f14de16218fc5f45aa270d008944cd3f261f78e90f9b718c8857faef" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6/tokenizer.json", size: 33384568, sha256: "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6/tokenizer_config.json", size: 1156999, sha256: "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "gemma-3-1b-it-8bit",
        released: "2025-03",
        name: "gemma-3-1b-it-8bit",
        family: "Gemma",
        arch: "gemma3",
        params_b: 1.00,
        bits: 8,
        group: 64,
        license: "Gemma Terms of Use",
        license_url: "https://ai.google.dev/gemma/terms",
        source_repo: "mlx-community/gemma-3-1b-it-8bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-8bit/resolve/7b963136f21d05ca8b367c93a9c47a7944ad281a/config.json", size: 1098, sha256: "11609c5a184ab6c9dfc05cbff358e91b14116f150676997cbe5e0642a5102296" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-8bit/resolve/7b963136f21d05ca8b367c93a9c47a7944ad281a/model.safetensors", size: 1383448829, sha256: "c0795eea60413fc455178c1d81f78bcf382af17ca530da4ddcf3838bc63746e8" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-8bit/resolve/7b963136f21d05ca8b367c93a9c47a7944ad281a/model.safetensors.index.json", size: 50543, sha256: "b29b2ad4ed2d6e49e18c27d16f4762de972fc6ae7ebc54c720368db7e3cd6c58" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-8bit/resolve/7b963136f21d05ca8b367c93a9c47a7944ad281a/tokenizer.json", size: 33384568, sha256: "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-8bit/resolve/7b963136f21d05ca8b367c93a9c47a7944ad281a/tokenizer_config.json", size: 1156999, sha256: "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1" },
        ],
        note_key: "",
    },
    // 8-bit (D154)
    MlxEntry {
        id: "qwen3-0.6b-8bit",
        released: "2025-04",
        name: "Qwen3-0.6B-8bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 0.60,
        bits: 8,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-0.6B-8bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-8bit/resolve/11de96878523501bcaa86104e3c186de07ff9068/config.json", size: 937, sha256: "9f387dcb1bf045cadb34a36e67569abd73c00e5322603df2b19d0c0f8cc9d240" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-8bit/resolve/11de96878523501bcaa86104e3c186de07ff9068/model.safetensors", size: 633442994, sha256: "3ad5c96e0a476d4eee48e9f525d0ee0a3f1830b3e5b8e17b441de0661e921397" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-8bit/resolve/11de96878523501bcaa86104e3c186de07ff9068/model.safetensors.index.json", size: 49731, sha256: "45addf7779cdbd5af18d92f9f7b79c188f6ebbf32cff7b4ae7dbe68a91340ebc" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-8bit/resolve/11de96878523501bcaa86104e3c186de07ff9068/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-0.6B-8bit/resolve/11de96878523501bcaa86104e3c186de07ff9068/tokenizer_config.json", size: 10219, sha256: "8e7dd4250db58b2a29792562d727b2715dc0fe79a94b446caa4c07db39eceba6" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-1.7b-8bit",
        released: "2025-04",
        name: "Qwen3-1.7B-8bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 1.70,
        bits: 8,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-1.7B-8bit",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-8bit/resolve/8c24f6782a91421513803ce527a27dcc560ab904/config.json", size: 937, sha256: "a1b1e21c63d5a1b9b6c6829138aeb3146256b6c4803a7064a6268f00f8b2526d" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-8bit/resolve/8c24f6782a91421513803ce527a27dcc560ab904/model.safetensors", size: 1828306541, sha256: "91362cba4bbb481560ef149af63d88f2a542071c4c63df919b6021afd9fdee7e" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-8bit/resolve/8c24f6782a91421513803ce527a27dcc560ab904/model.safetensors.index.json", size: 49732, sha256: "45c1f4ce8a2a35c75fbf973ffd70928f99d8072c3f94e6ffb656bc6c9ecf5ecd" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-8bit/resolve/8c24f6782a91421513803ce527a27dcc560ab904/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-8bit/resolve/8c24f6782a91421513803ce527a27dcc560ab904/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-4b-instruct-2507-4bit-dwq",
        released: "2025-08",
        name: "Qwen3-4B-Instruct-2507-4bit-DWQ-2510",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 4.02,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510",
        ctx: 262144,
        files: &[
            MlxFile { name: "chat_template.jinja", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/chat_template.jinja", size: 2630, sha256: "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326" },
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/config.json", size: 990, sha256: "387b98441ee36d609cb2657646fb8ab7cedaecbff1c83422e4d4a61b4f49e8a3" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/model.safetensors", size: 2263022417, sha256: "bf7129c6518c5743080e687855a6ae4a4fb307de5d6239a18527d270dd960f69" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/model.safetensors.index.json", size: 63964, sha256: "388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit-DWQ-2510/resolve/c073725c8ac051eabad9d64f4dcd3019d1072559/tokenizer_config.json", size: 5405, sha256: "4b5f2f80f84faefe8420e1616671adb1dd3d7e632038d34b1f0e3a1363a51059" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen3-4b-instruct-2507-8bit",
        released: "2025-08",
        name: "Qwen3-4B-Instruct-2507-8bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 4.02,
        bits: 8,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-4B-Instruct-2507-8bit",
        ctx: 262144,
        files: &[
            MlxFile { name: "chat_template.jinja", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/chat_template.jinja", size: 4040, sha256: "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541" },
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/config.json", size: 938, sha256: "68ce9c3e88935e44b3d9388317f021b90c52cb799b868a361d12857bd1b3b80b" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/model.safetensors", size: 4274158989, sha256: "a6d98b6b22bd3928f0a9e38aea84c085e678bba1e03d028f21cbf6e0f6ed9f2c" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/model.safetensors.index.json", size: 63964, sha256: "4280602bc990ad062cb84fc5027f22567b5f3c7f22c10bf5860482c420c4b5ae" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-8bit/resolve/0e42af58449718de7931ee04f28191fbe6c43a56/tokenizer_config.json", size: 5404, sha256: "355f2b4e5bad7b01f11ef6cb68ebc176f61b95c3276092ea225b1bea0e01e95c" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-0.5b-instruct-4bit",
        released: "2024-11",
        name: "Qwen2.5-Coder-0.5B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 0.49,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit/resolve/6b16732e5af5cd9bd600186ad59fa618867ef7a4/config.json", size: 863, sha256: "3542f21e28bfe8422fe98249af39a5b7770fa41ca7d60cda1b72906c2c53b998" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit/resolve/6b16732e5af5cd9bd600186ad59fa618867ef7a4/model.safetensors", size: 278064920, sha256: "162e6341bc937d1880cc7f76fbb80831f4fb30684345c59a7b055a5c716d25bd" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit/resolve/6b16732e5af5cd9bd600186ad59fa618867ef7a4/model.safetensors.index.json", size: 44209, sha256: "54001cb4c11197119c206dde28e7be08e5872aab6c6d271aed339ec77e84f870" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit/resolve/6b16732e5af5cd9bd600186ad59fa618867ef7a4/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit/resolve/6b16732e5af5cd9bd600186ad59fa618867ef7a4/tokenizer_config.json", size: 7306, sha256: "7e88129d9769a0b14b1587a7d5e829fe93ac0e1511636471fdfc0811951418e6" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen3-4b-thinking-2507-4bit",
        released: "2025-08",
        name: "Qwen3-4B-Thinking-2507-4bit",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 4.02,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-4B-Thinking-2507-4bit",
        ctx: 262144,
        files: &[
            MlxFile { name: "chat_template.jinja", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/chat_template.jinja", size: 4049, sha256: "3802169b2a02b81e6adb7ab4f64f91ff02db753c8c3a64a01c35192d3a61d8d7" },
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/config.json", size: 938, sha256: "574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/model.safetensors", size: 2263022417, sha256: "9c585b6c3c297620fd703df86a0c3caa86464bac4d92fee457804332aa04999e" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/model.safetensors.index.json", size: 63964, sha256: "388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-4B-Thinking-2507-4bit/resolve/627b019c66f22d4de0a641d289b41497651a55c9/tokenizer_config.json", size: 5404, sha256: "355f2b4e5bad7b01f11ef6cb68ebc176f61b95c3276092ea225b1bea0e01e95c" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen3-1.7b-4bit-dwq",
        released: "2025-04",
        name: "Qwen3-1.7B-4bit-DWQ-053125",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 1.70,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-1.7B-4bit-DWQ-053125",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-DWQ-053125/resolve/d6bbe6e29ce92f9600a0d50dbf828a535998ab44/config.json", size: 937, sha256: "507a6701220524eb8b283425bf0856a9ae4f21f4052e563896ddd668994b1dc7" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-DWQ-053125/resolve/d6bbe6e29ce92f9600a0d50dbf828a535998ab44/model.safetensors", size: 968080210, sha256: "ed7dca4ac3106b31b291a22010a1836cd3fa0ee64a0a7a5afaf8564962060aa6" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-DWQ-053125/resolve/d6bbe6e29ce92f9600a0d50dbf828a535998ab44/model.safetensors.index.json", size: 49731, sha256: "1e3058d4ba4b04e4de35b74467725cbef90ff022198404218e48f21adc9cfa15" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-DWQ-053125/resolve/d6bbe6e29ce92f9600a0d50dbf828a535998ab44/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-DWQ-053125/resolve/d6bbe6e29ce92f9600a0d50dbf828a535998ab44/tokenizer_config.json", size: 9762, sha256: "3c0884a30471f4f542dc89630f62a380bb70a341fafda826136a7be921fec7ea" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "qwen3-8b-4bit-dwq",
        released: "2025-04",
        name: "Qwen3-8B-4bit-DWQ",
        family: "Qwen3",
        arch: "qwen3",
        params_b: 8.20,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-8B-4bit-DWQ",
        ctx: 40960,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit-DWQ/resolve/abdc7a619e12b13119e292c889ebf8e90f4ef592/config.json", size: 939, sha256: "e5485285fd7e289e76e9cffa112f6dc2e3426519082f7db9b69041589f81a218" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit-DWQ/resolve/abdc7a619e12b13119e292c889ebf8e90f4ef592/model.safetensors", size: 4607835164, sha256: "a25eb19f9d31a47225a86970c75b7661323c2561b5a38aafd4547538b2ed0709" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit-DWQ/resolve/abdc7a619e12b13119e292c889ebf8e90f4ef592/model.safetensors.index.json", size: 64065, sha256: "3fb25463b4078b1fc27159daa605190029c2e965f533bf0b1b594f96cbfceb8a" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit-DWQ/resolve/abdc7a619e12b13119e292c889ebf8e90f4ef592/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-8B-4bit-DWQ/resolve/abdc7a619e12b13119e292c889ebf8e90f4ef592/tokenizer_config.json", size: 9706, sha256: "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0" },
        ],
        note_key: "mlx_note_hybrid",
    },
    MlxEntry {
        id: "gemma-3-1b-it-4bit-dwq",
        released: "2025-03",
        name: "gemma-3-1b-it-4bit-DWQ",
        family: "Gemma",
        arch: "gemma3",
        params_b: 1.00,
        bits: 4,
        group: 64,
        license: "Gemma Terms of Use",
        license_url: "https://ai.google.dev/gemma/terms",
        source_repo: "mlx-community/gemma-3-1b-it-4bit-DWQ",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit-DWQ/resolve/6dc100ee65f695d785473a2da26bba90209423e4/config.json", size: 1127, sha256: "e6e19a8254f8235ddc4ee6b767324a03effee4d888840e875ef675e0e855251f" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit-DWQ/resolve/6dc100ee65f695d785473a2da26bba90209423e4/model.safetensors", size: 732577751, sha256: "50497b1c3b41e2fa8f793c75153b2197b66d713c3ebff1f18fb4cf02f5b442e8" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit-DWQ/resolve/6dc100ee65f695d785473a2da26bba90209423e4/model.safetensors.index.json", size: 50542, sha256: "b479eca1f14de16218fc5f45aa270d008944cd3f261f78e90f9b718c8857faef" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit-DWQ/resolve/6dc100ee65f695d785473a2da26bba90209423e4/tokenizer.json", size: 33384568, sha256: "4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/gemma-3-1b-it-4bit-DWQ/resolve/6dc100ee65f695d785473a2da26bba90209423e4/tokenizer_config.json", size: 1156999, sha256: "bfe25c2735e395407beb78456ea9a6984a1f00d8c16fa04a8b75f2a614cf53e1" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-14b-instruct-4bit",
        released: "2024-11",
        name: "Qwen2.5-Coder-14B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 14.70,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/config.json", size: 867, sha256: "7a2e85de5e0e115e6aaea7cb71091c5833aa29786fc748ef1d7e607e3a3a18f2" },
            MlxFile { name: "model-00001-of-00002.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/model-00001-of-00002.safetensors", size: 5353840273, sha256: "784b0c89d3e006f49cb8547aba1f2f4e99b365ab4380cf202655ca04c87d7ac3" },
            MlxFile { name: "model-00002-of-00002.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/model-00002-of-00002.safetensors", size: 2955653960, sha256: "a1b7516f1926070177601698661494dfc68c2de1d98e7c43ba910a0d1d7dfbbe" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/model.safetensors.index.json", size: 107336, sha256: "635d985ebf00b6a25daba71b7eba4d5ec8be7902c15104a79312fe947f44b121" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-14B-Instruct-4bit/resolve/29efdbab55a161237ab1e432a3abaf6c7ae2b477/tokenizer_config.json", size: 7306, sha256: "7e88129d9769a0b14b1587a7d5e829fe93ac0e1511636471fdfc0811951418e6" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-32b-instruct-4bit",
        released: "2024-11",
        name: "Qwen2.5-Coder-32B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 32.50,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-32B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-32B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/config.json", size: 867, sha256: "a4054d0840b87c2feabea6fb2014bcd5b672500b2ec4dfec6f63a31d7a6ed785" },
            MlxFile { name: "model-00001-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/model-00001-of-00004.safetensors", size: 5366582717, sha256: "1b35365ad06cde22ea1bba74b0b746817c61c92db686fbc0fec64c02629e0821" },
            MlxFile { name: "model-00002-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/model-00002-of-00004.safetensors", size: 5335712920, sha256: "434c73dc8841a16be740f2fc50cd246822a009a547037c19d3ad7aaa590f8b10" },
            MlxFile { name: "model-00003-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/model-00003-of-00004.safetensors", size: 5366641934, sha256: "6bae5f14badf37ba02af86b66761e94dd3f4f144e9cd3bf5eff9654ff1369d66" },
            MlxFile { name: "model-00004-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/model-00004-of-00004.safetensors", size: 2362540888, sha256: "0a0676a0509f81121f390e088791dd4420ecfbf9ffcf07609261facc8ed324ee" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/model.safetensors.index.json", size: 143017, sha256: "7b6da9b2b1f3ebd698ae15f9fcf6ba3099e742ec07e5d383f28b7cb77a4d16db" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-32B-Instruct-4bit/resolve/d1e3b690c8e225d7795bccddf971ca6be68b2012/tokenizer_config.json", size: 7306, sha256: "7e88129d9769a0b14b1587a7d5e829fe93ac0e1511636471fdfc0811951418e6" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen2.5-coder-3b-instruct-4bit",
        released: "2024-11",
        name: "Qwen2.5-Coder-3B-Instruct-4bit",
        family: "Qwen2.5",
        arch: "qwen2",
        params_b: 3.09,
        bits: 4,
        group: 64,
        license: "Qwen Research License (non-commercial)",
        license_url: "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit",
        ctx: 32768,
        files: &[
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/resolve/3dd939c621c08e5753d5b89f35a2642cd83b98ca/config.json", size: 865, sha256: "814fefdcfda3055e4de85557bf7f33abfff411cb68667d1b77566c562a5f0697" },
            MlxFile { name: "model.safetensors", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/resolve/3dd939c621c08e5753d5b89f35a2642cd83b98ca/model.safetensors", size: 1736293090, sha256: "d448aef7ea541ec604ec05f6aef13b80a0017c6cc7acb9261a005e0358995db9" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/resolve/3dd939c621c08e5753d5b89f35a2642cd83b98ca/model.safetensors.index.json", size: 66290, sha256: "7edb73f1af3c860b1344ece4abe04b258246afdfeba4cb39d3b84a0459890bee" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/resolve/3dd939c621c08e5753d5b89f35a2642cd83b98ca/tokenizer.json", size: 7031673, sha256: "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/resolve/3dd939c621c08e5753d5b89f35a2642cd83b98ca/tokenizer_config.json", size: 7306, sha256: "7e88129d9769a0b14b1587a7d5e829fe93ac0e1511636471fdfc0811951418e6" },
        ],
        note_key: "",
    },
    MlxEntry {
        id: "qwen3-coder-30b-a3b-instruct-4bit",
        released: "2025-07",
        name: "Qwen3-Coder-30B-A3B-Instruct-4bit",
        family: "Qwen3",
        arch: "qwen3moe",
        params_b: 30.50,
        bits: 4,
        group: 64,
        license: "Apache-2.0",
        license_url: "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/LICENSE",
        source_repo: "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",
        ctx: 262144,
        files: &[
            MlxFile { name: "chat_template.jinja", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/chat_template.jinja", size: 6722, sha256: "672e747c77e990320152343b0a4951222e40de5645297905d89afba05586d827" },
            MlxFile { name: "config.json", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/config.json", size: 10897, sha256: "8200545374776769bfd5ae4a30533990c96ca1cad625a9500194f46a8549fa13" },
            MlxFile { name: "model-00001-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/model-00001-of-00004.safetensors", size: 5321473414, sha256: "25c6d0a62e02224605774ce2e9dc9a8c95910cde33557b938e55a368da1b5212" },
            MlxFile { name: "model-00002-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/model-00002-of-00004.safetensors", size: 5366644780, sha256: "7007ce495b063155207c3e8b4038771d0d751655274cb6b76c42b8d9c0624412" },
            MlxFile { name: "model-00003-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/model-00003-of-00004.safetensors", size: 5276887419, sha256: "a14f5bfdd0cd72ee6e71e7f0bc72f6fcde4d78a2da7ee0665f8cf071ac7d2675" },
            MlxFile { name: "model-00004-of-00004.safetensors", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/model-00004-of-00004.safetensors", size: 1216066381, sha256: "0ea3484a221d674b60c604ea20cb5e5418a2cfd9e61df72c0d7fb5b1622ff5b4" },
            MlxFile { name: "model.safetensors.index.json", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/model.safetensors.index.json", size: 119598, sha256: "c100efb419233c6be585014ebd9f5a8c2a4fe9de63be6271172f0f70f1c315ea" },
            MlxFile { name: "tokenizer.json", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/tokenizer.json", size: 11422654, sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4" },
            MlxFile { name: "tokenizer_config.json", url: "https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit/resolve/6e302ea604ad9ab206367e2c501d1571023e7b6d/tokenizer_config.json", size: 5405, sha256: "05a2d456eb807c8368fe6b60101b1d1160d6889071a751ed08576b96e77e01cd" },
        ],
        note_key: "",
    },
];

pub fn find(id: &str) -> Option<&'static MlxEntry> {
    MLX_CATALOG.iter().find(|e| e.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// every entry says when the model came out ("YYYY-MM"): the Models page lists the newest first
    #[test]
    fn every_entry_has_a_release_month() {
        for e in MLX_CATALOG.iter() {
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
        assert!(MLX_CATALOG.len() >= 10);
        for (i, e) in MLX_CATALOG.iter().enumerate() {
            assert!(!e.id.is_empty() && e.id.len() <= 100 && !e.id.contains("..") && e.id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')), "{}", e.id);
            assert!(!e.id.ends_with(".partdir"));
            assert!(MLX_CATALOG[i + 1..].iter().all(|o| o.id != e.id), "duplicate id {}", e.id);
            assert!(matches!(e.arch, "qwen2" | "qwen3" | "qwen3moe" | "llama" | "gemma3"), "{}", e.id);
            assert!(matches!(e.bits, 4 | 8) && e.group == 64, "{}", e.id);
            assert!(e.ctx >= 1024 && e.params_b > 0.0 && e.license_url.starts_with("https://") && !e.license.is_empty());
            for need in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
                assert!(e.files.iter().any(|f| f.name == need), "{} lacks {need}", e.id);
            }
            assert!(e.weights_size() > 0 && e.weights_size() < e.total_size() + 1);
            for (j, f) in e.files.iter().enumerate() {
                // plain names, pinned to a commit, hash present, no duplicates
                assert!(!f.name.is_empty() && !f.name.contains(['/', '\\', ':', '\0']) && !f.name.contains("..") && !f.name.starts_with('.') && !f.name.ends_with(".part"), "{}", f.name);
                assert!(e.files[j + 1..].iter().all(|o| !o.name.eq_ignore_ascii_case(f.name)));
                let rest = f.url.strip_prefix(&format!("https://huggingface.co/{}/resolve/", e.source_repo)).unwrap_or_else(|| panic!("url {}", f.url));
                let (rev, name) = rest.split_once('/').unwrap();
                assert!(is_hex(rev, 40), "unpinned revision in {}", f.url);
                assert_eq!(name, f.name);
                assert!(is_hex(f.sha256, 64) && f.size > 0, "{} {}", e.id, f.name);
            }
            // one revision per model
            let revs: std::collections::HashSet<&str> = e.files.iter().map(|f| f.url.split("/resolve/").nth(1).unwrap().split('/').next().unwrap()).collect();
            assert_eq!(revs.len(), 1, "{}", e.id);
        }
    }

    #[test]
    fn find_by_id() {
        assert!(find("qwen3-0.6b-4bit").is_some());
        assert!(find("nope").is_none());
        assert!(find("mlx/qwen3-0.6b-4bit").is_none());
    }

    #[test]
    fn sizes_are_plausible() {
        let e = find("qwen3-0.6b-4bit").unwrap();
        assert_eq!(e.total_size(), 937 + 335450584 + 49731 + 11422654 + 9706);
    }
}
