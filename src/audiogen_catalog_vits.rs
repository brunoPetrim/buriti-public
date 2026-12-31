// Single-language VITS voices for interface languages that had no voice (a74, 2026-12-31): Hausa, Igbo, Yoruba, Khmer and Bengali. One graph per voice,
// the text goes in as characters (no text-to-phoneme step, numbers are not spelled out), 22.05 kHz. The engine: `audiogen/vits.rs`.
//
// Every fact below was read on 2026-12-31 from the Hugging Face API (`/api/models/<repo>?blobs=true`) and the model cards at the pinned revisions: the
// sizes and the SHA-256 of the graphs are the LFS values of the API (the five graphs were also downloaded as data and hashed: the same values); the small
// JSON files are not LFS files, they were downloaded and hashed. Licences as the cards say them that day:
//   - Hausa, Yoruba: Coqui TTS v0.6.2 models `hau/openbible/vits` and `yor/openbible/vits`, CC BY-SA 4.0 in the Coqui model list (card of the export).
//   - Igbo: multilingual-tts/VITS-OpenBible-Igbo, CC BY-SA 4.0, trained on davidguzmanr/open-bible-resources; the export keeps the licence.
//   - Khmer: sengtha/khmer-tts-female-v2, CC BY-SA 4.0, trained on the DDD-Cambodia corpus (CC BY-SA 4.0, as the card says).
//   - Bengali: Coqui TTS v0.13.3 model `bn/custom/vits-male`, Apache 2.0 in the Coqui model list; the card does NOT say what recordings it was trained on.
// CC BY-SA 4.0 voices are accepted by the owner (2026-12-30) on the condition that the licence and its share-alike term are shown: `license_note`, the
// credits, and the notice `lic_sharealike` of `web/licence.js`.
//
// EXPERIMENTAL, all five: none has run in Buriti on its real file and nobody has heard them. A voice stops being experimental only after a person heard
// it and compared it with the maker's sample (project rule).
macro_rules! ovos_url {
    (HA, $f:literal) => {
        concat!("https://huggingface.co/OpenVoiceOS-Model-Exports/vits-ha-openbible-graphemes/resolve/d04183ee7b2389c8bad3add8bf5eea63529ca891/", $f)
    };
    (IG, $f:literal) => {
        concat!("https://huggingface.co/OpenVoiceOS-Model-Exports/vits-ig-openbible-graphemes/resolve/eeb9ba146287c20f46bcd76c31e28c1f534c0ce0/", $f)
    };
    (YO, $f:literal) => {
        concat!("https://huggingface.co/OpenVoiceOS-Model-Exports/vits-yo-openbible-graphemes/resolve/4a9e56ae6d0b2bdd021f27f7d87a549539006a56/", $f)
    };
    (BN, $f:literal) => {
        concat!("https://huggingface.co/OpenVoiceOS-Model-Exports/vits-bn-custom_male-graphemes/resolve/b1ab27e6893a2ebaa05c03c8d549e82af346e35c/", $f)
    };
}

macro_rules! khmer_url {
    ($f:literal) => {
        concat!("https://huggingface.co/sengtha/khmer-tts-female-v2/resolve/c6fde511a839c4f20cdce96e2a35735d493030d2/", $f)
    };
}

const CC_BY_SA_URL: &str = "https://creativecommons.org/licenses/by-sa/4.0/";

/// The plain sentence of the share-alike licence (the same for every CC BY-SA voice).
const CC_BY_SA_NOTE: &str = "Creative Commons Attribution-ShareAlike 4.0: you may use and share this voice, also commercially, if you give credit to its makers (listed under Credits). A changed version of the voice must be shared under this same licence. Whether the licence also reaches the audio the voice makes is not settled: when you publish that audio, give the credit too. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.";

const VITS_CREDIT: &str = "The architecture is VITS (Kim, Kong and Son, 2021), trained with the Coqui TTS toolkit; Buriti runs the exported graph in its own Rust engine.";

/// The part every entry of this file shares.
const VITS_BASE: AudEntry = AudEntry {
    id: "",
    name: "",
    family: "VITS, about 28M",
    files: &[],
    langs: &[],
    planned: &[],
    voices: &[],
    sample_rate: 22_050,
    license: "CC BY-SA 4.0",
    license_url: CC_BY_SA_URL,
    license_note: CC_BY_SA_NOTE,
    credits: &[],
    maker_request: "",
    min_ram_mb: 700,
    speed_note: "not measured: it has not run in Buriti yet and nobody has heard it here. One graph of about 114 MB makes a whole sentence in one pass; numbers are not spelled out (write them as words) and letters the voice was not trained on are left out",
    experimental: true,
    available: true,
    unavailable: "",
    approx_size: 0,
};

pub static VITS_ENTRIES: &[AudEntry] = &[
    AudEntry {
        id: "vits-openbible-ha",
        name: "Hausa (OpenBible VITS)",
        files: &[
            AudFile { name: "model.onnx", url: ovos_url!(HA, "model.onnx"), size: 114_253_237, sha256: "49ee88481fb91d9feb4377474b2ead38a1904d8316b445812a91b7b963bdbf43" },
            AudFile { name: "config.json", url: ovos_url!(HA, "config.json"), size: 1_740, sha256: "7f25e29b67cb4652f30d34a60d76db879b9f9b6910d25e843b208896cdaa868b" },
        ],
        langs: &["ha"],
        voices: &[AudVoice { id: "openbible", label: "OpenBible", gender: "" }],
        credits: &[
            "Hausa voice: the VITS model hau/openbible of the Coqui TTS model list (release v0.6.2), by Coqui, CC BY-SA 4.0, trained on Bible readings (OpenBible).",
            "ONNX export by OpenVoiceOS / TigreGotico for phoonnx, same licence: https://huggingface.co/OpenVoiceOS-Model-Exports/vits-ha-openbible-graphemes",
            "Licence text: Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0/legalcode",
            VITS_CREDIT,
        ],
        ..VITS_BASE
    },
    AudEntry {
        id: "vits-openbible-ig",
        name: "Igbo (OpenBible VITS)",
        files: &[
            AudFile { name: "model.onnx", url: ovos_url!(IG, "model.onnx"), size: 114_250_165, sha256: "b05b68d00c2715710cb3d8f72df76761475fcbf29896380b66226ec6c61a9df3" },
            AudFile { name: "config.json", url: ovos_url!(IG, "config.json"), size: 1_659, sha256: "58acab6568408f4506c0716a24fd7e7941163e2ccb3ec02a321a17b2329dfd1a" },
        ],
        langs: &["ig"],
        voices: &[AudVoice { id: "openbible", label: "OpenBible", gender: "" }],
        credits: &[
            "Igbo voice: VITS-OpenBible-Igbo by multilingual-tts, CC BY-SA 4.0, trained on the Open Bible recordings (dataset davidguzmanr/open-bible-resources): https://huggingface.co/multilingual-tts/VITS-OpenBible-Igbo",
            "ONNX conversion by TigreGotico Lda for phoonnx, same licence, weights unchanged: https://huggingface.co/OpenVoiceOS-Model-Exports/vits-ig-openbible-graphemes",
            "Licence text: Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0/legalcode",
            VITS_CREDIT,
        ],
        ..VITS_BASE
    },
    AudEntry {
        id: "vits-openbible-yo",
        name: "Yoruba (OpenBible VITS)",
        files: &[
            AudFile { name: "model.onnx", url: ovos_url!(YO, "model.onnx"), size: 114_253_237, sha256: "b71a35abc13d346fdae059d43a7df5258045552dd002110a82c3716e7d273c43" },
            AudFile { name: "config.json", url: ovos_url!(YO, "config.json"), size: 1_740, sha256: "57fbfe71bb0033edbe9e8d390e6d4a9e3a90ffa2b427a47b98344fa0d768d4da" },
        ],
        langs: &["yo"],
        voices: &[AudVoice { id: "openbible", label: "OpenBible", gender: "" }],
        credits: &[
            "Yoruba voice: the VITS model yor/openbible of the Coqui TTS model list (release v0.6.2), by Coqui, CC BY-SA 4.0, trained on Bible readings (OpenBible).",
            "ONNX export by OpenVoiceOS / TigreGotico for phoonnx, same licence: https://huggingface.co/OpenVoiceOS-Model-Exports/vits-yo-openbible-graphemes",
            "Licence text: Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0/legalcode",
            VITS_CREDIT,
        ],
        ..VITS_BASE
    },
    AudEntry {
        id: "vits-ddd-km",
        name: "Khmer female (VITS)",
        files: &[
            AudFile { name: "khmer_tts_v3.onnx", url: khmer_url!("khmer_tts_v3.onnx"), size: 114_696_756, sha256: "4a7dbd45b74892c83d95bf742d380725c977db481f0163701b519c568d206a12" },
            AudFile { name: "tts_meta.json", url: khmer_url!("tts_meta.json"), size: 1_922, sha256: "157d8120182f0194804e62e967f6c53270b54f2928d1bfdbb9539220d63db646" },
        ],
        langs: &["km"],
        voices: &[AudVoice { id: "female", label: "Female", gender: "female" }],
        credits: &[
            "Khmer female voice by sengtha (khmer-tts-female-v2), CC BY-SA 4.0: https://huggingface.co/sengtha/khmer-tts-female-v2",
            "Trained on the DDD-Cambodia speech corpus, CC BY-SA 4.0 (the card asks that the corpus is credited and that the voice and anything made from it keep this licence).",
            "Licence text: Creative Commons Attribution-ShareAlike 4.0 International, https://creativecommons.org/licenses/by-sa/4.0/legalcode",
            VITS_CREDIT,
        ],
        speed_note: "not measured: it has not run in Buriti yet and nobody has heard it here. One graph of about 115 MB makes a whole sentence in one pass; its speed is fixed by its maker (the speed control must stay at 1); numbers are not spelled out and letters the voice was not trained on are left out",
        ..VITS_BASE
    },
    AudEntry {
        id: "vits-coqui-bn",
        name: "Bengali male (Coqui VITS)",
        files: &[
            AudFile { name: "model.onnx", url: ovos_url!(BN, "model.onnx"), size: 114_261_685, sha256: "7ad37b8d80a1498b70ee9592129e04c427827d00216bbc64c26d1599e15a4aa2" },
            AudFile { name: "config.json", url: ovos_url!(BN, "config.json"), size: 2_001, sha256: "114084295bbec4c553b68caa27d14e36405fbd56e3b505700b17bea8b997d1a0" },
        ],
        langs: &["bn"],
        voices: &[AudVoice { id: "male", label: "Male", gender: "male" }],
        license: "Apache License 2.0",
        license_url: "https://huggingface.co/OpenVoiceOS-Model-Exports/vits-bn-custom_male-graphemes",
        license_note: "Free to use, including commercially, under the Apache License 2.0, as the Coqui model list says. The card does not say what recordings the voice was trained on. The voice is synthetic: say so when you share what it says, and do not use it to pass as a real person.",
        credits: &[
            "Bengali male voice: the VITS model bn/custom/vits-male of the Coqui TTS model list (release v0.13.3), Apache License 2.0; the card of the export does not name the recordings.",
            "ONNX export by OpenVoiceOS / TigreGotico for phoonnx: https://huggingface.co/OpenVoiceOS-Model-Exports/vits-bn-custom_male-graphemes",
            VITS_CREDIT,
        ],
        ..VITS_BASE
    },
];
