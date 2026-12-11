//! Catálogo básico de modelos. A lista é estática e muda com o tempo.
//! Tamanhos e SHA-256 foram lidos dos cabeçalhos do Hugging Face (X-Linked-Size / X-Linked-ETag)
//! em 21/11/2026; o download confere o SHA-256 antes de aceitar o arquivo.

pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub min_ram_gb: u32,
    /// o motor próprio do Buriti já sabe rodar este modelo (hoje: arquiteturas Qwen2 e Llama 3.x)
    pub native: bool,
    // Metadados neutros de idioma (fonte: model card oficial; conferidos em 22/11/2026).
    /// organização que desenvolveu o modelo
    pub provider: &'static str,
    /// mês de lançamento "AAAA-MM"
    pub released: &'static str,
    /// número de parâmetros, como no model card (ex.: "1.54B")
    pub params: &'static str,
    /// contexto máximo nativo em milhares de tokens
    pub ctx_k: u32,
    pub license: &'static str,
    /// a licença só permite pesquisa/avaliação (uso comercial exige pedir licença ao autor)
    pub non_commercial: bool,
    /// idiomas: "29+", "100+", "8" (oficialmente suportados)
    pub langs: &'static str,
    /// o modelo rende bem melhor em ingles: o chat avisa (independe do idioma da interface)
    pub english_best: bool,
    /// tem modo de raciocínio (<think>)
    pub thinking: bool,
    /// modelo voltado a programação: nunca é o "recomendado para o seu PC" na interface
    pub coding: bool,
    /// modelo de embeddings (`/v1/embeddings`): não é de conversa, fica fora do seletor de modelo e vira o padrão da rota (D87)
    pub embedding: bool,
    /// made for translation (D129): the Translate button of the chat is enabled only with a model that has this flag
    pub translation: bool,
    /// reranker (`/v1/rerank`, D152): always also `embedding: true` so every "not a chat model" rule applies, but it is never an
    /// embedder for the document search
    pub rerank: bool,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "qwen3-embedding-0.6b",
        name: "Qwen 3 Embedding 0.6B (Q8_0)",
        desc: "Turns text into numbers for search and similarity (embeddings). Not for chat.",
        file: "Qwen3-Embedding-0.6B-Q8_0.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf",
        size: 639_150_592,
        sha256: "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
        min_ram_gb: 2,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-06",
        params: "0.6B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: true,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen2.5-0.5b",
        name: "Qwen 2.5 0.5B Instruct (Q4_K_M)",
        desc: "Tiny and fast. Good for tests and very modest PCs.",
        file: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        size: 491_400_032,
        sha256: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        min_ram_gb: 2,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "0.49B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "29+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3-0.6b",
        name: "Qwen 3 0.6B (Q4_K_M)",
        desc: "Tiny, with a \"thinking\" mode: it reasons inside <think> tags before answering.",
        file: "Qwen3-0.6B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        size: 396_705_472,
        sha256: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        min_ram_gb: 2,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-04",
        params: "0.6B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3.5-0.8b",
        name: "Qwen 3.5 0.8B (Q4_K_M)",
        desc: "Alibaba's newest tiny model (Gated DeltaNet hybrid, 262k context). It reasons inside <think> tags before answering. Text only here.",
        file: "Qwen3.5-0.8B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
        size: 532_517_120,
        sha256: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
        min_ram_gb: 2,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2026-03",
        params: "0.8B",
        ctx_k: 256,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "201",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3.5-2b",
        name: "Qwen 3.5 2B (Q4_K_M)",
        desc: "Alibaba's small Qwen 3.5 model (Gated DeltaNet hybrid, 262k context). It reasons inside <think> tags before answering. Text only here.",
        file: "Qwen3.5-2B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
        size: 1_280_835_840,
        sha256: "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        min_ram_gb: 3,
        native: false,
        provider: "Alibaba Cloud (Qwen)",
        released: "2026-03",
        params: "2B",
        ctx_k: 256,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "201",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "gemma3-1b",
        name: "Gemma 3 1B Instruct (Q4_K_M)",
        desc: "Google's small text-only model: summaries, questions and simple reasoning.",
        file: "gemma-3-1b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
        size: 806_058_240,
        sha256: "8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135",
        min_ram_gb: 2,
        native: true,
        provider: "Google DeepMind",
        released: "2025-03",
        params: "1.0B",
        ctx_k: 32,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "llama3.2-1b",
        name: "Llama 3.2 1B Instruct (Q4_K_M)",
        desc: "Small, multilingual, good everyday balance.",
        file: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        size: 807_694_464,
        sha256: "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83",
        min_ram_gb: 3,
        native: true,
        provider: "Meta",
        released: "2024-09",
        params: "1.23B",
        ctx_k: 128,
        license: "Llama 3.2 Community",
        non_commercial: false,
        langs: "8",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3-1.7b",
        name: "Qwen 3 1.7B (Q4_K_M)",
        desc: "A stronger Qwen 3 with the \"thinking\" mode: it reasons inside <think> tags before answering.",
        file: "Qwen3-1.7B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
        size: 1_107_409_472,
        sha256: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        min_ram_gb: 4,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-04",
        params: "2.0B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen2.5-coder-1.5b",
        name: "Qwen2.5-Coder 1.5B Instruct (Q4_K_M)",
        desc: "Small code-focused model for programming help on modest PCs.",
        file: "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        size: 986_048_800,
        sha256: "f530705d447660a4336c329981af164b471b60b974b1d808d57e8ec9fe23b239",
        min_ram_gb: 3,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "1.54B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // Versão BASE (não Instruct) do Coder: a melhor para autocompletar (FIM) no editor. O Qwen não publica GGUF do base;
    // o arquivo é o Q8_0 OFICIAL da organização do llama.cpp (ggml-org), Apache 2.0, sem acesso restrito (tamanho e
    // SHA-256 conferidos pelo dono em X-Linked-Size/X-Linked-ETag e na API de árvore do repositório). Q8_0 é maior que o
    // Q4_K_M (~1,6 GB) e um pouco mais lento no motor próprio (fora do caminho reempacotado), mas quase sem perdas.
    // `native: true` porque o dtype Q8_0 e a arquitetura (a MESMA do Instruct já validado, D41) são suportados.
    // Paridade DESTE arquivo com o llama.cpp (23/11/2026, SHA-256 conferido): ids de token idênticos em 11 de 11 textos,
    // prompts de chat idênticos nas 3 conversas, top-1 igual em 4 de 4 textos e diferença média de logprob 0,05 a 0,12
    // (ruído de ativação int8). NÃO coberto: preenchimento no meio (FIM) de ponta a ponta com um editor real.
    CatalogEntry {
        id: "qwen2.5-coder-1.5b-base",
        name: "Qwen2.5-Coder 1.5B Base (Q8_0)",
        desc: "Base (not chat) code model made for editor autocomplete (fill-in-the-middle). For chat use the Instruct version.",
        file: "qwen2.5-coder-1.5b-q8_0.gguf",
        url: "https://huggingface.co/ggml-org/Qwen2.5-Coder-1.5B-Q8_0-GGUF/resolve/main/qwen2.5-coder-1.5b-q8_0.gguf",
        size: 1_646_573_056,
        sha256: "29871c94d15727a6e243f79a37113d4ae625a6215b5e800bf41a23af2da32832",
        min_ram_gb: 4,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "1.54B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen2.5-1.5b",
        name: "Qwen 2.5 1.5B Instruct (Q4_K_M)",
        desc: "Recommended starting point: good quality for its size.",
        file: "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        size: 1_117_320_736,
        sha256: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        min_ram_gb: 4,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "1.54B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "29+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "starcoder2-3b",
        name: "StarCoder2 3B (Q4_K_M)",
        desc: "Code completion model, not chat-tuned: it continues code, it does not follow instructions.",
        file: "starcoder2-3b-Q4_K_M.gguf",
        url: "https://huggingface.co/second-state/StarCoder2-3B-GGUF/resolve/main/starcoder2-3b-Q4_K_M.gguf",
        size: 1_848_976_448,
        sha256: "d8fb39287a463549b80d97473b0a7595c3a5a6da3ae2604ca33906a1a43f7175",
        min_ram_gb: 4,
        // D51: autoverificações passaram (referência f64, dentes, lote == token a token, arquivo real). Paridade com o
        // llama.cpp (23/11/2026): ids de token idênticos em 11 de 11 textos (com --override-kv tokenizer.ggml.pre=str:starcoder,
        // porque o arquivo não traz esse campo) e top-1 igual em 4 de 4 textos, diferença média de logprob 0,06 a 0,16.
        // PENDENTE: controle F16/Q8_0 do 3B (a prova estrita da arquitetura, princípio 2 do CLAUDE.md).
        native: true,
        provider: "BigCode",
        released: "2024-02",
        params: "3B",
        ctx_k: 0,
        license: "BigCode OpenRAIL-M v1",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "granite-3.1-3b-moe",
        name: "Granite 3.1 3B A800M MoE (Q4_K_M)",
        desc: "Mixture-of-experts: only some of its experts work on each word.",
        file: "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF/resolve/main/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        size: 2_016_888_384,
        sha256: "48e0edcd578fd4462f26127f04c651d0e650741110185297741089aea01a82b3",
        min_ram_gb: 6,
        native: true,
        provider: "IBM",
        released: "2024-12",
        params: "3.3B",
        ctx_k: 128,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "gemma2-2b",
        name: "Gemma 2 2B Instruct (Q4_K_M)",
        desc: "Google's small text-only model: summaries, questions and simple reasoning.",
        file: "gemma-2-2b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf",
        size: 1_708_582_752,
        sha256: "e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787",
        min_ram_gb: 4,
        // D94: arquitetura/tokenizador suportados pelo motor próprio, mas AINDA SEM a comparação com o llama.cpp (ids e
        // logits); `native` só vira `true` depois dela.
        native: true,
        provider: "Google DeepMind",
        released: "2024-07",
        params: "2.6B",
        ctx_k: 8,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "llama3.2-3b",
        name: "Llama 3.2 3B Instruct (Q4_K_M)",
        desc: "Better answers, slower on weak CPUs.",
        file: "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        size: 2_019_377_696,
        sha256: "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
        min_ram_gb: 6,
        native: true,
        provider: "Meta",
        released: "2024-09",
        params: "3.21B",
        ctx_k: 128,
        license: "Llama 3.2 Community",
        non_commercial: false,
        langs: "8",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "phi-3.1-mini",
        name: "Phi-3.1 mini 4k Instruct (Q4_K_M)",
        desc: "Microsoft's compact model, strong at reasoning and math for its size. English-focused.",
        file: "Phi-3.1-mini-4k-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Phi-3.1-mini-4k-instruct-GGUF/resolve/main/Phi-3.1-mini-4k-instruct-Q4_K_M.gguf",
        size: 2_393_232_096,
        sha256: "d6d25bf078321bea4a079c727b273cb0b5a2e0b4cf3add0f7a2c8e43075c414f",
        min_ram_gb: 4,
        native: true,
        provider: "Microsoft",
        released: "2024-06",
        params: "3.8B",
        ctx_k: 4,
        license: "MIT",
        non_commercial: false,
        langs: "EN",
        english_best: true,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "phi-3.5-mini",
        name: "Phi-3.5 mini Instruct (Q4_K_M)",
        desc: "Microsoft's compact model with 128K context and multilingual support.",
        file: "Phi-3.5-mini-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf",
        size: 2_393_232_672,
        sha256: "e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5",
        min_ram_gb: 4,
        native: true,
        provider: "Microsoft",
        released: "2024-08",
        params: "3.8B",
        ctx_k: 128,
        license: "MIT",
        non_commercial: false,
        langs: "23",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "phi-4-mini",
        name: "Phi-4-mini Instruct (Q4_K_M)",
        desc: "Microsoft's newer compact model: reasoning, function calling, 128K context.",
        file: "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        size: 2_491_874_688,
        sha256: "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
        min_ram_gb: 4,
        native: true,
        provider: "Microsoft",
        released: "2025-02",
        params: "3.8B",
        ctx_k: 128,
        license: "MIT",
        non_commercial: false,
        langs: "23",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "gemma3-4b",
        name: "Gemma 3 4B Instruct (Q4_K_M)",
        desc: "Google's mid-size model, text only here.",
        file: "gemma-3-4b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf",
        size: 2_489_894_016,
        sha256: "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19",
        min_ram_gb: 6,
        native: true,
        provider: "Google DeepMind",
        released: "2025-02",
        params: "4.3B",
        ctx_k: 128,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3-4b",
        name: "Qwen 3 4B (Q4_K_M)",
        desc: "A stronger Qwen 3 with the \"thinking\" mode: it reasons inside <think> tags before answering.",
        file: "Qwen3-4B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        size: 2_497_280_256,
        sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        min_ram_gb: 6,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-04",
        params: "4.0B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "olmoe-1b-7b",
        name: "OLMoE 1B-7B Instruct (Q4_K_M)",
        desc: "Mixture-of-experts: only some of its experts work on each word.",
        file: "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
        size: 4_213_512_192,
        sha256: "4ddc0e53159ed512b8dd67914a66e27bc618f694672ba43a9a0454eabd9c684f",
        min_ram_gb: 8,
        native: true,
        provider: "Ai2",
        released: "2025-01",
        params: "6.9B",
        ctx_k: 4,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "mistral-7b-v0.3",
        name: "Mistral 7B Instruct v0.3 (Q4_K_M)",
        desc: "A large 7B model: the best answers in this list, but heavy for most CPUs.",
        file: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/resolve/main/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        size: 4_372_812_000,
        sha256: "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
        min_ram_gb: 8,
        native: true,
        provider: "Mistral AI",
        released: "2024-05",
        params: "7.25B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "starcoder2-7b",
        name: "StarCoder2 7B (Q4_K_M)",
        desc: "Code completion model, not chat-tuned: it continues code, it does not follow instructions.",
        file: "starcoder2-7b-Q4_K_M.gguf",
        url: "https://huggingface.co/second-state/StarCoder2-7B-GGUF/resolve/main/starcoder2-7b-Q4_K_M.gguf",
        size: 4_402_887_488,
        sha256: "d6d6e50fa0c240bb5ea13bae6c06e7d3dbb689b0edc55b3610c867c44d9baa7b",
        min_ram_gb: 8,
        // D94: arquitetura/tokenizador suportados pelo motor próprio, mas AINDA SEM a comparação com o llama.cpp (ids e
        // logits); `native` só vira `true` depois dela.
        native: true,
        provider: "BigCode",
        released: "2024-02",
        params: "7B",
        ctx_k: 0,
        license: "BigCode OpenRAIL-M v1",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen2.5-7b",
        name: "Qwen 2.5 7B Instruct (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        size: 4_683_074_240,
        sha256: "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
        min_ram_gb: 8,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "7.6B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "29+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "llama3.1-8b",
        name: "Llama 3.1 8B Instruct (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        size: 4_920_739_232,
        sha256: "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
        min_ram_gb: 10,
        native: true,
        provider: "Meta",
        released: "2024-07",
        params: "8.03B",
        ctx_k: 128,
        license: "Llama 3.1 Community",
        non_commercial: false,
        langs: "8",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3-8b",
        name: "Qwen 3 8B (Q4_K_M)",
        desc: "A stronger Qwen 3 with the \"thinking\" mode: it reasons inside <think> tags before answering.",
        file: "Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        size: 5_027_783_488,
        sha256: "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
        min_ram_gb: 10,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-04",
        params: "8.2B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "gemma2-9b",
        name: "Gemma 2 9B Instruct (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "gemma-2-9b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/gemma-2-9b-it-GGUF/resolve/main/gemma-2-9b-it-Q4_K_M.gguf",
        size: 5_761_057_728,
        sha256: "13b2a7b4115bbd0900162edcebe476da1ba1fc24e718e8b40d32f6e300f56dfe",
        min_ram_gb: 10,
        // D94: arquitetura/tokenizador suportados pelo motor próprio, mas AINDA SEM a comparação com o llama.cpp (ids e
        // logits); `native` só vira `true` depois dela.
        native: true,
        provider: "Google DeepMind",
        released: "2024-06",
        params: "9.2B",
        ctx_k: 8,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen2.5-coder-7b",
        name: "Qwen2.5-Coder 7B Instruct (Q4_K_M)",
        desc: "Large code-focused model: strong coding help, but heavy for most CPUs.",
        file: "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        size: 4_683_074_336,
        sha256: "1664fccab734674a50763490a8c6931b70e3f2f8ec10031b54806d30e5f956b6",
        min_ram_gb: 8,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2024-09",
        params: "7.61B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "mistral-nemo-12b",
        name: "Mistral Nemo 12B Instruct (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/main/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        size: 7_477_208_192,
        sha256: "7c1a10d202d8788dbe5628dc962254d10654c853cae6aaeca0618f05490d4a46",
        min_ram_gb: 12,
        // D94: arquitetura/tokenizador suportados pelo motor próprio, mas AINDA SEM a comparação com o llama.cpp (ids e
        // logits); `native` só vira `true` depois dela.
        native: true,
        provider: "Mistral AI",
        released: "2024-07",
        params: "12.2B",
        ctx_k: 128,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "starcoder2-15b-instruct",
        name: "StarCoder2 15B Instruct v0.1 (Q4_K_M)",
        desc: "Very large code model that follows single-turn coding instructions. Needs a lot of RAM.",
        file: "starcoder2-15b-instruct-v0.1-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/starcoder2-15b-instruct-v0.1-GGUF/resolve/main/starcoder2-15b-instruct-v0.1-Q4_K_M.gguf",
        size: 9_860_188_864,
        sha256: "4b8601ea66f93794d70ae54329508d4a7dc6ea83165ca54f99a159fb7a755d0b",
        min_ram_gb: 16,
        // D56: paridade com o llama.cpp (23/11/2026): ids de token idênticos em 11 de 11 textos e nos prompts de chat sem sistema
        // (com --override-kv tokenizer.ggml.pre=str:starcoder), top-1 igual em 5 de 5 textos, diferença média de logprob 0,044 a 0,059.
        // Sem controle Q8_0/F16 (não cabe na RAM de 16 GB). Lento: ~1,4 tok/s de geração no i7-7500U; carga a frio ~12 min.
        native: true,
        provider: "BigCode",
        released: "2024-04",
        params: "15B",
        ctx_k: 0,
        license: "BigCode OpenRAIL-M v1",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: true,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "phi-4",
        name: "Phi-4 14B (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "phi-4-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/phi-4-GGUF/resolve/main/phi-4-Q4_K_M.gguf",
        size: 9_053_114_816,
        sha256: "009aba717c09d4a35890c7d35eb59d54e1dba884c7c526e7197d9c13ab5911d9",
        min_ram_gb: 16,
        native: true,
        provider: "Microsoft",
        released: "2024-12",
        params: "14.7B",
        ctx_k: 16,
        license: "MIT",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "mistral-small-24b",
        name: "Mistral Small 24B Instruct 2501 (Q4_K_M)",
        desc: "A large model: better answers, but heavy for most CPUs.",
        file: "Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Mistral-Small-24B-Instruct-2501-GGUF/resolve/main/Mistral-Small-24B-Instruct-2501-Q4_K_M.gguf",
        size: 14_333_908_672,
        sha256: "d1a6d049f09730c3f8ba26cf6b0b60c89790b5fdafa9a59c819acdfe93fffd1b",
        min_ram_gb: 24,
        // D94: arquitetura/tokenizador suportados pelo motor próprio, mas AINDA SEM a comparação com o llama.cpp (ids e
        // logits); `native` só vira `true` depois dela.
        native: true,
        provider: "Mistral AI",
        released: "2025-01",
        params: "23.6B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "qwen3-30b-moe",
        name: "Qwen 3 30B A3B MoE (Q4_K_M)",
        desc: "Mixture-of-experts: only some of its experts work on each word.",
        file: "Qwen3-30B-A3B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/Qwen3-30B-A3B-Q4_K_M.gguf",
        size: 18_556_685_824,
        sha256: "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5",
        min_ram_gb: 24,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-04",
        params: "30.5B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // D99: audio model (llama.cpp only for now). Size and SHA-256 from the Hugging Face tree API (2026-11-30). `min_ram_gb`
    // is an ESTIMATE (2.5 GB model + 0.7 GB audio encoder + context), not measured.
    CatalogEntry {
        id: "voxtral-mini-3b",
        name: "Voxtral Mini 3B 2507 (Q4_K_M, hears audio)",
        desc: "Mistral's speech model: transcribes, translates and answers questions about audio. Downloads the audio encoder (mmproj) too.",
        file: "Voxtral-Mini-3B-2507-Q4_K_M.gguf",
        url: "https://huggingface.co/ggml-org/Voxtral-Mini-3B-2507-GGUF/resolve/main/Voxtral-Mini-3B-2507-Q4_K_M.gguf",
        size: 2_473_001_920,
        sha256: "4705be8ec22ca23d12632f4b4a3691faa95917d90a06d3cf3c3ec0e91958f1a8",
        min_ram_gb: 6,
        native: true,
        provider: "Mistral AI",
        released: "2025-07",
        params: "4.0B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "8",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "smolvlm-500m",
        name: "SmolVLM 500M Instruct (Q8_0, sees images)",
        desc: "Tiny vision-language model: ask questions about a photo. Own engine only; downloads the image encoder (mmproj) too.",
        file: "smolvlm-500m-instruct-q8_0.gguf",
        url: "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        size: 436_806_912,
        sha256: "9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4",
        min_ram_gb: 2,
        native: true,
        provider: "Hugging Face (HuggingFaceTB)",
        released: "2025-01",
        params: "0.5B",
        ctx_k: 8,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "1",
        english_best: true,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // D105: Qwen3-VL on the own engine, not yet compared with llama.cpp (hence `native: false`). Sizes and SHA-256 of the
    // official Qwen/Qwen3-VL-2B-Instruct-GGUF files (Hugging Face tree API, checked against the downloaded files, 2026-11-30).
    // `min_ram_gb` is an estimate.
    CatalogEntry {
        id: "qwen3vl-2b",
        name: "Qwen3-VL 2B Instruct (Q4_K_M, sees images)",
        desc: "Ask about photos of documents, receipts and screens. Images are read only by Buriti's own engine (experimental); with llama.cpp it chats with text only. Downloads the image encoder (mmproj) too.",
        file: "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        size: 1_107_409_952,
        sha256: "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
        min_ram_gb: 4,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-10",
        params: "2.1B",
        ctx_k: 256,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "30+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // D125 (2026-12-01): six entries added from files downloaded and SHA-256 checked after download.
    // Sizes and SHA-256 come from the Hugging Face API (`?blobs=true`, LFS hash) and match the downloaded files.
    // ALL of them are `native: false`: the own engine does not support glm4, gemma-embedding or bert, and for gemma3
    // (TranslateGemma), llama (Granite Docling) and the gpt-oss architecture the token ids and logits were NOT compared
    // with llama.cpp (CLAUDE.md principle 5). `min_ram_gb` values are estimates, not measured. None was loaded in
    // llama.cpp by the agent (third-party binary): see tools/ or the load-check script of the main session.
    //
    // GLM-OCR (Z.ai / Zhipu, MIT): document OCR. Vision comes from the `mmproj` companion (projector `glm4v`); the own
    // engine reads neither the architecture nor this projector, so images work only with llama.cpp.
    CatalogEntry {
        id: "glm-ocr",
        name: "GLM-OCR (Q8_0, reads documents)",
        desc: "Small OCR model: turns scans and photos of documents, tables and formulas into text. Runs through llama.cpp and also runs experimentally in Buriti's own engine (not validated enough to be the default); downloads the image encoder (mmproj) too.",
        file: "GLM-OCR-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/GLM-OCR-Q8_0.gguf",
        size: 950_433_408,
        sha256: "45bc244a6446aff850521dc41f18bc8d7105ad5f0c2c8c28af04e7cc4f4d50b1",
        min_ram_gb: 4,
        native: false,
        provider: "Z.ai (Zhipu AI)",
        released: "2026-02",
        params: "0.9B",
        ctx_k: 128,
        license: "MIT",
        non_commercial: false,
        langs: "",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // Granite Docling 258M (IBM, Apache 2.0): converts a page image into structured "DocTags". The text part is the
    // `llama` architecture and the encoder is `idefics3` (the same family as SmolVLM, which the own engine reads), but the
    // tokenizer is `granite-docling` and nothing was compared with llama.cpp, so `native: false`.
    CatalogEntry {
        id: "granite-docling-258m",
        name: "Granite Docling 258M (Q8_0, reads documents)",
        desc: "Tiny document model (0.26B): reads the text of a page image and writes it with position tags (<loc_..>), meant to produce structured DocTags. Only tried on one synthetic page, where it missed the title and flattened a table: do not count on headings, table structure or on every line of a page being read. Downloads the image encoder (mmproj) too.",
        file: "granite-docling-258M-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/granite-docling-258M-GGUF/resolve/main/granite-docling-258M-Q8_0.gguf",
        size: 177_918_144,
        sha256: "b687245c212b59da938e411e2d4485596cbaeed1ae52706582ac38ed6a970f76",
        min_ram_gb: 2,
        native: false,
        provider: "IBM",
        released: "2025-09",
        params: "0.26B",
        ctx_k: 8,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: false,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // TranslateGemma 4B (Google, Gemma Terms of Use). The official `google/translategemma-4b-it` repository is gated
    // (manual approval); this is an UNOFFICIAL community conversion (bullerwins) that is not gated. Architecture `gemma3`
    // (the own engine supports it). `native: true` since 2026-12-02 (D129): token ids identical on 11 of 11 texts, the
    // error against the float reference is 0.155 (ours) / 0.133 (llama.cpp), the typed en-GB to en-GB prompt gives the
    // same ids as llama.cpp's plain-message render. The model's own template wraps EVERY plain message in a translation
    // request, so the usual "chat prompt identical" check does not apply to it.
    CatalogEntry {
        id: "translategemma-4b",
        name: "TranslateGemma 4B (Q4_K_M)",
        desc: "Google's translation model for 55 languages. Unofficial community conversion of the gated original. Use it from the Translate button (its own window, recommended): the window writes the model's long official instruction for you. A plain chat message is not translated unless it carries that instruction.",
        file: "translategemma-4b-it-Q4_K_M.gguf",
        url: "https://huggingface.co/bullerwins/translategemma-4b-it-GGUF/resolve/main/translategemma-4b-it-Q4_K_M.gguf",
        size: 2_489_909_312,
        sha256: "7f7357c14abd9da4eb200b38b05da502cd6e10d7e1d403fbc9f78c19f3209b72",
        min_ram_gb: 6,
        native: true,
        provider: "Google DeepMind",
        released: "2026-01",
        params: "4.3B",
        ctx_k: 128,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "55",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: false,
        translation: true,
        rerank: false,
    },
    // EmbeddingGemma 300M (Google, Gemma Terms of Use): embeddings, architecture `gemma-embedding` (not in the own
    // engine). Official ggml-org conversion, not gated. Context 2048 tokens; mean pooling.
    CatalogEntry {
        id: "embeddinggemma-300m",
        name: "EmbeddingGemma 300M (Q8_0)",
        desc: "Turns text into numbers for search and similarity (embeddings), in over 100 languages. Not for chat. Runs through llama.cpp and also runs experimentally in Buriti's own engine (not validated enough to be the default).",
        file: "embeddinggemma-300M-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/main/embeddinggemma-300M-Q8_0.gguf",
        size: 333_590_944,
        sha256: "b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63",
        min_ram_gb: 2,
        native: false,
        provider: "Google DeepMind",
        released: "2025-09",
        params: "0.3B",
        ctx_k: 2,
        license: "Gemma Terms of Use",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: true,
        translation: false,
        rerank: false,
    },
    // BGE-M3 (BAAI, MIT): multilingual embeddings, architecture `bert` (XLM-RoBERTa; not in the own engine). Official
    // ggml-org conversion of the dense vectors only (no sparse or multi-vector output). Context 8192 tokens.
    CatalogEntry {
        id: "bge-m3",
        name: "BGE-M3 (Q8_0)",
        desc: "Multilingual embeddings for search and similarity, with long inputs (8K tokens). Not for chat. Runs through llama.cpp and also runs experimentally in Buriti's own engine (not validated enough to be the default).",
        file: "bge-m3-q8_0.gguf",
        url: "https://huggingface.co/ggml-org/bge-m3-Q8_0-GGUF/resolve/main/bge-m3-q8_0.gguf",
        size: 634_553_760,
        sha256: "aa473d51f451a22f0fcf39ba3330c14bed38a385712b1113440f69df4047a173",
        min_ram_gb: 2,
        native: false,
        provider: "BAAI",
        released: "2024-01",
        params: "0.57B",
        ctx_k: 8,
        license: "MIT",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: true,
        translation: false,
        rerank: false,
    },
    // Rerankers (D152): given a question and passages, they score each pair. Both Apache 2.0 (read from the model cards).
    // Qwen3-Reranker runs in the own engine (yes/no logits of a decoder); bge-reranker-v2-m3 is a cross-encoder (`bert`, only llama.cpp).
    CatalogEntry {
        id: "qwen3-reranker-0.6b",
        name: "Qwen 3 Reranker 0.6B (Q8_0)",
        desc: "Sorts passages by how well they answer a question (/v1/rerank and the document search). Not for chat.",
        file: "qwen3-reranker-0.6b-q8_0.gguf",
        url: "https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf",
        size: 639_153_184,
        sha256: "22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48",
        min_ram_gb: 2,
        native: true,
        provider: "Alibaba Cloud (Qwen)",
        released: "2025-05",
        params: "0.6B",
        ctx_k: 32,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: true,
        translation: false,
        rerank: true,
    },
    CatalogEntry {
        id: "bge-reranker-v2-m3",
        name: "BGE Reranker v2 M3 (Q8_0)",
        desc: "Multilingual reranker: sorts passages by how well they answer a question (/v1/rerank). Not for chat. Runs through llama.cpp and also runs experimentally in Buriti's own engine (not validated enough to be the default).",
        file: "bge-reranker-v2-m3-Q8_0.gguf",
        url: "https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-Q8_0.gguf",
        size: 635_676_416,
        sha256: "a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3",
        min_ram_gb: 2,
        native: false,
        provider: "BAAI",
        released: "2024-03",
        params: "0.57B",
        ctx_k: 8,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: false,
        coding: false,
        embedding: true,
        translation: false,
        rerank: true,
    },
    // gpt-oss 20B (OpenAI, Apache 2.0 + usage policy; not gated). Official ggml-org conversion, MXFP4 (the model's own
    // 4-bit format; there is no smaller file). 20.9B parameters, mixture of experts (3.6B active). The file is 12.1 GB,
    // so `min_ram_gb` is 16 (estimate, not measured): the "recommended for your PC" logic (min_ram_gb <= RAM / 2) only
    // picks it on machines with 32 GB or more, and it never picks a `thinking` model as the starting point on small PCs.
    // D171: the own engine runs it (architecture `gpt-oss`, MXFP4 experts, Harmony format with the reasoning split into
    // `reasoning_content`). It is in `NATIVE_EXPERIMENTAL`, not `native: true`: top-1 and the greedy tokens equal llama.cpp,
    // but there is no F16 file to prove the 0.003 bar and one of five texts differs by 0.31 in mean logprob (D171).
    CatalogEntry {
        id: "gpt-oss-20b",
        name: "gpt-oss 20B (MXFP4)",
        desc: "OpenAI's open-weight reasoning model (mixture of experts, 3.6B active). Heavy: a 12 GB file. It reasons before answering (the reasoning is shown apart from the answer). Runs through llama.cpp and, as experimental, in Buriti's own engine: a heavy test on a 16 GB computer gave under 0.05 tokens/s generating cold and 1.8 tokens/s reading a long prompt once the file was in memory.",
        file: "gpt-oss-20b-MXFP4.gguf",
        url: "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf",
        size: 12_109_566_624,
        sha256: "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
        min_ram_gb: 16,
        native: false,
        provider: "OpenAI",
        released: "2025-08",
        params: "20.9B",
        ctx_k: 128,
        license: "Apache 2.0",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // D141: DeepSeek-R1 distills (Qwen 2.5 and Llama 3.1 bases). The own engine writes their chat template since D155. The Qwen 1.5B is native (D155: F16 logits within 0.0011 of llama.cpp, top-10 identical, 2026-12-04) and so is the Llama 8B (D170: token ids, chat ids and Q8_0 and Q4_K_M logits compared with llama.cpp); the Qwen 14B was not compared, so it stays false.
    CatalogEntry {
        id: "deepseek-r1-distill-qwen-1.5b",
        name: "DeepSeek-R1 Distill Qwen 1.5B (Q4_K_M)",
        desc: "DeepSeek-R1 reasoning distilled into a tiny Qwen 2.5 base: it thinks step by step inside <think> tags before answering. Best in English and Chinese; weak at facts, good for small maths and logic problems. Runs through llama.cpp (the own engine knows its chat template since D155, but the model is not yet validated there).",
        file: "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        size: 1_117_321_312,
        sha256: "f3bdf9cf31dee4b57ae4e455a1cb0d01b5c2c1b50d72d3112141c195506c2840",
        min_ram_gb: 4,
        native: true,
        provider: "DeepSeek",
        released: "2025-01",
        params: "1.78B",
        ctx_k: 128,
        license: "MIT (built on Qwen 2.5, Apache 2.0)",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "deepseek-r1-distill-llama-8b",
        name: "DeepSeek-R1 Distill Llama 8B (Q4_K_M)",
        desc: "DeepSeek-R1 reasoning distilled into Llama 3.1 8B: it thinks step by step inside <think> tags before answering. A 4.9 GB file; slow on most CPUs because it writes a long reasoning first. Because it is built on Llama 3.1 the Llama 3.1 Community License also applies. Runs through llama.cpp.",
        file: "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF/resolve/main/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        size: 4_920_737_216,
        sha256: "0addb1339a82385bcd973186cd80d18dcc71885d45eabd899781a118d03827d9",
        min_ram_gb: 10,
        native: true,
        provider: "DeepSeek",
        released: "2025-01",
        params: "8.03B",
        ctx_k: 128,
        license: "MIT + Llama 3.1 Community",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "deepseek-r1-distill-qwen-14b",
        name: "DeepSeek-R1 Distill Qwen 14B (Q4_K_M)",
        desc: "DeepSeek-R1 reasoning distilled into Qwen 2.5 14B: the strongest of the three distills here for maths, logic and code, but a 9 GB file that needs a 16 GB machine and is slow on a CPU because it writes a long reasoning first. Runs through llama.cpp.",
        file: "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        size: 8_988_109_984,
        sha256: "67a7933cf2ad596a393c8e13b30bc4da2d50b283e250b78554aed18817eca31c",
        min_ram_gb: 16,
        native: false,
        provider: "DeepSeek",
        released: "2025-01",
        params: "14.8B",
        ctx_k: 128,
        license: "MIT (built on Qwen 2.5, Apache 2.0)",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // v1 (D223 draft): two more DeepSeek-R1 distills. native false until the owner authorizes the llama.cpp comparison (tools/compare-deepseek-r1-new.ps1); then flip native to true and fix the sentence "Runs through llama.cpp" of the description (and the m_* keys).
    CatalogEntry {
        id: "deepseek-r1-0528-qwen3-8b",
        name: "DeepSeek-R1-0528 Qwen3 8B (Q4_K_M)",
        desc: "The May 2025 update of DeepSeek-R1 distilled into Qwen3 8B: it thinks step by step inside <think> tags (it opens the tag itself) before answering, and is much stronger at maths, logic and code than the January distills of the same size. A 5 GB file; slow on most CPUs because it writes a long reasoning first. Best in English and Chinese. Runs through llama.cpp.",
        file: "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/resolve/main/DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf",
        size: 5_027_785_216,
        sha256: "a86349a4180c4e6bb43f874c29c404fa2be3f90b15509bd6d86f697dba724ec1",
        min_ram_gb: 10,
        native: false,
        provider: "DeepSeek",
        released: "2025-05",
        params: "8.19B",
        ctx_k: 128,
        license: "MIT (built on Qwen3, Apache 2.0)",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "deepseek-r1-distill-qwen-7b",
        name: "DeepSeek-R1 Distill Qwen 7B (Q4_K_M)",
        desc: "DeepSeek-R1 reasoning distilled into Qwen 2.5 Math 7B: it thinks step by step inside <think> tags before answering. Strong at maths and logic for its size, weaker as a general assistant. A 4.7 GB file; slow on most CPUs because it writes a long reasoning first. Best in English and Chinese. Runs through llama.cpp.",
        file: "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        size: 4_683_073_248,
        sha256: "78272d8d32084548bd450394a560eb2d70de8232ab96a725769b1f9171235c1c",
        min_ram_gb: 10,
        native: false,
        provider: "DeepSeek",
        released: "2025-01",
        params: "7.62B",
        ctx_k: 128,
        license: "MIT (built on Qwen 2.5 Math, Apache 2.0)",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    // D141: very large models, data only (native false, nothing tested at this size). Split files: see SPLITS.
    CatalogEntry {
        id: "qwen3.8-flash-next",
        name: "Qwen 3.8 Flash Next (UD-Q4_K_XL, huge)",
        desc: "HUGE: 111.3 GB in 4 files; it needs about 121 GB of RAM (the whole file for the first run) plus the disk space. Nothing was tested at this size by the Buriti developers; it runs only through llama.cpp and may need a newer llama.cpp than the one installed. Qwen's open mixture-of-experts model (about 177B parameters, 6B active, vision-capable family). Text only here (the image encoder is not downloaded). The Qwen Community License needs a separate licence from Qwen for a Model-as-a-Service or AI work assistant (coding or office productivity) business, and asks to show the model name in products above 100 million monthly users or US$ 20 million monthly revenue.",
        file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        url: "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        size: 111_334_654_778,
        sha256: "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858",
        min_ram_gb: 121,
        native: false,
        provider: "Alibaba Cloud (Qwen)",
        released: "2026-08",
        params: "177B (6B active)",
        ctx_k: 256,
        license: "Qwen Community 1.0",
        non_commercial: false,
        langs: "100+",
        english_best: false,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "glm-5.3-flash-iq1s",
        name: "GLM 5.3 Flash (UD-IQ1_S, huge)",
        desc: "HUGE: 93.1 GB in 3 files; it needs about 102 GB of RAM (the whole file for the first run) plus the disk space. Nothing was tested at this size by the Buriti developers; it runs only through llama.cpp and may need a newer llama.cpp than the one installed. Z.ai's mixture-of-experts model (about 321B parameters, 18B active) in the smallest quantization, about 1 bit per weight: expect a large quality loss. MIT licence.",
        file: "GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf",
        size: 93_087_245_088,
        sha256: "909a8a2dedb493c5a694facfd1e0e9a3309ac66fbb9d270c024ff5d12e0d565f",
        min_ram_gb: 102,
        native: false,
        provider: "Z.ai",
        released: "2026-08",
        params: "321B (18B active)",
        ctx_k: 1024,
        license: "MIT",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "glm-5.3-flash",
        name: "GLM 5.3 Flash (UD-Q4_K_XL, huge)",
        desc: "HUGE: 199.7 GB in 6 files; it needs about 216 GB of RAM (the whole file for the first run) plus the disk space. Nothing was tested at this size by the Buriti developers; it runs only through llama.cpp and may need a newer llama.cpp than the one installed. Z.ai's mixture-of-experts model (about 321B parameters, 18B active) in a 4-bit class quantization. MIT licence.",
        file: "GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf",
        url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf",
        size: 199_707_321_472,
        sha256: "b59c030090f012b38213bc8c4f78ce10767f2693d730d0dbcd3dc16a5f69e2bc",
        min_ram_gb: 216,
        native: false,
        provider: "Z.ai",
        released: "2026-08",
        params: "321B (18B active)",
        ctx_k: 1024,
        license: "MIT",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
    CatalogEntry {
        id: "glm-5.3-iq1s",
        name: "GLM 5.3 (UD-IQ1_S, giant)",
        desc: "HUGE: 216.7 GB in 6 files; it needs about 234 GB of RAM (the whole file for the first run) plus the disk space. Nothing was tested at this size by the Buriti developers; it runs only through llama.cpp and may need a newer llama.cpp than the one installed. Z.ai's flagship mixture-of-experts model (about 754B parameters) in the smallest quantization, about 1 bit per weight: expect a large quality loss. The GLM-5.3 licence is MIT-style; a Model-as-a-Service business with more than US$ 10 billion revenue in 12 months must pass a Z.ai security review.",
        file: "GLM-5.3-UD-IQ1_S-00001-of-00006.gguf",
        url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00001-of-00006.gguf",
        size: 216_715_365_893,
        sha256: "ff3adab0853dfb00bdf3889ec3f5556196f56b65783115720d57767bbd760dd9",
        min_ram_gb: 234,
        native: false,
        provider: "Z.ai",
        released: "2026-08",
        params: "754B",
        ctx_k: 1024,
        license: "GLM-5.3 (MIT-style)",
        non_commercial: false,
        langs: "",
        english_best: true,
        thinking: true,
        coding: false,
        embedding: false,
        translation: false,
        rerank: false,
    },
];

/// Arquivo extra de um modelo com visão ou áudio: o `mmproj` (codificador de imagem ou de áudio + conector), baixado junto
/// e conferido por SHA-256.
/// Fica ao lado do modelo como `<nome do modelo sem .gguf>.mmproj.gguf` (é onde o motor próprio o procura).
pub struct MmprojFile {
    /// `id` da entrada do catálogo a que pertence
    pub model_id: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    /// empty = image encoder (vision); otherwise audio encoder, and these are the languages (ISO 639-1) the model's card
    /// lists as covered
    pub audio_languages: &'static [&'static str],
}

/// Tamanhos e SHA-256 lidos dos cabeçalhos do Hugging Face (X-Linked-Size / X-Linked-ETag) em 23/11/2026.
/// Voxtral: size and SHA-256 from the Hugging Face tree API on 2026-11-30; languages from the model card.
pub const MMPROJ: &[MmprojFile] = &[
    // Qwen3-VL: the Q8_0 encoder (445 MB) rather than the F16 one (819 MB), for small machines (D105)
    MmprojFile {
        model_id: "qwen3vl-2b",
        url: "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
        size: 445_053_216,
        sha256: "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
        audio_languages: &[],
    },
    MmprojFile {
        model_id: "smolvlm-500m",
        url: "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-f16.gguf",
        size: 199_468_800,
        sha256: "4b2fca922e549e9b9608f4ba56f93565dd5220e935ba5570a2a864a0fcc988a6",
        audio_languages: &[],
    },
    // D125: GLM-OCR and Granite Docling (Q8_0 encoders, from the same ggml-org repositories as the models)
    MmprojFile {
        model_id: "glm-ocr",
        url: "https://huggingface.co/ggml-org/GLM-OCR-GGUF/resolve/main/mmproj-GLM-OCR-Q8_0.gguf",
        size: 484_403_648,
        sha256: "9c4b58e33e316ed142eb5dcb41abec3844d3e6e5dc361ffb782c3fa9d175141f",
        audio_languages: &[],
    },
    MmprojFile {
        model_id: "granite-docling-258m",
        url: "https://huggingface.co/ggml-org/granite-docling-258M-GGUF/resolve/main/mmproj-granite-docling-258M-Q8_0.gguf",
        size: 103_769_792,
        sha256: "3d440e65a91e640dc0a53897ad7897700c39324802aaff2072232b6f21d0cadb",
        audio_languages: &[],
    },
    MmprojFile {
        model_id: "voxtral-mini-3b",
        url: "https://huggingface.co/ggml-org/Voxtral-Mini-3B-2507-GGUF/resolve/main/mmproj-Voxtral-Mini-3B-2507-Q8_0.gguf",
        size: 715_714_080,
        sha256: "4f24c4ef3ce929d02ed9d1cfb050ae9a7365f057c0ddec0d489580982ebe0d02",
        audio_languages: &["en", "fr", "de", "es", "it", "pt", "nl", "hi"],
    },
];

pub fn mmproj_for(model_id: &str) -> Option<&'static MmprojFile> {
    MMPROJ.iter().find(|m| m.model_id == model_id)
}

/// Nome local do mmproj de uma entrada: `<arquivo do modelo sem .gguf>.mmproj.gguf`.
pub fn mmproj_file(e: &CatalogEntry) -> String {
    format!("{}.mmproj.gguf", e.file.strip_suffix(".gguf").unwrap_or(e.file))
}

/// Models whose architecture was checked on a synthetic or layer-sliced file against llama.cpp, but whose FULL model was not run end to end
/// (docs/ROADMAP.md, "Very large models: how to test the own engine without the whole file"). Shown as "experimental" next to the verified
/// own-engine chip; `native: true` stays reserved for a validation of the real model. Entries: Qwen3.5 2B (D172: tokens equal llama.cpp, quantized error ratio 0.87, the 4-layer F32 copy exact; the full 2B was not compared in F32) and gpt-oss 20B (D171). Qwen3.5 0.8B was the first and moved to native: true in D172 (the BF16 gap is llama.cpp's own BF16 path: on the F32-widened weights the logits agree to 0.0006).
pub const NATIVE_EXPERIMENTAL: &[&str] = &["qwen3.5-2b", "gpt-oss-20b"];

/// "verified" (`native: true`), "experimental" (listed in `NATIVE_EXPERIMENTAL`) or "no" (llama.cpp only).
pub fn native_state(e: &CatalogEntry) -> &'static str {
    if e.native {
        "verified"
    } else if NATIVE_EXPERIMENTAL.contains(&e.id) {
        "experimental"
    } else {
        "no"
    }
}

pub fn find(id: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|e| e.id == id)
}

/// One file of a split model (D131: llama.cpp `gguf-split`, `name-00001-of-0000N.gguf`).
pub struct SplitPart {
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// The files of a catalog model that is split. A single-file entry has no row here and works exactly as before. For a row:
/// `parts` lists EVERY shard in order, the entry's `file`, `url` and `sha256` are those of the first shard (the file the
/// engine is opened by) and the entry's `size` is the TOTAL of all the shards (what the card and the disk check show).
/// Every size and hash must be re-read from the Hugging Face API (`?blobs=true`, `lfs.sha256`) before a row is added.
pub struct SplitModel {
    pub model_id: &'static str,
    pub parts: &'static [SplitPart],
}

pub const SPLITS: &[SplitModel] = &[
    SplitModel {
        model_id: "qwen3.8-flash-next",
        parts: &[
            SplitPart { file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", url: "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", size: 10_946_618, sha256: "acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858" },
            SplitPart { file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", url: "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", size: 49_720_539_552, sha256: "45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4" },
            SplitPart { file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", url: "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", size: 32_803_030_176, sha256: "8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82" },
            SplitPart { file: "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", url: "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", size: 28_800_138_432, sha256: "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36" },
        ],
    },
    SplitModel {
        model_id: "glm-5.3-flash-iq1s",
        parts: &[
            SplitPart { file: "GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf", size: 9_429_984, sha256: "909a8a2dedb493c5a694facfd1e0e9a3309ac66fbb9d270c024ff5d12e0d565f" },
            SplitPart { file: "GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00002-of-00003.gguf", size: 49_621_122_496, sha256: "b99c4dd929601884ff95d9ddeb581a5ef93fd281c37c162e48b2981bf23c0830" },
            SplitPart { file: "GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-Flash-UD-IQ1_S-00003-of-00003.gguf", size: 43_456_692_608, sha256: "9bb0ff754968d588793d795c715cc2a7d5292280ff9d0df46b7e1edd57da34a1" },
        ],
    },
    SplitModel {
        model_id: "glm-5.3-flash",
        parts: &[
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf", size: 9_429_984, sha256: "b59c030090f012b38213bc8c4f78ce10767f2693d730d0dbcd3dc16a5f69e2bc" },
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00002-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00002-of-00006.gguf", size: 49_198_039_200, sha256: "d3ecb6ff3957a99878f9a0352676a0913748a431a9a4a1b1ffa5ade9b8947a74" },
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00003-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00003-of-00006.gguf", size: 49_988_626_304, sha256: "328073c004e7c5395b208247feed26089db247b94dd8fa4ab0f2569d86c1d770" },
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00004-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00004-of-00006.gguf", size: 48_700_701_344, sha256: "6803ab7effa6da4a0b02c9c7865952fdd6c5b2e10e53903348da369e90bd13f9" },
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00005-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00005-of-00006.gguf", size: 49_026_026_752, sha256: "852f3df9dacde3d196796f9fe738468e80c8701555ff0a8c30bc010fb8974dd8" },
            SplitPart { file: "GLM-5.3-Flash-UD-Q4_K_XL-00006-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/resolve/main/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00006-of-00006.gguf", size: 2_784_497_888, sha256: "c6ba510fafc1e12cc0addbc361a329c0c592ab96980098e7e25e107d8faa983e" },
        ],
    },
    SplitModel {
        model_id: "glm-5.3-iq1s",
        parts: &[
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00001-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00001-of-00006.gguf", size: 9_428_677, sha256: "ff3adab0853dfb00bdf3889ec3f5556196f56b65783115720d57767bbd760dd9" },
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00002-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00002-of-00006.gguf", size: 49_968_868_928, sha256: "659d04cf4fc0b6026944f34c0b590a635803bff06c1775361e28490db7b168f8" },
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00003-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00003-of-00006.gguf", size: 49_728_982_688, sha256: "433302bac0e2d54da64c7c2f28509fa1b235aeccdf5b215a8a446ebaad1b5b27" },
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00004-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00004-of-00006.gguf", size: 49_210_788_064, sha256: "d0a6f19452d5b5cd498e1eb8fbe856e00aed7da1f80c27c095301eabe81e9bc1" },
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00005-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00005-of-00006.gguf", size: 49_471_673_632, sha256: "2ea1537ffab40fa8b8584a8647ec10fbaa6199dfed45e4019b822da2b319db37" },
            SplitPart { file: "GLM-5.3-UD-IQ1_S-00006-of-00006.gguf", url: "https://huggingface.co/unsloth/GLM-5.3-GGUF/resolve/main/UD-IQ1_S/GLM-5.3-UD-IQ1_S-00006-of-00006.gguf", size: 18_325_623_904, sha256: "42a76ef04ffc5e321e1240f4e572b6fa6fc3315da5bea22fb598d7460db210fe" },
        ],
    },
];

pub fn parts_for(model_id: &str) -> Option<&'static [SplitPart]> {
    SPLITS.iter().find(|s| s.model_id == model_id).map(|s| s.parts)
}

/// How many files the model has on the disk (1 for a plain entry).
pub fn part_count(e: &CatalogEntry) -> usize {
    parts_for(e.id).map_or(1, <[SplitPart]>::len)
}

/// Is the model complete in `dir`: every shard and the companion `mmproj` when it has one.
pub fn is_installed(dir: &std::path::Path, e: &CatalogEntry) -> bool {
    let parts_ok = match parts_for(e.id) {
        Some(parts) => parts.iter().all(|p| dir.join(p.file).is_file()),
        None => dir.join(e.file).is_file(),
    };
    parts_ok && mmproj_for(e.id).is_none_or(|_| dir.join(mmproj_file(e)).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_files_belong_to_entries_and_have_real_hashes() {
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
        for e in CATALOG {
            assert!(hex(e.sha256), "{}: sha256", e.id);
        }
        for m in MMPROJ {
            assert!(find(m.model_id).is_some(), "{}", m.model_id);
            assert!(hex(m.sha256) && m.size > 0, "{}", m.model_id);
        }
        let vox = mmproj_for("voxtral-mini-3b").unwrap();
        assert_eq!(vox.audio_languages, ["en", "fr", "de", "es", "it", "pt", "nl", "hi"]);
        assert!(find("voxtral-mini-3b").unwrap().native, "audio and text compared with llama.cpp (D102, D107)");
        assert!(mmproj_for("smolvlm-500m").unwrap().audio_languages.is_empty());
        assert!(mmproj_for("qwen3vl-2b").unwrap().audio_languages.is_empty());
        assert!(find("qwen3vl-2b").unwrap().native, "compared with llama.cpp (D105)");
    }

    #[test]
    fn d121_entries_are_consistent_and_not_native() {
        let ids = ["glm-ocr", "granite-docling-258m", "translategemma-4b", "embeddinggemma-300m", "bge-m3", "gpt-oss-20b"];
        for id in ids {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            // TranslateGemma was validated against llama.cpp on 2026-12-02 (D129): the only one of the six that is native
            assert_eq!(e.native, id == "translategemma-4b", "{id}: native only after a validation against llama.cpp");
            assert!(e.url.starts_with("https://huggingface.co/") && e.url.ends_with(e.file), "{id}: url/file");
            assert!(e.size > 0 && !e.non_commercial, "{id}");
        }
        // unique ids and files across the whole catalog
        for (i, a) in CATALOG.iter().enumerate() {
            for b in &CATALOG[i + 1..] {
                assert!(a.id != b.id && a.file != b.file, "duplicate {} / {}", a.id, b.id);
            }
        }
        assert!(find("embeddinggemma-300m").unwrap().embedding && find("bge-m3").unwrap().embedding);
        assert!(mmproj_for("glm-ocr").is_some_and(|m| m.audio_languages.is_empty() && m.size == 484_403_648));
        assert!(mmproj_for("granite-docling-258m").is_some_and(|m| m.audio_languages.is_empty()));
        // heavy model: the "recommended" rule (min_ram_gb <= RAM / 2) must not pick it below 32 GB
        let g = find("gpt-oss-20b").unwrap();
        assert!(g.min_ram_gb * 2 > 16 + 8 && g.thinking && g.size > 12_000_000_000);
    }

    /// D156: the catalog texts must not claim more than was measured. TranslateGemma translates in the plain chat only
    /// with its long official instruction (the Translate window adds it); Granite Docling was tried on one synthetic
    /// page (title missed, table flattened), so no claim of table structure or full-page reading.
    #[test]
    fn d156_catalog_texts_do_not_overclaim() {
        let tg = find("translategemma-4b").unwrap().desc;
        assert!(tg.contains("Translate button") && tg.contains("long official instruction"), "window recommended, chat needs the instruction");
        assert!(tg.contains("not translated unless"), "plain chat limit visible");
        let gd = find("granite-docling-258m").unwrap().desc;
        assert!(gd.contains("missed the title") && gd.contains("flattened a table"), "the measured limits stay visible");
        assert!(gd.contains("synthetic"), "says what it was tried on");
        // the old claim: a list of structures the model was never shown to produce
        assert!(!gd.contains("headings, tables, code, formulas"), "no claim of structure");
        assert!(!gd.contains("converts a page image into structured text"), "no claim of conversion");
    }

    /// D141: DeepSeek-R1 distills and the very large split models are data only: never native, hashes and sizes consistent.
    #[test]
    fn d141_distills_and_huge_models_are_data_only() {
        let hex = |s: &str| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
        for id in ["deepseek-r1-distill-qwen-1.5b", "deepseek-r1-distill-llama-8b", "deepseek-r1-distill-qwen-14b"] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            // native only where the real model was compared with llama.cpp (D155: the 1.5B on the F16 file; D170: the 8B on Q8_0 and Q4_K_M); the 14B stays false
            assert!(e.native == (id == "deepseek-r1-distill-qwen-1.5b" || id == "deepseek-r1-distill-llama-8b") && e.thinking && !e.non_commercial && !e.coding && !e.embedding, "{id}");
            assert!(e.url.starts_with("https://huggingface.co/unsloth/") && e.url.ends_with(e.file) && hex(e.sha256), "{id}");
            assert!(parts_for(id).is_none() && e.license.starts_with("MIT"), "{id}");
            // a file of this size needs at least that much RAM
            assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        }
        assert!(find("deepseek-r1-distill-llama-8b").unwrap().license.contains("Llama 3.1"), "the Llama licence must be named");
        // v1: the two newer distills are data until the owner-authorized llama.cpp comparison is done
        for (id, file, size) in [("deepseek-r1-0528-qwen3-8b", "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf", 5_027_785_216u64), ("deepseek-r1-distill-qwen-7b", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", 4_683_073_248u64)] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            assert!(!e.native && e.thinking && !e.non_commercial && !e.coding && !e.embedding, "{id}");
            assert!(e.file == file && e.size == size && hex(e.sha256) && e.url == format!("https://huggingface.co/unsloth/{}-GGUF/resolve/main/{file}", file.trim_end_matches("-Q4_K_M.gguf")), "{id}");
            assert!(parts_for(id).is_none() && e.license.starts_with("MIT") && u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
        }
        for id in ["qwen3.8-flash-next", "glm-5.3-flash-iq1s", "glm-5.3-flash", "glm-5.3-iq1s"] {
            let e = find(id).unwrap_or_else(|| panic!("{id} missing"));
            let parts = parts_for(id).unwrap_or_else(|| panic!("{id}: no SPLITS row"));
            assert!(!e.native && !e.non_commercial && e.size > 90_000_000_000, "{id}");
            assert!(parts.iter().all(|p| hex(p.sha256) && p.url.starts_with("https://huggingface.co/unsloth/")), "{id}");
            // the whole file has to fit in RAM for the first run, so the "recommended" rule (RAM / 2) must never pick it
            assert!(u64::from(e.min_ram_gb) * 1_000_000_000 > e.size, "{id}");
            assert!(e.desc.contains("Nothing was tested at this size"), "{id}: the warning");
        }
        assert!(find("qwen3.8-flash-next").unwrap().desc.contains("AI work assistant"), "Qwen licence clause");
        assert!(find("glm-5.3-iq1s").unwrap().desc.contains("security review"), "GLM-5.3 licence clause");
    }
    /// The three own-engine states (ROADMAP, "Very large models"): "verified" is exactly `native: true`; "experimental" is a separate list whose
    /// entries exist, are not native (the two promises never overlap) and are listed once; everything else is "no".
    #[test]
    fn native_state_has_three_exclusive_states() {
        for e in CATALOG.iter() {
            let s = native_state(e);
            assert_eq!(s == "verified", e.native, "{}", e.id);
            assert_eq!(s == "experimental", !e.native && NATIVE_EXPERIMENTAL.contains(&e.id), "{}", e.id);
            assert!(["verified", "experimental", "no"].contains(&s), "{}", e.id);
        }
        for (i, id) in NATIVE_EXPERIMENTAL.iter().enumerate() {
            let e = find(id).unwrap_or_else(|| panic!("experimental id {id} is not in the catalog"));
            assert!(!e.native, "{id}: verified and experimental at once");
            assert!(!NATIVE_EXPERIMENTAL[..i].contains(id), "{id} listed twice");
        }
    }

}
