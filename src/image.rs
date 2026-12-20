//! Imagens do chat (D58, M6): contrato entre o navegador e o motor próprio.
//!
//! O navegador (canvas) decodifica e redimensiona; o servidor NUNCA decodifica PNG/JPEG/WebP. Em `POST /api/chat`, uma
//! mensagem de usuário pode trazer
//! `"images": [{"grid": [gx, gy], "tiles": ["<base64 de RGB 8 bits, tile×tile×3 bytes>", ...]}]`
//! com os blocos NESTA ORDEM: as fatias linha a linha (`gx·gy` blocos; `grid` [0,0] = sem fatias) e, por último, a visão
//! geral. Cada bloco tem exatamente `tile`×`tile` pixels (o tamanho que o modelo declara em `VisionCaps`, 512 no
//! SmolVLM). Nada disso é guardado: só o nome, o tamanho e o tipo "image" vão para o histórico (`history::AttachMeta`).
//! O conteúdo é DADO não confiável: limites de contagem e de tamanho são checados ANTES de decodificar.
//!
//! Models with their own resize rule (Qwen3-VL, D105) use a second form: `GET /api/vision` returns `fit`
//! (`{factor, min_pixels, max_pixels}`), the page scales the whole image to one size that satisfies it and sends
//! `"images": [{"size": [w, h], "rgb": "<base64 of w*h*3 bytes>"}]`. [`FitRule::fit`] is the rule, mirrored in the page.

use serde_json::Value;

/// Limite do arquivo ORIGINAL escolhido pelo usuário (checado no navegador, como nos demais anexos).
#[allow(dead_code)] // checado no navegador; fica aqui como contrato
pub const MAX_FILE_BYTES: usize = 5 * 1024 * 1024;
/// Uma imagem por pedido nesta versão (o KV cache identifica a imagem por um só hash; ver `native::vision::prompt`).
pub const MAX_IMAGES_PER_REQUEST: usize = 1;

/// O que o motor ativo sabe fazer com imagens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionCaps {
    /// lado de cada bloco, em pixels (512 no SmolVLM)
    pub tile: usize,
    /// vetores de imagem por bloco (64 no SmolVLM)
    pub per_tile: usize,
    /// maior grade de fatias por lado (a visão geral vem a mais)
    pub max_grid: usize,
    /// Idefics3 "longest edge" rule (Granite Docling): 0 = none (tiles of the stretched image as in SmolVLM); else the image is scaled
    /// to this longest side keeping its ratio, then to whole tiles (`native::vision::lanczos`); `max_grid` is `longest_edge / tile`
    pub longest_edge: usize,
    /// `None` = square tiles (SmolVLM); `Some` = one image resized to a size the model accepts (Qwen3-VL)
    pub fit: Option<FitRule>,
}

/// Size rule of a model that takes the whole image at its own resolution: both sides are multiples of `factor`
/// (patch x merge) and the area is between `min_pixels` and `max_pixels`. Each `factor` x `factor` square is one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitRule {
    pub factor: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

/// The step of the Gemma 4 vision tower (16 pixel patches, pooled 3 x 3). llama.cpp does not set `image_round_half_even` for it, so a
/// side that is exactly half way between two steps rounds AWAY from zero there (every other tower here rounds it to even).
pub const GEMMA4_FIT_FACTOR: usize = 48;

impl FitRule {
    /// Does a half round away from zero (llama.cpp's `std::round`) instead of to even?
    fn half_away(&self) -> bool {
        #[cfg(test)]
        if std::env::var("BURITI_PLANT_A27_G4VIS").is_ok_and(|v| v == "1") {
            return false;
        }
        self.factor == GEMMA4_FIT_FACTOR
    }

    /// Target size for a `w` x `h` original: `calc_size_preserved_ratio` of llama.cpp b12606
    /// (`tools/mtmd/mtmd-image.cpp`, MIT), the rule it uses for Qwen3-VL images (f32 arithmetic, round half to even;
    /// half away from zero for Gemma 4, see [`GEMMA4_FIT_FACTOR`]),
    /// plus a last clamp of the long side for aspect ratios so extreme that the original rule would exceed `max_pixels`.
    /// The page mirrors it in JavaScript (the browser resizes there); `/v1` uses this one (`v1_images`).
    pub fn fit(&self, w: usize, h: usize) -> (usize, usize) {
        let f = self.factor;
        if w == 0 || h == 0 || f == 0 {
            return (0, 0);
        }
        let (wf, hf) = (w as f32, h as f32);
        let away = self.half_away();
        let round = |x: f32| {
            let q = x / f as f32;
            (if away { q.round() } else { q.round_ties_even() }) as usize * f
        };
        let ceil = |x: f32| (x / f as f32).ceil() as usize * f;
        let floor = |x: f32| (x / f as f32).floor() as usize * f;
        let (mut wb, mut hb) = (round(wf).max(f), round(hf).max(f));
        if wb.saturating_mul(hb) > self.max_pixels {
            let beta = (hf * wf / self.max_pixels as f32).sqrt();
            hb = floor(hf / beta).max(f);
            wb = floor(wf / beta).max(f);
        } else if wb * hb < self.min_pixels {
            let beta = (self.min_pixels as f32 / (hf * wf)).sqrt();
            hb = ceil(hf * beta);
            wb = ceil(wf * beta);
        }
        if wb.saturating_mul(hb) > self.max_pixels {
            if wb >= hb {
                wb = (self.max_pixels / hb / f * f).max(f);
            } else {
                hb = (self.max_pixels / wb / f * f).max(f);
            }
        }
        (wb, hb)
    }

    /// Is `w` x `h` a size the engine accepts?
    pub fn accepts(&self, w: usize, h: usize) -> bool {
        let f = self.factor;
        f > 0 && w >= f && h >= f && w % f == 0 && h % f == 0 && w.checked_mul(h).is_some_and(|a| a >= self.min_pixels && a <= self.max_pixels)
    }
}

/// Imagem de uma mensagem, já validada: blocos RGB (fatias linha a linha e, por último, a visão geral).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatImage {
    /// índice da mensagem (em `ChatRequest::messages`) a que a imagem pertence
    pub msg: usize,
    pub grid: (usize, usize),
    pub tiles: Vec<Vec<u8>>,
    /// `Some((w, h))`: one whole image of that size (models with a [`FitRule`]); then `tiles` has exactly one entry
    pub size: Option<(usize, usize)>,
}

impl ChatImage {
    pub fn n_tiles(&self) -> usize {
        self.tiles.len()
    }
}

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Base64 padrão (RFC 4648), estrito: sem espaços, com `=` de preenchimento e bits finais zerados.
/// `expect_len` é o tamanho exato esperado da saída; o tamanho do texto é conferido antes de alocar.
pub fn b64_decode_exact(s: &str, expect_len: usize) -> Result<Vec<u8>, String> {
    let b = s.as_bytes();
    if b.len() != expect_len.div_ceil(3) * 4 {
        return Err("the base64 length does not match".into());
    }
    let mut out = Vec::with_capacity(expect_len);
    for (ci, chunk) in b.chunks(4).enumerate() {
        let last = ci == b.len() / 4 - 1;
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err("invalid base64 padding".into());
        }
        let mut v = [0u8; 4];
        for (i, &c) in chunk[..4 - pad].iter().enumerate() {
            v[i] = b64_val(c).ok_or("invalid base64 character")?;
        }
        let n = ((v[0] as u32) << 18) | ((v[1] as u32) << 12) | ((v[2] as u32) << 6) | v[3] as u32;
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        let take = 3 - pad;
        // bits que sobram no último grupo têm de ser zero (forma canônica)
        if pad > 0 && bytes[take..].iter().any(|&x| x != 0) {
            return Err("the trailing base64 bits are not zero".into());
        }
        out.extend_from_slice(&bytes[..take]);
    }
    if out.len() != expect_len {
        return Err("the decoded length does not match".into());
    }
    Ok(out)
}

/// Lê `messages[i].images` do corpo de `/api/chat`. `caps` = o que o motor ativo aceita (`None` = não aceita imagem).
/// Sem nenhuma imagem no corpo devolve lista vazia (e não exige `caps`).
pub fn parse_request_images(messages: &Value, caps: Option<VisionCaps>) -> Result<Vec<ChatImage>, String> {
    let Some(arr) = messages.as_array() else { return Ok(vec![]) };
    let mut out: Vec<ChatImage> = Vec::new();
    for (mi, m) in arr.iter().enumerate() {
        let Some(imgs) = m.get("images") else { continue };
        let Some(imgs) = imgs.as_array() else { return Err(crate::errcode::coded("err_img_invalid", &[], "invalid images: a list was expected")) };
        if imgs.is_empty() {
            continue;
        }
        let Some(caps) = caps else { return Err(crate::errcode::coded("err_img_novision", &[], "The active model does not accept images.")) };
        if m.get("role").and_then(Value::as_str) != Some("user") {
            return Err(crate::errcode::coded("err_img_invalid", &[], "images are only accepted in user messages"));
        }
        for im in imgs {
            if out.len() >= MAX_IMAGES_PER_REQUEST {
                return Err(crate::errcode::coded("err_img_one", &[], format!("Only {MAX_IMAGES_PER_REQUEST} image per request is allowed.")));
            }
            if let Some(rule) = caps.fit {
                out.push(parse_fitted(im, mi, rule)?);
                continue;
            }
            let g =im.get("grid").and_then(Value::as_array).ok_or_else(|| crate::errcode::coded("err_img_invalid", &[], "the image has no `grid`"))?;
            let (gx, gy) = match (g.first().and_then(Value::as_u64), g.get(1).and_then(Value::as_u64), g.len()) {
                (Some(x), Some(y), 2) => (x as usize, y as usize),
                _ => return Err(crate::errcode::coded("err_img_invalid", &[], "invalid `grid`")),
            };
            if gx > caps.max_grid || gy > caps.max_grid || (gx == 0) != (gy == 0) {
                return Err(crate::errcode::coded("err_img_invalid", &[], format!("invalid tile grid ({gx}x{gy}); the maximum is {0}x{0}", caps.max_grid)));
            }
            let want = if gx * gy > 0 { gx * gy + 1 } else { 1 };
            let tiles = im.get("tiles").and_then(Value::as_array).ok_or_else(|| crate::errcode::coded("err_img_invalid", &[], "the image has no `tiles`"))?;
            if tiles.len() != want {
                return Err(crate::errcode::coded("err_img_invalid", &[], format!("the {gx}x{gy} grid needs {want} tiles, got {}", tiles.len())));
            }
            let size = caps.tile * caps.tile * 3;
            let mut dec = Vec::with_capacity(want);
            for t in tiles {
                let s = t.as_str().ok_or_else(|| crate::errcode::coded("err_img_invalid", &[], "an image tile is not base64 text"))?;
                dec.push(b64_decode_exact(s, size).map_err(|e| crate::errcode::coded("err_img_invalid", &[], format!("invalid image tile: {e}")))?);
            }
            out.push(ChatImage { msg: mi, grid: (gx, gy), tiles: dec, size: None });
        }
    }
    Ok(out)
}

/// The `{"size": [w, h], "rgb": "..."}` form. The size is validated BEFORE the base64 is decoded.
fn parse_fitted(im: &Value, msg: usize, rule: FitRule) -> Result<ChatImage, String> {
    let bad = |why: String| crate::errcode::coded("err_img_invalid", &[], why);
    let s = im.get("size").and_then(Value::as_array).ok_or_else(|| bad("the image has no `size`".into()))?;
    let (w, h) = match (s.first().and_then(Value::as_u64), s.get(1).and_then(Value::as_u64), s.len()) {
        (Some(w), Some(h), 2) => (w as usize, h as usize),
        _ => return Err(bad("invalid `size`".into())),
    };
    if !rule.accepts(w, h) {
        return Err(bad(format!("invalid image size {w}x{h}: both sides must be multiples of {} and the area between {} and {} pixels", rule.factor, rule.min_pixels, rule.max_pixels)));
    }
    let t = im.get("rgb").and_then(Value::as_str).ok_or_else(|| bad("the image has no `rgb` data".into()))?;
    let data = b64_decode_exact(t, w * h * 3).map_err(|e| bad(format!("invalid image data: {e}")))?;
    Ok(ChatImage { msg, grid: (0, 0), tiles: vec![data], size: Some((w, h)) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn b64(data: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in data.chunks(3) {
            let n = ((c[0] as u32) << 16) | ((*c.get(1).unwrap_or(&0) as u32) << 8) | *c.get(2).unwrap_or(&0) as u32;
            s.push(T[(n >> 18) as usize & 63] as char);
            s.push(T[(n >> 12) as usize & 63] as char);
            s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
            s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
        }
        s
    }

    #[test]
    fn base64_vectors_and_strictness() {
        // vetores da RFC 4648
        for (plain, enc) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")] {
            assert_eq!(b64_decode_exact(enc, plain.len()).unwrap(), plain.as_bytes(), "{enc}");
        }
        // ida e volta com todos os bytes
        let all: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        assert_eq!(b64_decode_exact(&b64(&all), all.len()).unwrap(), all);
        // estrito: tamanho errado, caractere inválido, espaço, preenchimento no meio, bits finais não zero
        assert!(b64_decode_exact("Zm9v", 4).is_err());
        assert!(b64_decode_exact("Zm9", 2).is_err());
        assert!(b64_decode_exact("Zm9*", 3).is_err());
        assert!(b64_decode_exact("Zm9 ", 3).is_err());
        assert!(b64_decode_exact("Zg==Zg==", 2).is_err());
        assert!(b64_decode_exact("Zh==", 1).is_err()); // 'h' deixa bits não zero
        assert!(b64_decode_exact("Zm8=", 3).is_err()); // saída de 2 bytes não é 3
    }

    fn caps() -> VisionCaps {
        VisionCaps { tile: 4, per_tile: 1, max_grid: 3, longest_edge: 0, fit: None }
    }

    #[test]
    fn fit_rule_follows_llama_cpp_and_stays_in_bounds() {
        // Qwen3-VL: factor 32, 8 to 1024 vectors
        let r = FitRule { factor: 32, min_pixels: 8 * 1024, max_pixels: 1024 * 1024 };
        // already a valid size: unchanged (llama.cpp then resizes by identity)
        for (w, h) in [(512, 384), (32, 256), (1024, 1024), (640, 448)] {
            assert_eq!(r.fit(w, h), (w, h), "{w}x{h}");
        }
        // round half to even: 80/32 = 2.5 -> 2, 112/32 = 3.5 -> 4
        assert_eq!(r.fit(80 * 4, 112 * 4), (320, 448));
        assert_eq!(r.fit(112, 112), (128, 128));
        assert_eq!(r.fit(80, 112), (64, 128));
        // too large: floor of the area-preserving scale
        assert_eq!(r.fit(4000, 3000), (1152, 864));
        assert_eq!(r.fit(3000, 4000), (864, 1152));
        // too small: ceil of the area-preserving scale
        assert_eq!(r.fit(40, 40), (96, 96));
        // every size, including extreme aspect ratios, ends up accepted
        for (w, h) in [(1, 1), (1, 100_000), (100_000, 1), (7, 3000), (65_535, 65_535), (33, 31), (1170, 2532), (2480, 3508)] {
            let (a, b) = r.fit(w, h);
            assert!(r.accepts(a, b), "{w}x{h} -> {a}x{b}");
        }
        assert!(!r.accepts(100, 128) && !r.accepts(32, 32) && !r.accepts(2048, 1024) && !r.accepts(0, 32) && !r.accepts(usize::MAX - 31, 64));
    }

    #[test]
    fn parse_fitted_images() {
        let rule = FitRule { factor: 4, min_pixels: 16, max_pixels: 64 };
        let caps = Some(VisionCaps { tile: 4, per_tile: 1, max_grid: 0, longest_edge: 0, fit: Some(rule) });
        let rgb = b64(&[9u8; 8 * 4 * 3]);
        let one = |im: Value| json!([{"role":"user","content":"x","images":[im]}]);
        let ok = one(json!({"size":[8,4],"rgb":rgb}));
        let r = parse_request_images(&ok, caps).unwrap();
        assert_eq!((r[0].size, r[0].grid, r[0].tiles.len(), r[0].tiles[0].len()), (Some((8, 4)), (0, 0), 1, 96));
        let err = |v: Value| crate::errcode::english(&parse_request_images(&v, caps).unwrap_err());
        assert!(err(one(json!({"size":[6,4],"rgb":rgb}))).contains("multiples"));
        assert!(err(one(json!({"size":[16,16],"rgb":rgb}))).contains("multiples"));
        assert!(err(one(json!({"size":[4,8],"rgb":b64(&[9u8; 90])}))).contains("invalid image data"));
        assert!(err(one(json!({"size":[8],"rgb":rgb}))).contains("size"));
        assert!(err(one(json!({"size":[18446744073709551612u64, 8],"rgb":rgb}))).contains("multiples"));
        assert!(err(one(json!({"size":[8,4]}))).contains("rgb"));
        // the tile form is not accepted by a fit model, and the fit form is not accepted by a tile model
        assert!(err(one(json!({"grid":[0,0],"tiles":[tile_b64()]}))).contains("size"));
        assert!(parse_request_images(&ok, Some(VisionCaps { tile: 4, per_tile: 1, max_grid: 3, longest_edge: 0, fit: None })).is_err());
    }
    fn tile_b64() -> String {
        b64(&vec![7u8; 4 * 4 * 3])
    }

    #[test]
    fn parse_images_accepts_valid_and_rejects_the_rest() {
        let t = tile_b64();
        let ok = json!([{"role":"user","content":"x","images":[{"grid":[0,0],"tiles":[t]}]}]);
        let r = parse_request_images(&ok, Some(caps())).unwrap();
        assert_eq!((r.len(), r[0].msg, r[0].grid, r[0].tiles.len(), r[0].tiles[0].len()), (1, 0, (0, 0), 1, 48));
        let grid = json!([{"role":"assistant","content":"a"},{"role":"user","content":"x","images":[{"grid":[2,1],"tiles":[t,t,t]}]}]);
        let r = parse_request_images(&grid, Some(caps())).unwrap();
        assert_eq!((r[0].msg, r[0].n_tiles()), (1, 3));
        // sem imagem: vazio e não exige capacidade; com lista vazia também
        assert!(parse_request_images(&json!([{"role":"user","content":"x"}]), None).unwrap().is_empty());
        assert!(parse_request_images(&json!([{"role":"user","content":"x","images":[]}]), None).unwrap().is_empty());
        let en = |s: &str| crate::errcode::english(s);
        let bad = |v: Value, c: Option<VisionCaps>| en(&parse_request_images(&v, c).unwrap_err());
        // motor sem visão
        assert!(en(&bad(ok.clone(), None)).contains("does not accept images"));
        // papel errado
        assert!(bad(json!([{"role":"assistant","content":"x","images":[{"grid":[0,0],"tiles":[t]}]}]), Some(caps())).contains("user messages"));
        // contagem de blocos, grade, tamanho do bloco, texto não base64, imagens demais
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[2,1],"tiles":[t,t]}]}]), Some(caps())).contains("needs 3 tiles"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[4,1],"tiles":[t]}]}]), Some(caps())).contains("grid"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[1,0],"tiles":[t]}]}]), Some(caps())).contains("grid"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[0,0],"tiles":[b64(&[1u8; 45])]}]}]), Some(caps())).contains("invalid"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[0,0],"tiles":[5]}]}]), Some(caps())).contains("base64"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"grid":[0,0],"tiles":[t]},{"grid":[0,0],"tiles":[t]}]}]), Some(caps())).contains("per request"));
        assert!(bad(json!([{"role":"user","content":"x","images":{"grid":[0,0]}}]), Some(caps())).contains("list"));
        assert!(bad(json!([{"role":"user","content":"x","images":[{"tiles":[t]}]}]), Some(caps())).contains("grid"));
    }
}
