//! `UNet2DConditionModel` of the Stable Diffusion family (SD 2.x / SD-Turbo, SD 1.x, SDXS), CPU, f32 activations, weights read
//! from the safetensors file on the fly (f16 stays f16 in the mapped file; `ops` converts tile by tile). SPEC C.4.
//!
//! The network is described by `UNetConfig` (channels per level, layers per block, which levels have attention, heads, optional
//! mid block, cross-attention width); `UNet::load` turns it into a plan, checks that every tensor exists with the right shape and
//! names the first one that does not. Linear or 1x1-convolution projections in the transformers are accepted as the file has them.
//! The forward pass checks `cancel` between blocks and reports progress as a fraction.

use std::sync::atomic::{AtomicBool, Ordering};

use super::ops::{self, Tensor};
use super::weights::{WTensor, Weights};

/// Test-only planted defects (`BURITI_PLANT_IG3=<n>`): 30 a wrong skip connection, 31 cross-attention query from the un-normalised
/// tensor, 32 no time-embedding add, 33 GEGLU gate and value swapped, 34 wrong GroupNorm groups, 35 no cos/sin flip, 36 the
/// transformer residual is missing, 37 wrong head count, 40 (scheduler) no input scaling. Never true outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_IG3").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Debug, PartialEq)]
pub struct UNetConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    /// channels of each level, shallowest first
    pub block_out: Vec<usize>,
    /// resnets per down block (the up blocks have one more)
    pub layers_per_block: usize,
    /// transformer in the down block of level `i`
    pub down_attn: Vec<bool>,
    /// transformer in the up block `i` (0 = the deepest level)
    pub up_attn: Vec<bool>,
    /// attention heads per level (diffusers' `attention_head_dim` holds the number of heads)
    pub heads: Vec<usize>,
    /// `BasicTransformerBlock`s per transformer, per level
    pub depth: Vec<usize>,
    pub mid_block: bool,
    pub cross_dim: usize,
    pub groups: usize,
    pub eps: f32,
    /// the epsilon of the GroupNorm in front of each transformer (diffusers: 1e-6)
    pub tf_eps: f32,
    /// `time_cond_proj_dim`: width of the extra condition added to the time embedding (LCM: the guidance-scale embedding, 256);
    /// `None` for every other model
    pub time_cond_dim: Option<usize>,
    /// `addition_embed_type: "text_time"` (SDXL): the pooled text embedding and the six size ids are embedded and ADDED to the time
    /// embedding; `None` for every model before SDXL
    pub add_embed: Option<AddEmbed>,
}

/// The SDXL added conditioning (`addition_time_embed_dim` 256, `projection_class_embeddings_input_dim` 2816 = 1280 pooled + 6 x 256).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AddEmbed {
    /// width of the sinusoidal embedding of ONE size id
    pub time_dim: usize,
    /// input width of `add_embedding.linear_1`
    pub in_dim: usize,
}

/// The number of size ids of the SDXL micro-conditioning: original h, w, crop top, left, target h, w.
pub const TIME_IDS: usize = 6;

/// What the added conditioning of a `text_time` UNet is made of: the pooled text embedding and the six size ids (as numbers).
pub struct Added<'a> {
    pub text_embeds: &'a [f32],
    pub time_ids: &'a [f32],
}

impl UNetConfig {
    /// SDXL base 1.0 and the distilled models built on it (SDXL-Lightning): 3 levels of 320/640/1280, transformer depth 1/2/10 (the middle
    /// block takes 10), cross-attention width 2048 (CLIP-L 768 + OpenCLIP-bigG 1280), the `text_time` added embedding.
    pub fn sdxl() -> UNetConfig {
        UNetConfig {
            in_channels: 4,
            out_channels: 4,
            block_out: vec![320, 640, 1280],
            layers_per_block: 2,
            down_attn: vec![false, true, true],
            up_attn: vec![true, true, false],
            heads: vec![5, 10, 20],
            depth: vec![1, 2, 10],
            mid_block: true,
            cross_dim: 2048,
            groups: 32,
            eps: 1e-5,
            tf_eps: 1e-6,
            time_cond_dim: None,
            add_embed: Some(AddEmbed { time_dim: 256, in_dim: 2816 }),
        }
    }
}

impl UNetConfig {
    /// SD-Turbo / SD 2.x (865.9 M parameters).
    pub fn sd_turbo() -> UNetConfig {
        UNetConfig {
            in_channels: 4,
            out_channels: 4,
            block_out: vec![320, 640, 1280, 1280],
            layers_per_block: 2,
            down_attn: vec![true, true, true, false],
            up_attn: vec![false, true, true, true],
            heads: vec![5, 10, 20, 20],
            depth: vec![1, 1, 1, 1],
            mid_block: true,
            cross_dim: 1024,
            groups: 32,
            eps: 1e-5,
            tf_eps: 1e-6,
            time_cond_dim: None,
            add_embed: None,
        }
    }

    /// SDXS-512-DreamShaper (315.7 M parameters; SPEC C.7).
    pub fn sdxs_512() -> UNetConfig {
        UNetConfig {
            in_channels: 4,
            out_channels: 4,
            block_out: vec![320, 640, 1280],
            layers_per_block: 1,
            down_attn: vec![false, true, true],
            up_attn: vec![true, true, false],
            heads: vec![8, 8, 8],
            depth: vec![1, 1, 1],
            mid_block: false,
            cross_dim: 768,
            groups: 32,
            eps: 1e-5,
            tf_eps: 1e-6,
            time_cond_dim: None,
            add_embed: None,
        }
    }

    /// SD 1.5 with the LCM guidance input (LCM-Dreamshaper-v7: 860 M parameters, `time_cond_proj_dim` 256).
    pub fn lcm_sd15() -> UNetConfig {
        UNetConfig {
            in_channels: 4,
            out_channels: 4,
            block_out: vec![320, 640, 1280, 1280],
            layers_per_block: 2,
            down_attn: vec![true, true, true, false],
            up_attn: vec![false, true, true, true],
            heads: vec![8, 8, 8, 8],
            depth: vec![1, 1, 1, 1],
            mid_block: true,
            cross_dim: 768,
            groups: 32,
            eps: 1e-5,
            tf_eps: 1e-6,
            time_cond_dim: Some(256),
            add_embed: None,
        }
    }

    /// Reads a diffusers `unet/config.json`. Features this engine does not have (added embeddings, class embeddings, a time
    /// condition projection, another activation) are an error, never ignored.
    pub fn from_json(text: &str) -> Result<UNetConfig, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("unet config is not valid JSON: {e}"))?;
        let uarr = |k: &str| -> Result<Vec<usize>, String> {
            v.get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("unet config: missing list {k}"))?
                .iter()
                .map(|e| e.as_u64().map(|n| n as usize).ok_or_else(|| format!("unet config: {k} must hold integers")))
                .collect()
        };
        let sarr = |k: &str| -> Result<Vec<String>, String> {
            v.get(k)
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("unet config: missing list {k}"))?
                .iter()
                .map(|e| e.as_str().map(|s| s.to_string()).ok_or_else(|| format!("unet config: {k} must hold strings")))
                .collect()
        };
        let uint = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map(|n| n as usize).unwrap_or(d);
        for k in ["class_embed_type", "encoder_hid_dim_type"] {
            if v.get(k).is_some_and(|x| !x.is_null()) {
                return Err(format!("unet config: {k} is not supported by this engine"));
            }
        }
        // the SDXL added embedding is the only one supported; its sinusoids must be the ones of the timestep (cos first, no shift)
        let add_embed = match v.get("addition_embed_type") {
            None | Some(serde_json::Value::Null) => None,
            Some(x) if x.as_str() == Some("text_time") => {
                if v.get("flip_sin_to_cos").is_some_and(|f| f.as_bool() != Some(true)) || v.get("freq_shift").is_some_and(|f| f.as_f64() != Some(0.0)) {
                    return Err("unet config: only flip_sin_to_cos true with freq_shift 0 is supported".into());
                }
                let td = uint("addition_time_embed_dim", 0);
                let id = uint("projection_class_embeddings_input_dim", 0);
                if td == 0 || td % 2 != 0 || id <= TIME_IDS * td {
                    return Err("unet config: addition_time_embed_dim and projection_class_embeddings_input_dim do not describe a text_time embedding".into());
                }
                Some(AddEmbed { time_dim: td, in_dim: id })
            }
            Some(x) => return Err(format!("unet config: addition_embed_type {x} is not supported by this engine")),
        };
        if let Some(a) = v.get("act_fn").and_then(|x| x.as_str()) {
            if a != "silu" {
                return Err(format!("unet config: activation {a:?} is not supported (only silu)"));
            }
        }
        let block_out = uarr("block_out_channels")?;
        let n = block_out.len();
        if n == 0 {
            return Err("unet config: no levels".into());
        }
        let down = sarr("down_block_types")?;
        let up = sarr("up_block_types")?;
        if down.len() != n || up.len() != n {
            return Err("unet config: the block type lists do not match block_out_channels".into());
        }
        let kind = |s: &str, down: bool| -> Result<bool, String> {
            match (s, down) {
                ("CrossAttnDownBlock2D", true) | ("CrossAttnUpBlock2D", false) => Ok(true),
                ("DownBlock2D", true) | ("UpBlock2D", false) => Ok(false),
                _ => Err(format!("unet config: block type {s:?} is not supported")),
            }
        };
        let down_attn = down.iter().map(|s| kind(s, true)).collect::<Result<Vec<_>, _>>()?;
        let up_attn = up.iter().map(|s| kind(s, false)).collect::<Result<Vec<_>, _>>()?;
        let per_level = |k: &str, d: usize| -> Result<Vec<usize>, String> {
            match v.get(k) {
                None | Some(serde_json::Value::Null) => Ok(vec![d; n]),
                Some(x) if x.is_u64() => Ok(vec![x.as_u64().unwrap() as usize; n]),
                Some(_) => {
                    let l = uarr(k)?;
                    if l.len() != n {
                        return Err(format!("unet config: {k} has {} entries for {n} levels", l.len()));
                    }
                    Ok(l)
                }
            }
        };
        let heads = per_level("attention_head_dim", 8)?;
        let depth = per_level("transformer_layers_per_block", 1)?;
        let mid_block = match v.get("mid_block_type") {
            None => true,
            Some(serde_json::Value::Null) => false,
            Some(x) if x.as_str() == Some("UNetMidBlock2DCrossAttn") => true,
            Some(x) => return Err(format!("unet config: mid block {x} is not supported")),
        };
        let cfg = UNetConfig {
            in_channels: uint("in_channels", 4),
            out_channels: uint("out_channels", 4),
            block_out,
            layers_per_block: uint("layers_per_block", 2),
            down_attn,
            up_attn,
            heads,
            depth,
            mid_block,
            cross_dim: uint("cross_attention_dim", 768),
            groups: uint("norm_num_groups", 32),
            eps: v.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32,
            tf_eps: 1e-6,
            time_cond_dim: match v.get("time_cond_proj_dim") {
                None | Some(serde_json::Value::Null) => None,
                Some(x) => Some(x.as_u64().filter(|n| *n > 0).ok_or("unet config: time_cond_proj_dim must be a positive integer")? as usize),
            },
            add_embed,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<(), String> {
        let n = self.block_out.len();
        if n == 0 || self.heads.len() != n || self.depth.len() != n || self.down_attn.len() != n || self.up_attn.len() != n {
            return Err("unet config: the per-level lists have different lengths".into());
        }
        if self.groups == 0 || self.layers_per_block == 0 {
            return Err("unet config: groups and layers must be positive".into());
        }
        for (i, &c) in self.block_out.iter().enumerate() {
            if c == 0 || c % self.groups != 0 {
                return Err(format!("unet config: {c} channels are not divisible by {} groups", self.groups));
            }
            if self.heads[i] == 0 || c % self.heads[i] != 0 {
                return Err(format!("unet config: {c} channels are not divisible by {} heads", self.heads[i]));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the plan: what the forward pass runs, with the tensor name prefixes and the channel counts

#[derive(Clone, Debug)]
struct ResP {
    prefix: String,
    cin: usize,
    cout: usize,
}

#[derive(Clone, Debug)]
struct TfP {
    prefix: String,
    c: usize,
    heads: usize,
    depth: usize,
}

#[derive(Clone, Debug)]
struct DownLevel {
    res: Vec<ResP>,
    attn: Vec<Option<TfP>>,
    /// prefix of the downsampling convolution
    down: Option<(String, usize)>,
}

#[derive(Clone, Debug)]
struct UpLevel {
    res: Vec<ResP>,
    attn: Vec<Option<TfP>>,
    up: Option<(String, usize)>,
}

#[derive(Clone, Debug)]
struct Plan {
    down: Vec<DownLevel>,
    mid: Option<(ResP, TfP, ResP)>,
    up: Vec<UpLevel>,
    blocks: usize,
}

fn make_plan(cfg: &UNetConfig) -> Result<Plan, String> {
    cfg.check()?;
    let n = cfg.block_out.len();
    let mut skips: Vec<usize> = vec![cfg.block_out[0]];
    let mut ch = cfg.block_out[0];
    let mut down = Vec::new();
    let mut blocks = 0usize;
    for i in 0..n {
        let c = cfg.block_out[i];
        let mut lvl = DownLevel { res: vec![], attn: vec![], down: None };
        for j in 0..cfg.layers_per_block {
            lvl.res.push(ResP { prefix: format!("down_blocks.{i}.resnets.{j}"), cin: ch, cout: c });
            ch = c;
            blocks += 1;
            if cfg.down_attn[i] {
                lvl.attn.push(Some(TfP { prefix: format!("down_blocks.{i}.attentions.{j}"), c, heads: cfg.heads[i], depth: cfg.depth[i] }));
                blocks += 1;
            } else {
                lvl.attn.push(None);
            }
            skips.push(c);
        }
        if i + 1 < n {
            lvl.down = Some((format!("down_blocks.{i}.downsamplers.0.conv"), c));
            blocks += 1;
            skips.push(c);
        }
        down.push(lvl);
    }
    let last = n - 1;
    let mid = if cfg.mid_block {
        let c = cfg.block_out[last];
        blocks += 3;
        Some((
            ResP { prefix: "mid_block.resnets.0".into(), cin: c, cout: c },
            TfP { prefix: "mid_block.attentions.0".into(), c, heads: cfg.heads[last], depth: cfg.depth[last] },
            ResP { prefix: "mid_block.resnets.1".into(), cin: c, cout: c },
        ))
    } else {
        None
    };
    let mut up = Vec::new();
    for i in 0..n {
        let lvl_idx = n - 1 - i;
        let c = cfg.block_out[lvl_idx];
        let mut lvl = UpLevel { res: vec![], attn: vec![], up: None };
        for j in 0..cfg.layers_per_block + 1 {
            let s = skips.pop().ok_or("unet plan: the skip stack ran out")?;
            lvl.res.push(ResP { prefix: format!("up_blocks.{i}.resnets.{j}"), cin: ch + s, cout: c });
            ch = c;
            blocks += 1;
            if cfg.up_attn[i] {
                lvl.attn.push(Some(TfP { prefix: format!("up_blocks.{i}.attentions.{j}"), c, heads: cfg.heads[lvl_idx], depth: cfg.depth[lvl_idx] }));
                blocks += 1;
            } else {
                lvl.attn.push(None);
            }
        }
        if i + 1 < n {
            lvl.up = Some((format!("up_blocks.{i}.upsamplers.0.conv"), c));
            blocks += 1;
        }
        up.push(lvl);
    }
    if !skips.is_empty() {
        return Err("unet plan: skip connections are left over".into());
    }
    blocks += 2; // conv_in and the output head
    Ok(Plan { down, mid, up, blocks })
}

// ---------------------------------------------------------------------------------------------------------------------

pub struct UNet<'w> {
    w: &'w Weights,
    cfg: UNetConfig,
    plan: Plan,
    /// width of the time embedding (4 x the first level)
    temb_dim: usize,
}

fn silu_vec(v: &mut [f32]) {
    for x in v {
        *x = *x / (1.0 + (-*x).exp());
    }
}

impl<'w> UNet<'w> {
    /// Builds the plan and checks every tensor of the file (existence and shape); the error names the first problem.
    pub fn load(w: &'w Weights, cfg: UNetConfig) -> Result<UNet<'w>, String> {
        let plan = make_plan(&cfg)?;
        let temb_dim = cfg.block_out[0] * 4;
        let u = UNet { w, cfg, plan, temb_dim };
        u.validate()?;
        Ok(u)
    }

    pub fn config(&self) -> &UNetConfig {
        &self.cfg
    }

    fn need(&self, name: &str, shapes: &[&[usize]]) -> Result<(), String> {
        let s = self.w.shape(name).ok_or_else(|| format!("missing weight tensor {name}"))?;
        if shapes.iter().any(|x| **x == s[..]) {
            Ok(())
        } else {
            Err(format!("tensor {name} has shape {s:?}, expected {:?}", shapes[0]))
        }
    }

    fn need_norm(&self, p: &str, c: usize) -> Result<(), String> {
        self.need(&format!("{p}.weight"), &[&[c]])?;
        self.need(&format!("{p}.bias"), &[&[c]])
    }

    fn need_lin(&self, p: &str, out: usize, inn: usize, bias: bool) -> Result<(), String> {
        self.need(&format!("{p}.weight"), &[&[out, inn]])?;
        if bias {
            self.need(&format!("{p}.bias"), &[&[out]])?;
        }
        Ok(())
    }

    fn need_conv(&self, p: &str, out: usize, inn: usize, k: usize) -> Result<(), String> {
        self.need(&format!("{p}.weight"), &[&[out, inn, k, k]])?;
        self.need(&format!("{p}.bias"), &[&[out]])
    }

    fn validate(&self) -> Result<(), String> {
        let c = &self.cfg;
        let t = self.temb_dim;
        self.need_conv("conv_in", c.block_out[0], c.in_channels, 3)?;
        self.need_lin("time_embedding.linear_1", t, c.block_out[0], true)?;
        self.need_lin("time_embedding.linear_2", t, t, true)?;
        if let Some(d) = c.time_cond_dim {
            self.need_lin("time_embedding.cond_proj", c.block_out[0], d, false)?;
        }
        if let Some(a) = &c.add_embed {
            self.need_lin("add_embedding.linear_1", t, a.in_dim, true)?;
            self.need_lin("add_embedding.linear_2", t, t, true)?;
        }
        let res = |r: &ResP| -> Result<(), String> {
            self.need_norm(&format!("{}.norm1", r.prefix), r.cin)?;
            self.need_conv(&format!("{}.conv1", r.prefix), r.cout, r.cin, 3)?;
            self.need_lin(&format!("{}.time_emb_proj", r.prefix), r.cout, t, true)?;
            self.need_norm(&format!("{}.norm2", r.prefix), r.cout)?;
            self.need_conv(&format!("{}.conv2", r.prefix), r.cout, r.cout, 3)?;
            if r.cin != r.cout {
                self.need_conv(&format!("{}.conv_shortcut", r.prefix), r.cout, r.cin, 1)?;
            }
            Ok(())
        };
        let tf = |a: &TfP| -> Result<(), String> {
            let (p, cc) = (&a.prefix, a.c);
            self.need_norm(&format!("{p}.norm"), cc)?;
            for io in ["proj_in", "proj_out"] {
                self.need(&format!("{p}.{io}.weight"), &[&[cc, cc], &[cc, cc, 1, 1]])?;
                self.need(&format!("{p}.{io}.bias"), &[&[cc]])?;
            }
            for d in 0..a.depth {
                let b = format!("{p}.transformer_blocks.{d}");
                for n in ["norm1", "norm2", "norm3"] {
                    self.need_norm(&format!("{b}.{n}"), cc)?;
                }
                for (an, kv) in [("attn1", cc), ("attn2", self.cfg.cross_dim)] {
                    self.need_lin(&format!("{b}.{an}.to_q"), cc, cc, false)?;
                    self.need_lin(&format!("{b}.{an}.to_k"), cc, kv, false)?;
                    self.need_lin(&format!("{b}.{an}.to_v"), cc, kv, false)?;
                    self.need_lin(&format!("{b}.{an}.to_out.0"), cc, cc, true)?;
                }
                self.need_lin(&format!("{b}.ff.net.0.proj"), 8 * cc, cc, true)?;
                self.need_lin(&format!("{b}.ff.net.2"), cc, 4 * cc, true)?;
            }
            Ok(())
        };
        for l in &self.plan.down {
            for r in &l.res {
                res(r)?;
            }
            for a in l.attn.iter().flatten() {
                tf(a)?;
            }
            if let Some((p, cc)) = &l.down {
                self.need_conv(p, *cc, *cc, 3)?;
            }
        }
        if let Some((a, m, b)) = &self.plan.mid {
            res(a)?;
            tf(m)?;
            res(b)?;
        }
        for l in &self.plan.up {
            for r in &l.res {
                res(r)?;
            }
            for a in l.attn.iter().flatten() {
                tf(a)?;
            }
            if let Some((p, cc)) = &l.up {
                self.need_conv(p, *cc, *cc, 3)?;
            }
        }
        self.need_norm("conv_norm_out", c.block_out[0])?;
        self.need_conv("conv_out", c.out_channels, c.block_out[0], 3)
    }

    // ---- small helpers over the weights -----------------------------------------------------------------------------

    fn t(&self, name: &str) -> Result<WTensor<'_>, String> {
        self.w.get(name)
    }

    fn lin(&self, x: &Tensor, p: &str, bias: bool) -> Result<Tensor, String> {
        let w = self.t(&format!("{p}.weight"))?;
        let b = if bias { Some(self.t(&format!("{p}.bias"))?) } else { None };
        ops::linear(x, &w, b.as_ref())
    }

    /// A projection stored as a linear `[c,c]` or as a 1x1 convolution `[c,c,1,1]`.
    fn proj(&self, x: &Tensor, p: &str) -> Result<Tensor, String> {
        let w = self.t(&format!("{p}.weight"))?;
        let b = self.t(&format!("{p}.bias"))?;
        if w.shape.len() == 4 {
            let w2 = w.reshaped(&[w.shape[0], w.shape[1]])?;
            ops::linear(x, &w2, Some(&b))
        } else {
            ops::linear(x, &w, Some(&b))
        }
    }

    fn conv(&self, x: &Tensor, p: &str, stride: usize, pad: usize) -> Result<Tensor, String> {
        let w = self.t(&format!("{p}.weight"))?;
        let b = self.t(&format!("{p}.bias"))?;
        ops::conv2d(x, &w, Some(&b), stride, pad)
    }

    fn gn(&self, x: &mut Tensor, p: &str, groups: usize, eps: f32, silu: bool) -> Result<(), String> {
        let g = self.t(&format!("{p}.weight"))?;
        let b = self.t(&format!("{p}.bias"))?;
        ops::group_norm_inplace(x, groups, &g, &b, eps, silu)
    }

    fn ln(&self, x: &Tensor, p: &str) -> Result<Tensor, String> {
        let g = self.t(&format!("{p}.weight"))?;
        let b = self.t(&format!("{p}.bias"))?;
        ops::layer_norm(x, &g, &b, 1e-5)
    }

    // ---- blocks -----------------------------------------------------------------------------------------------------

    /// `temb_act` is `silu(temb)`, `[1, temb_dim]`.
    fn resnet(&self, x: &Tensor, r: &ResP, temb_act: &Tensor) -> Result<Tensor, String> {
        let p = &r.prefix;
        let groups1 = if plant(34) { (self.cfg.groups / 2).max(1) } else { self.cfg.groups };
        let mut a = x.clone();
        self.gn(&mut a, &format!("{p}.norm1"), groups1, self.cfg.eps, true)?;
        let mut a = self.conv(&a, &format!("{p}.conv1"), 1, 1)?;
        if !plant(32) {
            let tb = self.lin(temb_act, &format!("{p}.time_emb_proj"), true)?;
            let (c, hw) = (a.shape[1], a.shape[2] * a.shape[3]);
            for ch in 0..c {
                let v = tb.data[ch];
                for e in &mut a.data[ch * hw..(ch + 1) * hw] {
                    *e += v;
                }
            }
        }
        self.gn(&mut a, &format!("{p}.norm2"), self.cfg.groups, self.cfg.eps, true)?;
        let mut a = self.conv(&a, &format!("{p}.conv2"), 1, 1)?;
        if r.cin != r.cout {
            let s = self.conv(x, &format!("{p}.conv_shortcut"), 1, 0)?;
            ops::add_inplace(&mut a, &s)?;
        } else {
            ops::add_inplace(&mut a, x)?;
        }
        Ok(a)
    }

    fn attn(&self, q_in: &Tensor, kv_in: &Tensor, p: &str, heads: usize) -> Result<Tensor, String> {
        let q = self.lin(q_in, &format!("{p}.to_q"), false)?;
        let k = self.lin(kv_in, &format!("{p}.to_k"), false)?;
        let v = self.lin(kv_in, &format!("{p}.to_v"), false)?;
        let heads = if plant(37) { heads * 2 } else { heads };
        let a = ops::attention(&q, &k, &v, heads, false)?;
        self.lin(&a, &format!("{p}.to_out.0"), true)
    }

    fn transformer(&self, x: &Tensor, a: &TfP, ctx: &Tensor) -> Result<Tensor, String> {
        let p = &a.prefix;
        let mut n = x.clone();
        self.gn(&mut n, &format!("{p}.norm"), self.cfg.groups, self.cfg.tf_eps, false)?;
        let (h, w) = (x.shape[2], x.shape[3]);
        let mut t = ops::nchw_to_tokens(&n)?;
        drop(n);
        t = self.proj(&t, &format!("{p}.proj_in"))?;
        for d in 0..a.depth {
            let b = format!("{p}.transformer_blocks.{d}");
            let n1 = self.ln(&t, &format!("{b}.norm1"))?;
            let s = self.attn(&n1, &n1, &format!("{b}.attn1"), a.heads)?;
            ops::add_inplace(&mut t, &s)?;
            let q_in = if plant(31) { t.clone() } else { self.ln(&t, &format!("{b}.norm2"))? };
            let s = self.attn(&q_in, ctx, &format!("{b}.attn2"), a.heads)?;
            ops::add_inplace(&mut t, &s)?;
            let n3 = self.ln(&t, &format!("{b}.norm3"))?;
            let f = self.geglu_ff(&n3, &b, a.c)?;
            ops::add_inplace(&mut t, &f)?;
        }
        let t = self.proj(&t, &format!("{p}.proj_out"))?;
        let mut o = ops::tokens_to_nchw(&t, h, w)?;
        if !plant(36) {
            ops::add_inplace(&mut o, x)?;
        }
        Ok(o)
    }

    /// `ff.net.0.proj` (GEGLU) then `ff.net.2`: `y = a * gelu(g)` with `[a | g] = proj(x)`.
    fn geglu_ff(&self, x: &Tensor, b: &str, c: usize) -> Result<Tensor, String> {
        let pr = self.lin(x, &format!("{b}.ff.net.0.proj"), true)?;
        let hid = 4 * c;
        let tokens = pr.data.len() / (2 * hid);
        let mut y = Tensor::zeros(&[x.shape[0], x.shape[1], hid]);
        let mut gate = Tensor::zeros(&[1, 1, hid * tokens]);
        for r in 0..tokens {
            let (lo, hi) = if plant(33) { (hid, 0) } else { (0, hid) };
            gate.data[r * hid..(r + 1) * hid].copy_from_slice(&pr.data[r * 2 * hid + hi..r * 2 * hid + hi + hid]);
            y.data[r * hid..(r + 1) * hid].copy_from_slice(&pr.data[r * 2 * hid + lo..r * 2 * hid + lo + hid]);
        }
        drop(pr);
        ops::gelu_inplace(&mut gate);
        for (a, g) in y.data.iter_mut().zip(&gate.data) {
            *a *= *g;
        }
        self.lin(&y, &format!("{b}.ff.net.2"), true)
    }

    /// The sinusoidal embedding of the timestep: `[cos(t f_j) ... , sin(t f_j) ...]` (cos first: `flip_sin_to_cos`), in f64.
    pub fn timestep_embedding(t: f32, dim: usize) -> Vec<f32> {
        let half = dim / 2;
        let mut e = vec![0f32; dim];
        for j in 0..half {
            let f = (-(10000f64.ln()) * j as f64 / half as f64).exp();
            let a = t as f64 * f;
            let (c, s) = (a.cos() as f32, a.sin() as f32);
            if plant(35) {
                e[j] = s;
                e[half + j] = c;
            } else {
                e[j] = c;
                e[half + j] = s;
            }
        }
        e
    }

    /// One pass: `x` is the latent `[1, in_channels, h, w]` (already scaled), `ctx` the text context `[1, tokens, cross_dim]`.
    /// Returns the prediction `[1, out_channels, h, w]`. `progress` gets the fraction of the blocks done.
    pub fn forward(&self, x: &Tensor, timestep: f32, ctx: &Tensor, cancel: &AtomicBool, progress: &dyn Fn(f32)) -> Result<Tensor, String> {
        self.forward_cond(x, timestep, ctx, None, cancel, progress)
    }

    /// `forward` with the time condition of the LCM models: `cond` (`time_cond_proj_dim` values, the guidance-scale embedding) goes
    /// through `time_embedding.cond_proj` (no bias) and is ADDED TO THE SINUSOIDAL TIME EMBEDDING before `linear_1` (diffusers
    /// `TimestepEmbedding.forward`). A model with `time_cond_proj_dim` needs it; any other model refuses it.
    pub fn forward_cond(&self, x: &Tensor, timestep: f32, ctx: &Tensor, cond: Option<&[f32]>, cancel: &AtomicBool, progress: &dyn Fn(f32)) -> Result<Tensor, String> {
        self.forward_full(x, timestep, ctx, cond, None, cancel, progress)
    }

    /// The embedding the SDXL `text_time` conditioning adds to the time embedding (diffusers `UNet2DConditionModel.get_aug_embed`):
    /// `add_embeds = [pooled text embedding | sinusoid(id_0) | ... | sinusoid(id_5)]`, then `linear_1`, SiLU, `linear_2`.
    fn aug_embedding(&self, ae: &AddEmbed, a: &Added) -> Result<Tensor, String> {
        if a.time_ids.len() != TIME_IDS {
            return Err(format!("the size conditioning needs {TIME_IDS} ids, got {}", a.time_ids.len()));
        }
        if a.text_embeds.len() + TIME_IDS * ae.time_dim != ae.in_dim {
            return Err(format!("the pooled text embedding has {} values, the added embedding of this model takes {}", a.text_embeds.len(), ae.in_dim - TIME_IDS * ae.time_dim));
        }
        let mut ids: Vec<f32> = a.time_ids.to_vec();
        if super::sdxl::plant(3) {
            ids.reverse(); // planted: the size ids in the wrong order
        }
        let mut time_part: Vec<f32> = Vec::with_capacity(TIME_IDS * ae.time_dim);
        for id in &ids {
            time_part.extend(Self::timestep_embedding(*id, ae.time_dim));
        }
        let mut v: Vec<f32> = Vec::with_capacity(ae.in_dim);
        if super::sdxl::plant(2) {
            v.extend(time_part); // planted: the time part in front of the text part
            v.extend_from_slice(a.text_embeds);
        } else {
            v.extend_from_slice(a.text_embeds);
            v.extend(time_part);
        }
        let mut h = self.lin(&Tensor::new(vec![1, v.len()], v)?, "add_embedding.linear_1", true)?;
        ops::silu_inplace(&mut h);
        self.lin(&h, "add_embedding.linear_2", true)
    }

    /// `forward_cond` with the SDXL added conditioning: a `text_time` model needs `added` and any other model refuses it.
    pub fn forward_full(&self, x: &Tensor, timestep: f32, ctx: &Tensor, cond: Option<&[f32]>, added: Option<&Added>, cancel: &AtomicBool, progress: &dyn Fn(f32)) -> Result<Tensor, String> {
        let c = &self.cfg;
        match (c.time_cond_dim, cond) {
            (Some(d), Some(v)) if v.len() != d => return Err(format!("the time condition has {} values, the model takes {d}", v.len())),
            (Some(_), None) => return Err("this model needs the guidance condition (time_cond_proj_dim)".into()),
            (None, Some(_)) => return Err("this model has no time condition input".into()),
            _ => {}
        }
        match (&c.add_embed, added) {
            (Some(_), None) => return Err("this model needs the pooled text embedding and the size ids (text_time conditioning)".into()),
            (None, Some(_)) => return Err("this model has no added text and size conditioning".into()),
            _ => {}
        }
        if x.shape.len() != 4 || x.shape[0] != 1 || x.shape[1] != c.in_channels {
            return Err(format!("the UNet takes a latent [1,{},h,w], got {:?}", c.in_channels, x.shape));
        }
        let levels = c.block_out.len();
        let div = 1usize << (levels - 1);
        if x.shape[2] % div != 0 || x.shape[3] % div != 0 || x.shape[2] == 0 || x.shape[3] == 0 {
            return Err(format!("the latent side must be a multiple of {div}, got {}x{}", x.shape[2], x.shape[3]));
        }
        if ctx.shape.len() != 3 || ctx.shape[0] != 1 || ctx.shape[2] != c.cross_dim {
            return Err(format!("the text context must be [1,tokens,{}], got {:?}", c.cross_dim, ctx.shape));
        }
        let total = self.plan.blocks.max(1);
        let mut done = 0usize;
        let mut tick = |name: &str| -> Result<(), String> {
            let _ = name;
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            done += 1;
            progress(done as f32 / total as f32);
            Ok(())
        };
        // time embedding
        let mut sin = Tensor::new(vec![1, c.block_out[0]], Self::timestep_embedding(timestep, c.block_out[0]))?;
        let mut late: Option<Tensor> = None;
        if let Some(v) = cond {
            let cp = self.lin(&Tensor::new(vec![1, v.len()], v.to_vec())?, "time_embedding.cond_proj", false)?;
            if super::lcm::plant(5) {
                late = Some(cp); // planted: added after linear_1 instead of before it
            } else {
                for (a, b) in sin.data.iter_mut().zip(&cp.data) {
                    *a += *b;
                }
            }
        }
        let mut te = self.lin(&sin, "time_embedding.linear_1", true)?;
        if let Some(l) = &late {
            for (a, b) in te.data.iter_mut().zip(&l.data) {
                *a += *b;
            }
        }
        ops::silu_inplace(&mut te);
        let te = self.lin(&te, "time_embedding.linear_2", true)?;
        let mut temb = te;
        // SDXL: the added embedding joins the time embedding here (`emb = emb + aug_emb`), before the SiLU every resnet applies
        let aug = match (&c.add_embed, added) {
            (Some(ae), Some(a)) => Some(self.aug_embedding(ae, a)?),
            _ => None,
        };
        let aug_after_silu = aug.is_some() && super::sdxl::plant(4);
        if let Some(g) = &aug {
            if !super::sdxl::plant(1) && !aug_after_silu {
                for (p, q) in temb.data.iter_mut().zip(&g.data) {
                    *p += *q;
                }
            }
        }
        silu_vec(&mut temb.data); // every resnet applies silu to the embedding first
        if let (true, Some(g)) = (aug_after_silu, &aug) {
            for (p, q) in temb.data.iter_mut().zip(&g.data) {
                *p += *q; // planted: added after the SiLU
            }
        }
        debug_assert_eq!(temb.data.len(), self.temb_dim);

        let mut h = self.conv(x, "conv_in", 1, 1)?;
        tick("conv_in")?;
        let mut skips: Vec<Tensor> = vec![h.clone()];
        for l in &self.plan.down {
            for (j, r) in l.res.iter().enumerate() {
                h = self.resnet(&h, r, &temb)?;
                tick("resnet")?;
                if let Some(a) = &l.attn[j] {
                    h = self.transformer(&h, a, ctx)?;
                    tick("transformer")?;
                }
                skips.push(h.clone());
            }
            if let Some((p, _)) = &l.down {
                h = self.conv(&h, p, 2, 1)?;
                tick("downsample")?;
                skips.push(h.clone());
            }
        }
        if let Some((a, m, b)) = &self.plan.mid {
            h = self.resnet(&h, a, &temb)?;
            tick("mid resnet")?;
            h = self.transformer(&h, m, ctx)?;
            tick("mid transformer")?;
            h = self.resnet(&h, b, &temb)?;
            tick("mid resnet")?;
        }
        for l in &self.plan.up {
            let mut prev: Option<Tensor> = None;
            for (j, r) in l.res.iter().enumerate() {
                let mut s = skips.pop().ok_or("the skip stack ran out")?;
                if plant(30) && j == 1 {
                    if let Some(p) = &prev {
                        if p.shape == s.shape {
                            s = p.clone();
                        }
                    }
                }
                prev = Some(s.clone());
                let cat = ops::concat_channels(&h, &s)?;
                drop(s);
                h = self.resnet(&cat, r, &temb)?;
                drop(cat);
                tick("up resnet")?;
                if let Some(a) = &l.attn[j] {
                    h = self.transformer(&h, a, ctx)?;
                    tick("up transformer")?;
                }
            }
            if let Some((p, _)) = &l.up {
                let u = ops::upsample_nearest_2x(&h)?;
                h = self.conv(&u, p, 1, 1)?;
                tick("upsample")?;
            }
        }
        self.gn(&mut h, "conv_norm_out", c.groups, c.eps, true)?;
        let out = self.conv(&h, "conv_out", 1, 1)?;
        tick("conv_out")?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "unet_tests.rs"]
pub(crate) mod tests;
