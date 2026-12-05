//! llama.cpp options for models that do not fit in the video memory (D140): where the experts of a mixture-of-experts model
//! live (`--cpu-moe`, `--n-cpu-moe`, `--override-tensor`), the KV cache type (`-ctk`, `-ctv`), flash attention (`-fa`) and the
//! load mode (`-lm`). Only the llama.cpp engine uses them; the own engine ignores them.
//!
//! The values come from the web page, so they are validated strictly and become llama-server ARGUMENTS (an argument vector,
//! never a shell line): an override pattern is ONE argument, made of a short whitelist of characters.
//!
//! Checked against `llama-server --help` of build 12606 (the package on disk): `-ot`/`--override-tensor`, `-cmoe`/`--cpu-moe`,
//! `-ncmoe`/`--n-cpu-moe`, `-ctk`/`-ctv`, `-fa on|off|auto` and `-lm auto|none|mmap|mlock|mmap+mlock|dio` exist. `--no-mmap` and
//! `--mlock` do NOT exist as separate options in that build: `-lm` replaced them.

use serde::{Deserialize, Serialize};

/// KV cache types that build accepts for `-ctk`/`-ctv` (the `--help` list).
pub const CACHE_TYPES: [&str; 10] = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"];
/// `-lm` values of that build.
pub const LOAD_MODES: [&str; 6] = ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"];
/// Largest layer count accepted for `--n-cpu-moe` (no model has this many layers).
pub const MAX_MOE_LAYERS: u32 = 999;
const MAX_OVERRIDE_LEN: usize = 512;
const MAX_OVERRIDE_ENTRIES: usize = 32;

/// The options of the settings page. Every value is a choice from a list or a bounded text; the defaults pass nothing to
/// llama-server (its own defaults apply).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LlamaOpts {
    /// Experts of a mixture-of-experts model in RAM: "off" (nothing), "all" (`--cpu-moe`) or "layers" (`--n-cpu-moe N`).
    pub moe: String,
    /// N of `--n-cpu-moe` (the experts of the first N layers stay in RAM); used when `moe` is "layers", 0 passes nothing.
    pub n_cpu_moe: u32,
    /// `--override-tensor`: `pattern=buffer,pattern=buffer` ("" = nothing). For people who know the tensor names.
    pub override_tensor: String,
    /// `-ctk`: "default" (nothing) or one of [`CACHE_TYPES`].
    pub cache_type_k: String,
    /// `-ctv`: like `cache_type_k`. A quantized V cache needs flash attention.
    pub cache_type_v: String,
    /// `-fa`: "auto" (nothing: llama.cpp decides), "on" or "off".
    pub flash_attn: String,
    /// `-lm`: "auto" (nothing) or one of [`LOAD_MODES`].
    pub load_mode: String,
}

impl Default for LlamaOpts {
    fn default() -> Self {
        Self {
            moe: "off".into(),
            n_cpu_moe: 0,
            override_tensor: String::new(),
            cache_type_k: "default".into(),
            cache_type_v: "default".into(),
            flash_attn: "auto".into(),
            load_mode: "auto".into(),
        }
    }
}


/// Is the KV cache type one that needs flash attention for the V cache (every one but f32, f16 and bf16)?
fn quantized(t: &str) -> bool {
    !matches!(t, "default" | "f32" | "f16" | "bf16")
}

/// One `pattern=buffer` entry of `--override-tensor`.
fn valid_override_entry(e: &str) -> bool {
    let Some((pat, buf)) = e.rsplit_once('=') else { return false };
    let mut chars = buf.chars();
    let buf_ok = chars.next().is_some_and(|c| c.is_ascii_alphabetic()) && buf.len() <= 32 && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !buf_ok || pat.is_empty() || pat.len() > 200 || pat.starts_with('-') {
        return false;
    }
    // a regular expression written with plain characters only: no spaces, quotes, `=`, `,`, `;`, `&`, `%`, `<`, `>`, `#` ...
    let mut stack: Vec<char> = Vec::new();
    let mut it = pat.chars();
    while let Some(c) = it.next() {
        match c {
            '\\' => {
                // an escape needs a character after it, and that one is plain too
                match it.next() {
                    Some(n) if n.is_ascii_alphanumeric() || ".*+?()[]{}|^$\\:-_".contains(n) => {}
                    _ => return false,
                }
            }
            '(' | '[' | '{' => stack.push(c),
            ')' | ']' | '}' => {
                let open = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.pop() != Some(open) {
                    return false;
                }
            }
            c if c.is_ascii_alphanumeric() || ".*+?|^$:-_".contains(c) => {}
            _ => return false,
        }
    }
    stack.is_empty()
}

/// The text of `--override-tensor` is valid when it is up to 512 characters of at most 32 valid `pattern=buffer` entries.
pub fn valid_override(s: &str) -> bool {
    !s.is_empty() && s.len() <= MAX_OVERRIDE_LEN && s.split(',').count() <= MAX_OVERRIDE_ENTRIES && s.split(',').all(valid_override_entry)
}

impl LlamaOpts {
    /// Normalizes (trim, lower case) and checks every field; an unknown value is an error, not a silent default, so a typo does
    /// not become a setting the person did not choose.
    pub fn sanitize(mut self) -> Result<Self, String> {
        let norm = |s: &str| s.trim().to_ascii_lowercase();
        self.moe = norm(&self.moe);
        if !["off", "all", "layers"].contains(&self.moe.as_str()) {
            return Err(crate::errcode::coded("err_llama_moe", &[], "Invalid setting for the experts of a mixture-of-experts model."));
        }
        if self.n_cpu_moe > MAX_MOE_LAYERS {
            return Err(crate::errcode::coded("err_llama_moe", &[], "Invalid setting for the experts of a mixture-of-experts model."));
        }
        self.override_tensor = self.override_tensor.trim().to_string();
        if !self.override_tensor.is_empty() && !valid_override(&self.override_tensor) {
            return Err(crate::errcode::coded("err_llama_override", &[], "Invalid tensor override: use pattern=buffer pairs separated by commas (for example \\.ffn_.*_exps\\.=CPU), with letters, digits and . * + ? ( ) [ ] { } | ^ $ \\ : - _ only."));
        }
        self.cache_type_k = norm(&self.cache_type_k);
        self.cache_type_v = norm(&self.cache_type_v);
        for t in [&self.cache_type_k, &self.cache_type_v] {
            if t != "default" && !CACHE_TYPES.contains(&t.as_str()) {
                return Err(crate::errcode::coded("err_llama_cache", &[], "Invalid KV cache type."));
            }
        }
        self.flash_attn = norm(&self.flash_attn);
        if !["auto", "on", "off"].contains(&self.flash_attn.as_str()) {
            return Err(crate::errcode::coded("err_llama_fa", &[], "Invalid flash attention setting (use auto, on or off)."));
        }
        self.load_mode = norm(&self.load_mode);
        if !LOAD_MODES.contains(&self.load_mode.as_str()) {
            return Err(crate::errcode::coded("err_llama_load", &[], "Invalid load mode."));
        }
        // llama.cpp refuses to start with a quantized V cache and flash attention off: say it here, before a failed start
        if quantized(&self.cache_type_v) && self.flash_attn == "off" {
            return Err(crate::errcode::coded("err_llama_vcache_fa", &[], "A quantized V cache needs flash attention: set flash attention to auto or on, or use f16 for the V cache."));
        }
        Ok(self)
    }

    /// The llama-server arguments, in a fixed order. Only what differs from llama-server's own defaults is passed.
    pub fn args(&self) -> Vec<std::ffi::OsString> {
        let mut a: Vec<std::ffi::OsString> = Vec::new();
        match self.moe.as_str() {
            "all" => a.push("--cpu-moe".into()),
            "layers" if self.n_cpu_moe > 0 => a.extend(["--n-cpu-moe".into(), self.n_cpu_moe.to_string().into()]),
            _ => {}
        }
        if !self.override_tensor.is_empty() {
            a.extend(["--override-tensor".into(), self.override_tensor.clone().into()]); // ONE argument
        }
        if self.cache_type_k != "default" {
            a.extend(["-ctk".into(), self.cache_type_k.clone().into()]);
        }
        if self.cache_type_v != "default" {
            a.extend(["-ctv".into(), self.cache_type_v.clone().into()]);
        }
        if self.flash_attn != "auto" {
            a.extend(["-fa".into(), self.flash_attn.clone().into()]);
        }
        if self.load_mode != "auto" {
            a.extend(["-lm".into(), self.load_mode.clone().into()]);
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strs(v: Vec<std::ffi::OsString>) -> Vec<String> {
        v.into_iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }
    fn code(e: String) -> String {
        crate::errcode::parse(&e).map(|(c, _, _)| c).unwrap_or(e)
    }
    fn with(f: impl FnOnce(&mut LlamaOpts)) -> LlamaOpts {
        let mut o = LlamaOpts::default();
        f(&mut o);
        o
    }

    #[test]
    fn defaults_pass_nothing() {
        assert!(LlamaOpts::default().sanitize().unwrap().args().is_empty());
    }

    #[test]
    fn each_option_becomes_its_own_arguments() {
        let o = with(|o| {
            o.moe = "layers".into();
            o.n_cpu_moe = 12;
            o.override_tensor = r"blk\.(1[0-9]|2[0-9])\.ffn_.*_exps\.=CPU,output\.=CUDA0".into();
            o.cache_type_k = "q8_0".into();
            o.cache_type_v = "q8_0".into();
            o.flash_attn = "on".into();
            o.load_mode = "mmap+mlock".into();
        })
        .sanitize()
        .unwrap();
        assert_eq!(
            strs(o.args()),
            ["--n-cpu-moe", "12", "--override-tensor", r"blk\.(1[0-9]|2[0-9])\.ffn_.*_exps\.=CPU,output\.=CUDA0", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-lm", "mmap+mlock"]
        );
        assert_eq!(strs(with(|o| o.moe = "all".into()).args()), ["--cpu-moe"]);
        // "layers" with 0 passes nothing; "all" ignores N
        assert!(with(|o| o.moe = "layers".into()).args().is_empty());
        assert_eq!(strs(with(|o| { o.moe = "all".into(); o.n_cpu_moe = 5; }).args()), ["--cpu-moe"]);
        assert_eq!(strs(with(|o| o.flash_attn = "off".into()).args()), ["-fa", "off"]);
        // an override with spaces in it would still be ONE argument (the value is not split anywhere)
        assert_eq!(o.args().iter().filter(|a| a.to_string_lossy().contains("ffn_")).count(), 1);
    }

    #[test]
    fn input_is_normalized_and_checked_strictly() {
        let ok = with(|o| { o.moe = " ALL ".into(); o.cache_type_k = "Q4_0".into(); o.load_mode = "MMAP".into(); o.flash_attn = "On".into(); }).sanitize().unwrap();
        assert_eq!((ok.moe.as_str(), ok.cache_type_k.as_str(), ok.load_mode.as_str(), ok.flash_attn.as_str()), ("all", "q4_0", "mmap", "on"));
        let c = |f: fn(&mut LlamaOpts)| code(with(f).sanitize().unwrap_err());
        assert_eq!(c(|o| o.moe = "most".into()), "err_llama_moe");
        assert_eq!(c(|o| o.n_cpu_moe = 1000), "err_llama_moe");
        assert_eq!(c(|o| o.cache_type_k = "q9_9".into()), "err_llama_cache");
        assert_eq!(c(|o| o.cache_type_v = "f16 -c 1".into()), "err_llama_cache");
        assert_eq!(c(|o| o.flash_attn = "yes".into()), "err_llama_fa");
        assert_eq!(c(|o| o.load_mode = "no-mmap".into()), "err_llama_load");
        assert_eq!(c(|o| o.load_mode = "mlock --host 0.0.0.0".into()), "err_llama_load");
        // quantized V cache without flash attention is refused; with auto/on or an unquantized type it is fine
        assert_eq!(c(|o| { o.cache_type_v = "q8_0".into(); o.flash_attn = "off".into(); }), "err_llama_vcache_fa");
        assert!(with(|o| { o.cache_type_v = "q8_0".into(); o.flash_attn = "on".into(); }).sanitize().is_ok());
        assert!(with(|o| { o.cache_type_v = "f16".into(); o.flash_attn = "off".into(); }).sanitize().is_ok());
        assert!(with(|o| { o.cache_type_k = "q4_0".into(); o.flash_attn = "off".into(); }).sanitize().is_ok(), "only the V cache needs it");
    }

    #[test]
    fn override_patterns_are_whitelisted() {
        for ok in [r"\.ffn_.*_exps\.=CPU", r"blk\.(1[0-9]|2[0-9])\.ffn_.*_exps\.=CPU,output\.=CUDA0", "exps=Vulkan0", r"blk\.[0-3]\.=CPU_Host"] {
            assert!(valid_override(ok), "{ok}");
        }
        for bad in [
            "", "=CPU", "exps=", "exps", "exps=CP U", "exps=CPU;rm -rf /", "a b=CPU", "exps=CPU&calc", "\"exps\"=CPU", "'x'=CPU", "x=CPU,", ",x=CPU",
            "-x=CPU", "(exps=CPU", "exps)=CPU", "[a=CPU", "a{=CPU", "a\\=CPU", "a`id`=CPU", "a%b=CPU", "a<b=CPU", "a\nb=CPU", "a=CPU\n", "x=9PU", "x=CPU-1", "é=CPU",
            "a=b=c d", "a\\ b=CPU", "a\\\"=CPU",
        ] {
            assert!(!valid_override(bad), "{bad:?}");
        }
        assert!(!valid_override(&format!("{}=CPU", "a".repeat(201))), "pattern too long");
        assert!(!valid_override(&vec!["a=CPU"; 33].join(",")), "too many entries");
        assert!(valid_override(&vec!["a=CPU"; 32].join(",")));
        assert!(!valid_override(&format!("{}=CPU", "a".repeat(600))));
        let e = with(|o| o.override_tensor = "x y=CPU".into()).sanitize().unwrap_err();
        assert_eq!(code(e), "err_llama_override");
    }

    #[test]
    fn json_without_the_field_keeps_the_defaults() {
        let o: LlamaOpts = serde_json::from_str(r#"{"moe":"all"}"#).unwrap();
        assert_eq!((o.moe.as_str(), o.flash_attn.as_str(), o.cache_type_k.as_str()), ("all", "auto", "default"));
        let s: crate::config::Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(s.llama_opts, LlamaOpts::default());
    }
}
