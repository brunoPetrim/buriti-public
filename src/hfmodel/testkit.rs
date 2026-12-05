//! Shared test helpers of `hfmodel` (owner: S0, frozen; extend only through a new file of your own task).

use std::path::PathBuf;

/// A temporary directory removed on drop.
pub struct TmpDir {
    pub path: PathBuf,
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).ok();
    }
}

pub fn tmp_dir(tag: &str) -> TmpDir {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("buriti-hf-{}-{n}-{tag}", std::process::id()));
    std::fs::remove_dir_all(&path).ok();
    std::fs::create_dir_all(&path).unwrap();
    TmpDir { path }
}

/// Writes `text` to `dir/name` (creating parent folders).
pub fn write_text(dir: &std::path::Path, name: &str, text: &str) {
    let p = dir.join(name);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(p, text).unwrap();
}

/// Deterministic values in `[-amp, amp]` (same LCG as the GGUF tests).
pub fn rand_f32(seed: u64, n: usize, amp: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0) * amp
        })
        .collect()
}

/// bf16 bytes (round to nearest even) of `vals`, little endian.
pub fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| (((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16).to_le_bytes()).collect()
}

/// f16 bytes of `vals`, little endian.
pub fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| crate::native::f16::f32_to_f16(*v).to_le_bytes()).collect()
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Panics with a clear message: a test helper whose task has not been delivered yet (skeleton only; no test uses them).
pub fn not_yet(what: &str) -> ! {
    panic!("test helper not written yet: {what} (see docs/MLX-CONTRACTS.md)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_round_trip() {
        let d = tmp_dir("kit");
        write_text(&d.path, "a/b.txt", "x");
        assert!(d.path.join("a/b.txt").is_file());
        let p = d.path.clone();
        drop(d);
        assert!(!p.exists());
        assert_eq!(bf16_bytes(&[1.0]), vec![0x80, 0x3f]);
        assert_eq!(f16_bytes(&[1.0]), vec![0x00, 0x3c]);
        assert_eq!(rand_f32(1, 4, 2.0), rand_f32(1, 4, 2.0));
    }
}
