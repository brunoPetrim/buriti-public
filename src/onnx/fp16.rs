//! float16 computation by promotion (a41, Canora). The interpreter has no float16 kernels: before an operator that computes on floats
//! runs, its float16 inputs are widened to float32 (exact), the operator runs in float32, and its float outputs are rounded back to
//! float16 (round to nearest even, overflow to infinity, NaN kept), so a float16 graph rounds once per operator, like an engine that
//! computes each float16 operator in float32 internally.
//!
//! The weights of a float16 model (443 initializers, 162 MB for Canora) are widened ONCE: `F32Cache` keeps the float32 view of an
//! initializer the first time an operator needs it, up to a limit of bytes; past the limit an initializer is widened again on each use
//! (slower, never wrong).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::a41_canora_plant;
use super::ops_nn::{f16_bits_to_f32, f32_to_f16_bits};
use super::tensor::{check_bytes, R};
use super::types::{Tensor, TensorData};

/// The most float32 bytes the cache of widened weights may hold (1 GiB).
pub(crate) const MAX_CACHE_BYTES: usize = 1 << 30;

/// Widens a float16 tensor to float32 (any other tensor is returned as a copy).
pub(crate) fn promote(t: &Tensor) -> R<Tensor> {
    match &t.data {
        TensorData::F16(v) => {
            check_bytes(v.len(), 4)?;
            Ok(Tensor { shape: t.shape.clone(), data: TensorData::F32(v.iter().map(|&h| f16_bits_to_f32(h)).collect()) })
        }
        _ => Ok(t.clone()),
    }
}

/// Rounds a float32 tensor to float16 (any other tensor is returned as it is).
pub(crate) fn demote(t: Tensor) -> Tensor {
    if a41_canora_plant(1) {
        // the planted defect: the outputs of a float16 operator stay float32
        return t;
    }
    let Tensor { shape, data } = t;
    match data {
        TensorData::F32(v) => Tensor { shape, data: TensorData::F16(v.iter().map(|&x| f32_to_f16_bits(x)).collect()) },
        other => Tensor { shape, data: other },
    }
}

/// The float32 views of the float16 initializers, made on first use.
pub(crate) struct F32Cache {
    inner: Mutex<(HashMap<String, Arc<Tensor>>, usize)>,
    conversions: AtomicUsize,
}

impl F32Cache {
    pub(crate) fn new() -> F32Cache {
        F32Cache { inner: Mutex::new((HashMap::new(), 0)), conversions: AtomicUsize::new(0) }
    }

    /// The float32 view of the initializer `name` (`t` is its float16 value).
    pub(crate) fn get(&self, name: &str, t: &Tensor) -> R<Arc<Tensor>> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let key = if a41_canora_plant(2) { "" } else { name };
        if let Some(a) = g.0.get(key) {
            return Ok(a.clone());
        }
        let wide = Arc::new(promote(t)?);
        self.conversions.fetch_add(1, Ordering::Relaxed);
        let bytes = t.numel().saturating_mul(4);
        if g.1.saturating_add(bytes) <= MAX_CACHE_BYTES {
            g.1 += bytes;
            g.0.insert(key.to_string(), wide.clone());
        }
        Ok(wide)
    }

    /// How many widenings were done so far (tests: a second run of the same graph must add none).
    #[cfg(test)]
    pub(crate) fn conversions(&self) -> usize {
        self.conversions.load(Ordering::Relaxed)
    }

    /// How many initializers are held widened.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).0.len()
    }
}
