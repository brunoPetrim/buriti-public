//! Round a39 security fixes of the model reader (NOTHING HERE WAS RUN when it was written: the lead compiles once).
//!
//! PARSE-03: GGUF metadata arrays are bounded by the file (an array cannot claim more elements than the rest of the file can hold) and by a
//! total element budget. PARSE-04: the width of `wk`, `wv` and `w_up` is checked at load.
//! Planted defects (`BURITI_PLANT_A39_PARSE=<n>`, read once per process by `crate::fsafe::a39_plant`):
//!   30 the array claim is not compared with the rest of the file   31 the total element budget is off   32 the new layer width checks are off

use super::gguf::parse_header;
use super::model::golden_tests::{write_model, Gt};
use super::model::lora_tests::base_weights;
use super::Model;

/// A fresh temporary path for a model file (the shared helper of the other tests is private to the model module).
fn tmp_path(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    std::env::temp_dir().join(format!("buriti-{tag}-{}-{nanos}.gguf", std::process::id()))
}

/// A GGUF v3 header with ONE metadata entry that is an array: `n_claimed` elements of the type `et`, followed by `payload` bytes.
fn header_with_array(et: u32, n_claimed: u64, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes()); // tensors
    b.extend(1u64.to_le_bytes()); // metadata entries
    b.extend(3u64.to_le_bytes());
    b.extend(b"arr");
    b.extend(9u32.to_le_bytes());
    b.extend(et.to_le_bytes());
    b.extend(n_claimed.to_le_bytes());
    b.extend(payload);
    b
}

/// Like `header_with_array` with two entries that are `u8` arrays of `n` elements each (the payload is `2 * n` zero bytes).
fn header_with_two_arrays(n: usize) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    for key in ["a1", "a2"] {
        b.extend(2u64.to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // element type u8
        b.extend((n as u64).to_le_bytes());
        b.resize(b.len() + n, 0);
    }
    b
}

fn header_error(b: &[u8]) -> String {
    match parse_header(b) {
        Ok(_) => panic!("the header should have been refused"),
        Err(e) => e,
    }
}

// PARSE-03, planted defect 30: `BURITI_PLANT_A39_PARSE=30`.
#[test]
fn a39_an_array_cannot_claim_more_elements_than_the_file_holds() {
    // 40 million u8 elements (under the 50 million cap of one array) with 10 bytes after the header: refused for the claim, before any allocation
    let e = header_error(&header_with_array(0, 40_000_000, &[1u8; 10]));
    assert!(e.contains("larger than the file"), "{e}");
    // string elements need at least 8 bytes each (the length field)
    let e = header_error(&header_with_array(8, 1_000_000, &[0u8; 64]));
    assert!(e.contains("larger than the file"), "{e}");
    // u64 elements take 8 bytes each: 100 elements claimed, 99 present
    let e = header_error(&header_with_array(10, 100, &[0u8; 99 * 8]));
    assert!(e.contains("larger than the file"), "{e}");
    // an absurd count is an error too (the old cap), without a big allocation
    let _ = header_error(&header_with_array(0, 1u64 << 40, &[1u8; 10]));
    // a valid array still reads: 3 u32 elements, then nothing else
    let mut ok = Vec::new();
    for v in [7u32, 8, 9] {
        ok.extend(v.to_le_bytes());
    }
    let h = parse_header(&header_with_array(4, 3, &ok)).unwrap_or_else(|e| panic!("a valid array was refused: {e}"));
    let a = h.meta["arr"].as_arr().expect("an array");
    assert_eq!(a.len(), 3);
    assert_eq!(a[2].as_u64(), Some(9));
    // an empty array of an unknown element type stays valid (it always was)
    assert!(parse_header(&header_with_array(99, 0, &[])).is_ok());
}

// PARSE-03, planted defect 31: `BURITI_PLANT_A39_PARSE=31` (the total budget is off, so 5 million elements are all built).
#[test]
fn a39_all_metadata_arrays_together_have_an_element_budget() {
    let each = (super::gguf::MAX_META_ELEMS as usize) / 2 + 1; // two arrays, together just over the budget, each far under the cap of one
    let e = header_error(&header_with_two_arrays(each));
    assert!(e.contains("too many elements"), "{e}");
    // two arrays under the budget are fine
    let h = parse_header(&header_with_two_arrays(1000)).expect("two small arrays");
    assert_eq!(h.meta["a1"].as_arr().map(<[_]>::len), Some(1000));
}

/// A long numeric array keeps the size it has in the file (`BURITI_PLANT_A63_SEC=8`: every element is a `Value` again); its readers get the
/// same numbers as from a short one.
#[test]
fn a63_long_number_arrays_are_kept_compact() {
    use super::gguf::{Value, COMPACT_FROM};
    let n = COMPACT_FROM;
    let mut f32s = Vec::new();
    let mut i32s = Vec::new();
    let mut u8s = Vec::new();
    for i in 0..n {
        f32s.extend((i as f32 * -0.5).to_le_bytes());
        i32s.extend((i as i32 - 7).to_le_bytes());
        u8s.push((i % 251) as u8);
    }
    let read = |et: u32, count: usize, raw: &[u8]| parse_header(&header_with_array(et, count as u64, raw)).unwrap().meta.remove("arr").unwrap();
    let f = read(6, n, &f32s);
    assert!(matches!(&f, Value::N(a) if a.len() == n), "kept as bytes: {f:?}");
    assert_eq!(f.map_arr(|v| v.as_f64().unwrap() as f32).unwrap(), (0..n).map(|i| i as f32 * -0.5).collect::<Vec<_>>());
    assert_eq!(read(5, n, &i32s).map_arr(|v| v.as_u64()).unwrap()[6..9], [None, Some(0), Some(1)]);
    assert_eq!(read(0, n, &u8s).map_arr(|v| v.as_u64().unwrap() as u8).unwrap(), u8s);
    // a short array is a list of values, as its readers expect, and gives the same through `map_arr`
    let s = read(6, n - 1, &f32s[..4 * (n - 1)]);
    assert_eq!(s.as_arr().map(<[_]>::len), Some(n - 1));
    assert_eq!(s.map_arr(|v| v.as_f64()).unwrap().len(), n - 1);
    assert!(Value::U(1).map_arr(|v| v.as_u64()).is_none());
    // what comes after a long array is still read from the right place
    let h = parse_header(&header_with_two_arrays(n)).unwrap();
    assert!(h.meta.contains_key("a1") && h.meta.contains_key("a2"));
}

/// SUP-17 (`BURITI_PLANT_A63_SEC=18`): a tensor whose size does not fit in the address space is refused when the header is read.
#[test]
fn a63_a_tensor_of_an_impossible_size_is_refused() {
    let header = |dims: &[u64], off: u64| {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(b"t");
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        b
    };
    assert!(parse_header(&header(&[1 << 20, 1 << 12], 0)).is_ok(), "a big but possible tensor");
    for (dims, off) in [(vec![1u64 << 33, 1 << 33], 0u64), (vec![u64::MAX], 0), (vec![1 << 62], 0), (vec![4], u64::MAX - 7)] {
        let e = header_error(&header(&dims, off));
        assert!(e.contains("impossible size"), "{e}");
    }
}

// PARSE-04, planted defect 32: `BURITI_PLANT_A39_PARSE=32`.
#[test]
fn a39_a_layer_matrix_with_the_wrong_input_width_is_a_load_error() {
    let load = |tweak: &str| -> Option<String> {
        let mut w = base_weights("llama", 0x1234_5678);
        for t in w.iter_mut() {
            if !tweak.is_empty() && t.0 == tweak {
                // the same rows with twice the columns: the file still holds every byte the header claims
                let again = t.3.clone();
                t.3.extend(again);
                t.2 *= 2;
            }
        }
        let path = tmp_path("a39-shape");
        write_model(&w, Gt::F32, false, "llama", &path);
        let r = Model::load_with(&path, false).err();
        std::fs::remove_file(&path).ok();
        r
    };
    assert_eq!(load(""), None, "the untouched model must load");
    for name in ["blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.ffn_up.weight"] {
        let e = load(name).unwrap_or_else(|| panic!("{name} with a wrong width was accepted"));
        assert!(e.contains("unexpected tensor shapes in layer 0"), "{name}: {e}");
    }
}
