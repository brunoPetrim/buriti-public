//! Tests of the split-GGUF reader (`gguf_split.rs`, `splitmap.rs`): a writer that cuts a GGUF file into shards in the llama.cpp
//! layout (our own code: `gguf-split` is third-party and is never run), then every claim of the reader against it.

use std::path::{Path, PathBuf};

use super::gguf::{Gguf, Value};
use super::gguf_split::{assemble, ShardHead};
use crate::errcode::parse;
use crate::hfmodel::testkit_model::{run, same_model_as_gguf, spec_llama, spec_qwen2, TinySpec};
use crate::quantize::header::{build, scan, OutTensor};
use crate::split::shard_name;

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// One metadata entry as `gguf-split` writes the split keys: `no`/`count` are u16 (type 2), `tensors.count` is i32 (type 5).
fn kv_u16(key: &str, v: u16) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, key);
    e.extend(2u32.to_le_bytes());
    e.extend(v.to_le_bytes());
    e
}
fn kv_i32(key: &str, v: i32) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, key);
    e.extend(5u32.to_le_bytes());
    e.extend(v.to_le_bytes());
    e
}

/// The three split keys of one shard; a test changes them to plant a fault.
#[derive(Clone, Copy)]
pub(super) struct Keys {
    pub no: u16,
    pub count: u16,
    pub tensors: i32,
}

pub(super) fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-gsplit-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Cuts the GGUF file `src` into `n` shards named `<prefix>-0000i-of-0000n.gguf` in `dir`. `assign(i, name)` lists the shards that
/// get tensor number `i` (in the order of the source file; more than one entry duplicates it, an empty list drops it). The first
/// shard carries all the metadata, the others only the split keys (and `general.alignment` when it is not 32), like the real ones.
/// `keys(shard, honest)` may alter what a shard says about itself.
pub(super) fn cut(src: &Path, dir: &Path, prefix: &str, n: usize, assign: &dyn Fn(usize, &str) -> Vec<usize>, keys: &dyn Fn(usize, Keys) -> Keys) -> Vec<PathBuf> {
    let bytes = std::fs::read(src).unwrap();
    let g = Gguf::open(src).unwrap();
    let align = g.meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32).max(1) as usize;
    let h = scan(&bytes, align).unwrap();
    // tensors in file order with the exact length they occupy (up to the next tensor, or the end of the file)
    let mut order: Vec<usize> = (0..h.tensors.len()).collect();
    order.sort_by_key(|&i| h.tensors[i].offset);
    let end_of = |k: usize| if k + 1 < order.len() { h.tensors[order[k + 1]].offset } else { (bytes.len() - h.data_start) as u64 };
    let mut per: Vec<Vec<usize>> = vec![Vec::new(); n]; // shard -> positions in `order`
    for (k, &ti) in order.iter().enumerate() {
        for s in assign(k, &h.tensors[ti].name) {
            per[s].push(k);
        }
    }
    let total: usize = per.iter().map(Vec::len).sum();
    let mut out = Vec::new();
    for (s, list) in per.iter().enumerate() {
        let honest = Keys { no: s as u16, count: n as u16, tensors: total as i32 };
        let k = keys(s, honest);
        let mut kvs: Vec<Vec<u8>> = Vec::new();
        if s == 0 {
            kvs.extend(h.kvs.iter().map(|kv| bytes[kv.start..kv.end].to_vec()));
        } else if align != 32 {
            kvs.push(crate::quantize::header::kv_u32("general.alignment", align as u32));
        }
        kvs.push(kv_u16("split.no", k.no));
        kvs.push(kv_u16("split.count", k.count));
        kvs.push(kv_i32("split.tensors.count", k.tensors));
        let mut offs = Vec::new();
        let mut data = Vec::new();
        for &pos in list {
            let t = &h.tensors[order[pos]];
            offs.push(data.len() as u64);
            let (a, b) = (h.data_start + t.offset as usize, h.data_start + end_of(pos) as usize);
            data.extend_from_slice(&bytes[a..b]);
            data.resize(data.len().div_ceil(align) * align, 0);
        }
        let infos: Vec<OutTensor> = list.iter().zip(&offs).map(|(&pos, &o)| {
            let t = &h.tensors[order[pos]];
            OutTensor { name: &t.name, dims: &t.dims, ty: t.ty, offset: o }
        }).collect();
        let mut file = build(h.version, &kvs, &infos, align);
        file.extend(data);
        let p = dir.join(shard_name(prefix, s as u32 + 1, n as u32));
        std::fs::write(&p, file).unwrap();
        out.push(p);
    }
    out
}

fn honest(_s: usize, k: Keys) -> Keys {
    k
}

fn single(spec: &TinySpec, seed: u64, ty: u32, dir: &Path) -> PathBuf {
    let p = dir.join("single.gguf");
    same_model_as_gguf(spec, seed, ty, &p);
    p
}

fn err_of(r: Result<Gguf, String>) -> (String, Vec<String>) {
    let e = r.err().expect("expected an error");
    let (c, a, _) = parse(&e).unwrap_or_else(|| (format!("(uncoded) {e}"), vec![], String::new()));
    (c, a)
}

/// `n` tensors cut into the plan: first shard gets `plan[0]` tensors, the second `plan[1]`, ...; the rest to the last shard.
fn by_counts(plan: &'static [usize]) -> impl Fn(usize, &str) -> Vec<usize> {
    move |i, _| {
        let mut acc = 0;
        for (s, c) in plan.iter().enumerate() {
            acc += c;
            if i < acc {
                return vec![s];
            }
        }
        vec![plan.len()]
    }
}

fn tensor_len(g: &Gguf, name: &str) -> usize {
    let t = &g.tensors[name];
    let (be, bb) = Gguf::dtype_of(t).unwrap().block();
    t.dims[0] / be * bb * t.dims[1..].iter().product::<usize>()
}

fn same_tensors(a: &Gguf, b: &Gguf) {
    assert_eq!(a.tensors.len(), b.tensors.len());
    for (name, ta) in &a.tensors {
        let tb = &b.tensors[name];
        assert_eq!((&ta.dims, ta.ggml_type), (&tb.dims, tb.ggml_type), "{name}");
        let n = tensor_len(a, name);
        assert!(a.mmap[ta.offset..ta.offset + n] == b.mmap[tb.offset..tb.offset + n], "{name}: bytes differ");
    }
}

fn greedy(m: &super::model::Model, n: usize) -> Vec<u32> {
    let toks = run::prompt();
    let mut s = m.new_session(128);
    m.forward_batch(&mut s, &toks, 0, true);
    let mut out = Vec::new();
    let mut pos = toks.len();
    for _ in 0..n {
        let t = s.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(&a.0))).unwrap().0 as u32;
        out.push(t);
        m.forward(&mut s, t, pos, true);
        pos += 1;
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------

#[test]
fn the_split_model_reads_as_one_with_equal_tensors_and_the_same_forward_pass() {
    for (spec, ty, shards) in [(spec_llama(), 1u32, 3usize), (spec_qwen2(), 0, 4), (spec_llama(), 3, 2)] {
        let d = tmp("equal");
        let one = single(&spec, 7, ty, &d);
        let n = Gguf::open(&one).unwrap().tensors.len();
        // a plan with a metadata-only first shard (like the real Laguna and Qwen3.8), the cut in the middle of a layer, a shard with ONE tensor
        let plan: &'static [usize] = match shards {
            3 => &[0, 7],
            4 => &[0, 1, 11],
            _ => &[5],
        };
        assert!(n > plan.iter().sum::<usize>() + 1, "{n}");
        let files = cut(&one, &d, "m", shards, &by_counts(plan), &honest);
        let (g1, gs) = (Gguf::open(&one).unwrap(), Gguf::open(&files[0]).unwrap());
        assert_eq!(gs.shards.len(), shards);
        assert!(gs.mmap.is_map());
        same_tensors(&g1, &gs);
        // the metadata of the first shard is the model's (plus the split keys)
        for (k, v) in &g1.meta {
            assert_eq!(format!("{v:?}"), format!("{:?}", gs.meta[k]), "{k}");
        }
        assert_eq!(gs.meta["split.count"].as_u64(), Some(shards as u64));
        // every tensor belongs to the shard the plan gave it, and its bytes lie inside that shard's own file
        for (name, t) in &gs.tensors {
            let s = gs.shard_of(t);
            let sh = &gs.shards[s];
            assert!(t.offset >= sh.base && t.offset + tensor_len(&gs, name) <= sh.base + sh.len, "{name} outside shard {s}");
        }
        // opening by any shard's name gives the same model
        let by_last = Gguf::open(files.last().unwrap()).unwrap();
        same_tensors(&g1, &by_last);

        for repack in [false, true] {
            let a = run::model_of(Gguf::open(&one).unwrap(), repack).unwrap();
            let b = run::model_of(Gguf::open(&files[0]).unwrap(), repack).unwrap();
            run::same(&run::batch(&a, &run::prompt()), &run::batch(&b, &run::prompt()), "split vs single, batch").unwrap();
            // the prefill batch equals token by token on the split model (principle 1)
            run::same(&run::batch(&b, &run::prompt()), &run::each(&b, &run::prompt()), "split: batch vs sequential").unwrap();
            assert_eq!(greedy(&a, 12), greedy(&b, 12), "greedy tokens");
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn a_shard_without_the_first_layers_and_a_tensor_at_the_boundary_both_work() {
    let d = tmp("layers");
    let one = single(&spec_llama(), 3, 1, &d);
    let g1 = Gguf::open(&one).unwrap();
    // the tensors of layer 0 go to the LAST shard, everything else to the first two; and `output_norm`/`token_embd` straddle the cut
    let files = cut(&one, &d, "m", 3, &|_, name| vec![if name.starts_with("blk.0.") { 2 } else if name.contains("ffn") { 1 } else { 0 }], &honest);
    let gs = Gguf::open(&files[0]).unwrap();
    same_tensors(&g1, &gs);
    assert!(gs.shards.iter().all(|s| s.n_tensors > 0));
    let (a, b) = (run::model_of(g1, true).unwrap(), run::model_of(gs, true).unwrap());
    run::same(&run::batch(&a, &run::prompt()), &run::batch(&b, &run::prompt()), "layer 0 in the last shard").unwrap();
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_missing_shard_is_named_and_is_not_a_reason_to_fall_back() {
    let d = tmp("missing");
    let one = single(&spec_llama(), 1, 1, &d);
    let files = cut(&one, &d, "m", 4, &by_counts(&[0, 6, 6]), &honest);
    std::fs::remove_file(&files[2]).unwrap();
    let (c, a) = err_of(Gguf::open(&files[0]));
    assert_eq!(c, "err_split_missing");
    assert_eq!(a, ["m-00003-of-00004.gguf", "3", "4"]);
    // also when the model is opened by another shard's name, and the engine would NOT silently switch to llama.cpp
    assert_eq!(err_of(Gguf::open(&files[3])).0, "err_split_missing");
    assert!(!crate::fallback::UNSUPPORTED_CODES.contains(&"err_split_missing"));
    assert!(!crate::fallback::UNSUPPORTED_CODES.contains(&"err_split_mismatch"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_shard_that_disagrees_about_its_place_or_the_count_is_refused() {
    let d = tmp("mismatch");
    let one = single(&spec_llama(), 1, 1, &d);
    // shard 2 claims to be part 1 (a copy of the first, renamed), and shard 3 says the set has 5 files (off by one)
    for (what, fix) in [
        ("no", &(|s: usize, k: Keys| if s == 1 { Keys { no: 0, ..k } } else { k }) as &dyn Fn(usize, Keys) -> Keys),
        ("count+1", &|s: usize, k: Keys| if s == 2 { Keys { count: k.count + 1, ..k } } else { k }),
        ("count-1", &|s: usize, k: Keys| if s == 2 { Keys { count: k.count - 1, ..k } } else { k }),
    ] {
        let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), fix);
        let (c, a) = err_of(Gguf::open(&files[0]));
        assert_eq!(c, "err_split_mismatch", "{what}");
        assert!(a[0].starts_with("m-0000") && a.len() == 5, "{what}: {a:?}");
    }
    // the first file says 3 but its name says 4: caught before any other shard is read
    let files = cut(&one, &d, "n", 3, &by_counts(&[0, 8]), &honest);
    let renamed = d.join("n-00001-of-00004.gguf");
    std::fs::rename(&files[0], &renamed).unwrap();
    assert_eq!(err_of(Gguf::open(&renamed)).0, "err_split_mismatch");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_same_tensor_in_two_shards_a_foreign_shard_a_truncated_one_and_a_non_gguf_one_are_refused() {
    let d = tmp("bad");
    let one = single(&spec_llama(), 1, 1, &d);
    // duplicate: tensor 3 in shards 1 and 2
    let files = cut(&one, &d, "m", 3, &|i, _| if i == 3 { vec![1, 2] } else if i < 8 { vec![1] } else { vec![2] }, &honest);
    let (c, a) = err_of(Gguf::open(&files[0]));
    assert_eq!(c, "err_split_dup");
    assert_eq!(a.len(), 3, "{a:?}");
    // a shard from ANOTHER model with the same names: its tensor total differs
    // (its own folder: `single` always writes single.gguf, which would overwrite `one`)
    let d2 = tmp("bad-other");
    let other = single(&spec_qwen2(), 9, 0, &d2); // 26 tensors against the llama-style model's 21
    let ofiles = cut(&other, &d, "o", 3, &by_counts(&[0, 8]), &honest);
    let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), &honest);
    std::fs::copy(&ofiles[1], &files[1]).unwrap();
    assert_eq!(err_of(Gguf::open(&files[0])).0, "err_split_mixed");
    // the tensor total of the shards does not add up (a shard lost tensors, the keys still say the old total)
    let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), &|s, k| if s == 0 { Keys { tensors: k.tensors + 1, ..k } } else { Keys { tensors: k.tensors + 1, ..k } });
    assert_eq!(err_of(Gguf::open(&files[0])).0, "err_split_count");
    // truncated: the data of shard 3 is cut short
    let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), &honest);
    let len = std::fs::metadata(&files[2]).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&files[2]).unwrap();
    f.set_len(len - 40).unwrap();
    drop(f);
    let (c, a) = err_of(Gguf::open(&files[0]));
    assert_eq!(c, "err_split_truncated");
    assert!(a[0].contains("00003"), "{a:?}");
    // not GGUF at all
    let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), &honest);
    std::fs::write(&files[1], vec![7u8; 4096]).unwrap();
    let (c, a) = err_of(Gguf::open(&files[0]));
    assert_eq!(c, "err_split_shard_bad");
    assert!(a[0].contains("00002"), "{a:?}");
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&d2);
}

#[test]
fn a_file_with_split_keys_but_a_plain_name_cannot_find_its_shards() {
    let d = tmp("name");
    let one = single(&spec_llama(), 1, 1, &d);
    let files = cut(&one, &d, "m", 3, &by_counts(&[0, 8]), &honest);
    let plain = d.join("plain.gguf");
    std::fs::rename(&files[0], &plain).unwrap();
    assert_eq!(err_of(Gguf::open(&plain)).0, "err_split_name");
    // the header alone (fit, plans) still reads: metadata of the first shard, no other file touched
    let h = Gguf::open_header(&plain).unwrap();
    assert!(h.shards.is_empty() && h.meta.contains_key("general.architecture") && h.meta["split.count"].as_u64() == Some(3));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_single_file_is_unchanged_and_the_old_error_code_stays_for_what_the_reader_cannot_do() {
    let d = tmp("single");
    let one = single(&spec_llama(), 1, 1, &d);
    let g = Gguf::open(&one).unwrap();
    assert!(g.shards.is_empty() && g.mmap.is_map() && g.shard_of(g.tensors.values().next().unwrap()) == 0);
    assert!(crate::fallback::UNSUPPORTED_CODES.contains(&"err_split_native"));
    let _ = std::fs::remove_dir_all(&d);
}

/// The pure part on synthetic headers: the offsets of a tensor of shard k are `base + data_start + offset`.
#[test]
fn assemble_places_each_tensor_in_its_own_shard() {
    use super::gguf::Header;
    use std::collections::HashMap;
    let mk = |no: u64, tensors: Vec<(&str, usize)>, data_start: usize, len: usize| {
        let mut meta = HashMap::new();
        meta.insert("split.no".to_string(), Value::U(no));
        meta.insert("split.count".to_string(), Value::U(2));
        meta.insert("split.tensors.count".to_string(), Value::I(3));
        ShardHead { name: format!("s{no}"), head: Header { meta, infos: tensors.into_iter().map(|(n, off)| (n.to_string(), vec![32], 0, off)).collect(), data_start }, file_len: len }
    };
    let heads = [mk(0, vec![("a", 0), ("b", 128)], 64, 64 + 256), mk(1, vec![("c", 0)], 96, 96 + 128)];
    let (_, t, sh) = assemble(&heads, &[0, 65536]).unwrap();
    assert_eq!((t["a"].offset, t["b"].offset, t["c"].offset), (64, 64 + 128, 65536 + 96));
    assert_eq!(sh.iter().map(|s| s.n_tensors).collect::<Vec<_>>(), [2, 1]);
}

// ---------------------------------------------------------------------------------------------------------------------
// the REAL headers of the catalog's split models (data fetched with HTTP Range requests; skipped when the folder is absent)
// ---------------------------------------------------------------------------------------------------------------------

fn real_dir() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var_os("BURITI_SPLIT_REAL_DIR")?);
    p.is_dir().then_some(p)
}

/// For each of three real catalog models: parse every real shard's header (the first 8 MiB of the file), give `assemble` the REAL
/// file length from the catalog (`SPLITS`), and require that every tensor of every shard lies inside its own shard, the tensor
/// total matches `split.tensors.count`, and no tensor is in two shards. The model data itself was not downloaded.
#[test]
fn the_real_shard_headers_of_the_catalog_models_assemble() {
    let Some(dir) = real_dir() else { return };
    for (id, want_tensors, want_arch) in [("qwen3-coder-next", 807usize, "qwen3next"), ("laguna-s-2.1", 814, "laguna"), ("qwen3.8-flash-next", 1224, "qwen4exp")] {
        let parts = crate::catalog::parts_for(id).unwrap();
        let mut heads = Vec::new();
        for p in parts {
            let bytes = std::fs::read(dir.join(id).join(p.file)).unwrap();
            let head = super::gguf::parse_header(&bytes).unwrap_or_else(|e| panic!("{}: {e}", p.file));
            heads.push(ShardHead { name: p.file.to_string(), head, file_len: p.size as usize });
        }
        let lens: Vec<usize> = heads.iter().map(|h| h.file_len).collect();
        let (bases, _) = super::splitmap::layout(&lens).unwrap();
        let (meta, tensors, shards) = assemble(&heads, &bases).unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(tensors.len(), want_tensors, "{id}");
        assert_eq!(meta["general.architecture"].as_str(), Some(want_arch));
        println!("{id}: {} shards, tensors per shard {:?}", shards.len(), shards.iter().map(|s| s.n_tensors).collect::<Vec<_>>());
        // later shards carry only the split keys
        for h in &heads[1..] {
            assert!(h.head.meta.len() <= 4 && h.head.meta.contains_key("split.no"), "{}: {} keys", h.name, h.head.meta.len());
        }
    }
}

/// A real file cut by OUR writer: `BURITI_SPLIT_REAL_GGUF=<a small Q4_K_M .gguf>` -> three shards of this reader against the
/// single file: equal tensor bytes, equal logits and equal greedy tokens. Takes the machine's model mutex by hand (see the report).
#[test]
#[ignore]
fn a_real_model_cut_in_three_gives_the_same_answer() {
    let Some(src) = std::env::var_os("BURITI_SPLIT_REAL_GGUF").map(PathBuf::from) else { return };
    let d = tmp("real");
    let g1 = Gguf::open(&src).unwrap();
    let n = g1.tensors.len();
    let (a, b) = (n / 3, 2 * n / 3);
    let files = cut(&src, &d, "real", 3, &move |i, _| vec![if i < a { 0 } else if i < b { 1 } else { 2 }], &honest);
    let gs = Gguf::open(&files[0]).unwrap();
    same_tensors(&g1, &gs);
    println!("tensor bytes equal over {n} tensors; shards {:?}", gs.shards.iter().map(|s| (s.n_tensors, s.len)).collect::<Vec<_>>());
    let (ma, mb) = (run::model_of(g1, true).unwrap(), run::model_of(gs, true).unwrap());
    let toks = run::prompt();
    let (x, y) = (run::batch(&ma, &toks), run::batch(&mb, &toks));
    run::same(&x, &y, "real model, single vs split").unwrap();
    let (ta, tb) = (greedy(&ma, 24), greedy(&mb, 24));
    println!("greedy single {ta:?}\ngreedy split  {tb:?}");
    assert_eq!(ta, tb);
    let top = |o: &run::Out| o.logits.iter().map(|b| f32::from_bits(*b)).enumerate().fold((0usize, f32::MIN), |m, (i, v)| if v > m.1 { (i, v) } else { m });
    println!("top logit single {:?} split {:?}", top(&x), top(&y));
    let _ = std::fs::remove_dir_all(&d);
}
