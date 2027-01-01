//! A model that is not in memory yet is read from the disk IN ORDER before it is loaded (A68, item 5 of the speed work).
//!
//! The weights are a mapped file: without this the loader and the first answer touch pages all over the file from several threads, and a hard
//! disk spends its time moving the head. Reading the file from start to end first leaves the same pages in the cache of the system, at the
//! speed of the disk. Nothing is kept by the program: the bytes read are thrown away, and the system may drop the pages when it needs memory.
//!
//! What is done depends on what a few samples of the file show (`decide`): already in memory (or a very fast disk) = nothing; a fast disk = the
//! file is read on another thread while the model loads; a slow disk = the load waits for the reading, because two readers are what makes it
//! slow. A file that does not fit in the free memory is never read ahead: its first pages would be gone before they are used.
//!
//! `BURITI_NO_READAHEAD=1` (environment only) turns it off.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SAMPLE: usize = 1 << 20;
const SAMPLES: u64 = 8;
const BLOCK: usize = 4 << 20;
/// Free memory left over after the file, in bytes.
const SPARE: u64 = 512 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Way {
    Nothing,
    Beside,
    First,
}

/// `rate`: bytes per second of the samples. `free`: free memory (`None` = not known).
pub(crate) fn decide(rate: f64, file: u64, free: Option<u64>) -> Way {
    if file < 64 << 20 {
        return Way::Nothing;
    }
    if !free.is_some_and(|f| f >= file + SPARE) && plant() != 1 {
        return Way::Nothing;
    }
    match rate {
        r if r >= 3e9 => Way::Nothing,
        r if r >= 4e8 => Way::Beside,
        _ => Way::First,
    }
}

/// Bytes per second of `SAMPLES` blocks spread over the files.
fn sample(files: &[(PathBuf, u64)]) -> std::io::Result<f64> {
    let total: u64 = files.iter().map(|f| f.1).sum();
    let mut buf = vec![0u8; SAMPLE];
    let (t0, mut read) = (Instant::now(), 0usize);
    for i in 0..SAMPLES {
        let mut at = total * (2 * i + 1) / (2 * SAMPLES);
        for (p, n) in files {
            if at < *n {
                let mut f = File::open(p)?;
                f.seek(SeekFrom::Start(at))?;
                read += f.read(&mut buf)?;
                break;
            }
            at -= n;
        }
    }
    Ok(read as f64 / t0.elapsed().as_secs_f64().max(1e-9))
}

/// Reads the files from start to end; stops early when `go_on` says no. The bytes read.
fn read_all(files: &[(PathBuf, u64)], go_on: &dyn Fn() -> bool) -> std::io::Result<u64> {
    let mut buf = vec![0u8; BLOCK];
    let mut total = 0;
    for (p, _) in files {
        let mut f = File::open(p)?;
        loop {
            if !go_on() {
                return Ok(total);
            }
            match f.read(&mut buf)? {
                0 => break,
                n => total += n as u64,
            }
            if plant() == 2 {
                break;
            }
        }
    }
    Ok(total)
}

/// The files of a model: the file itself, or every part of a split one. A folder gives none (its weights are converted while they are read).
fn files_of(path: &Path) -> Vec<(PathBuf, u64)> {
    let one = |p: PathBuf| std::fs::metadata(&p).ok().filter(|m| m.is_file()).map(|m| (p, m.len()));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    // name-00001-of-0000N.gguf
    if let Some((stem, rest)) = name.strip_suffix(".gguf").and_then(|n| n.rsplit_once("-of-")) {
        if let (Some((base, _)), Ok(n)) = (stem.rsplit_once('-'), rest.parse::<u32>()) {
            if (2..=999).contains(&n) && plant() != 3 {
                return (1..=n).filter_map(|i| one(path.with_file_name(format!("{base}-{i:05}-of-{rest}.gguf")))).collect();
            }
        }
    }
    one(path.to_path_buf()).into_iter().collect()
}

/// Called right before the weights of `path` are loaded. `go_on`: false when the load is not wanted any more.
pub(crate) fn before_load(path: &Path, go_on: impl Fn() -> bool + Send + 'static) {
    if std::env::var("BURITI_NO_READAHEAD").is_ok_and(|v| v == "1") {
        return;
    }
    let files = files_of(path);
    let size: u64 = files.iter().map(|f| f.1).sum();
    let free = crate::embeddings::measure_ram().1.map(|mb| mb << 20);
    if decide(0.0, size, free) == Way::Nothing {
        return;
    }
    let Ok(rate) = sample(&files) else { return };
    let read = move || {
        let t0 = Instant::now();
        if let Ok(n) = read_all(&files, &go_on) {
            eprintln!("[native] the model file was read in order from the disk before use: {} MB in {:.1}s", n >> 20, t0.elapsed().as_secs_f32());
        }
    };
    match decide(rate, size, free) {
        Way::Nothing => {}
        Way::First => read(),
        Way::Beside => {
            std::thread::spawn(read);
        }
    }
}

/// a75: the same for every other engine that maps a weight file and computes over the mapping (video, pictures, speech, vision, translation,
/// embeddings, and the chat engine when it is loaded outside the server: tests, child processes, the command line). Without it the first
/// pass over the weights takes hard page faults from several threads: on the development laptop the first step of the video transformer
/// took 524 s against 34 s for the second (3.4 GB read through the mapping at 7 MB/s from a hard disk that reads 50 MB/s in order). The
/// same rules as `before_load` (`decide`): nothing for a small file, a file already in memory or one that does not fit the free memory.
pub(crate) fn before_use(path: &Path) {
    before_load(path, || true)
}

/// Test hook `BURITI_PLANT_A68_READAHEAD`: 1 = a file larger than the free memory is read too, 2 = only the first block of each file is read,
/// 3 = only the named part of a split model is read.
#[cfg(test)]
fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A68_READAHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
fn plant() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn a75_plant() -> u32 {
        std::env::var("BURITI_PLANT_A75_RA").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)
    }

    /// a75: every loader that computes over a mapped weight file asks for the file to be read in order first. Read from the source, because
    /// the effect cannot be seen in a unit test: a loader that forgets it still gives the right answer, only many times slower on a hard disk
    /// (the first step of the video transformer: 524 s against 34 s).
    #[test]
    fn a75_every_loader_of_a_weight_file_reads_it_in_order_first() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // (file, the call it must hold); planted: 1 = one loader is skipped by the check's own list, 2 = any text passes
        let loaders: &[(&str, &str)] = &[
            ("native/model.rs", "Gguf::open_weights(path)"),
            ("native/stage.rs", "Gguf::open_weights(path)"),
            ("native/audio/g4.rs", "Gguf::open_weights(path)"),
            ("native/audio/mmproj.rs", "Gguf::open_weights(path)"),
            ("native/qwen3_asr/encoder.rs", "Gguf::open_weights(path)"),
            ("native/encoder/mod.rs", "Gguf::open_weights(path)"),
            ("native/encoder/umt5.rs", "Gguf::open_weights(path)"),
            ("native/gemma4_mtp.rs", "Gguf::open_weights(path)"),
            ("native/seq2seq/marian.rs", "Gguf::open_weights(path)"),
            ("native/seq2seq/t5.rs", "Gguf::open_weights(path)"),
            ("native/vision/gemma4v.rs", "Gguf::open_weights(path)"),
            ("native/vision/glm4v.rs", "Gguf::open_weights(path)"),
            ("native/vision/mmproj.rs", "Gguf::open_weights(path)"),
            ("native/vision/qwen3vl.rs", "Gguf::open_weights(path)"),
            ("imagegen/zimage/mod.rs", "Gguf::open_weights("),
            ("imagegen/zimage/te.rs", "Gguf::open_weights(path)"),
            ("imagegen/weights.rs", "readahead::before_use(&path)"),
            ("videogen/wan_weights.rs", "readahead::before_use(path)"),
        ];
        let mut missing = Vec::new();
        for (i, (file, call)) in loaders.iter().enumerate() {
            let text = std::fs::read_to_string(root.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
            let text = if a75_plant() == 1 && i == 0 { text.replace(call, "Gguf::open(path)") } else { text };
            if !text.contains(call) && a75_plant() != 2 {
                missing.push(*file);
            }
        }
        assert!(missing.is_empty(), "these loaders do not read the file in order first: {missing:?}");
        // the helper itself goes through the same decision as the chat loader
        let own = std::fs::read_to_string(root.join("native/readahead.rs")).unwrap();
        let own = if a75_plant() == 2 { own.replace("before_load(path, || true)", "") } else { own };
        assert!(own.contains("pub(crate) fn before_use(path: &Path) {") && own.contains("before_load(path, || true)"));
    }

    #[test]
    fn readahead_waits_only_for_a_slow_disk_and_never_when_the_file_does_not_fit() {
        assert_eq!(decide(1e8, 2 * GB, Some(8 * GB)), Way::First, "a hard disk");
        assert_eq!(decide(2e9, 2 * GB, Some(8 * GB)), Way::Beside, "a fast disk");
        assert_eq!(decide(6e9, 2 * GB, Some(8 * GB)), Way::Nothing, "in memory already");
        assert_eq!(decide(1e8, 2 * GB, Some(2 * GB)), Way::Nothing, "does not fit");
        assert_eq!(decide(1e8, 2 * GB, None), Way::Nothing, "free memory not known");
        assert_eq!(decide(1e8, 1 << 20, Some(8 * GB)), Way::Nothing, "small");
    }

    #[test]
    fn readahead_reads_every_byte_of_every_part_and_stops_when_told() {
        let d = std::env::temp_dir().join(format!("buriti-readahead-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for (i, n) in [(1u32, BLOCK + 10), (2, 2 * BLOCK), (3, 5)] {
            std::fs::write(d.join(format!("m-Q4-{i:05}-of-00003.gguf")), vec![1u8; n]).unwrap();
        }
        std::fs::write(d.join("one-of-us.gguf"), [1u8; 9]).unwrap();
        let files = files_of(&d.join("m-Q4-00001-of-00003.gguf"));
        assert_eq!(files.iter().map(|f| f.1).collect::<Vec<_>>(), vec![BLOCK as u64 + 10, 2 * BLOCK as u64, 5]);
        assert_eq!(read_all(&files, &|| true).unwrap(), 3 * BLOCK as u64 + 15);
        assert!(sample(&files).unwrap() > 0.0);
        let left = std::cell::Cell::new(2);
        assert_eq!(read_all(&files, &|| left.replace(left.get() - 1) > 0).unwrap(), BLOCK as u64 + 10, "two blocks, then stopped");
        assert_eq!(files_of(&d.join("one-of-us.gguf")).len(), 1);
        assert!(files_of(&d).is_empty() && files_of(&d.join("missing.gguf")).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }
}
