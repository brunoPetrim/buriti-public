//! Fixed-length sequences in batches, the interface the trainer calls.
//!
//! **Packing.** A part of the token file is one stream (BOS, document, EOS, BOS, ...). Window `k` of length `seq` is the tokens
//! `k*seq ..= k*seq + seq`: the first `seq` are the inputs, the last `seq` are the targets (the inputs moved by one). Windows do not
//! overlap (the last token of one is the first input of the next), a window may run over the border between two documents, and the
//! tokens after the last whole window are left out. There are `(tokens - 1) / seq` windows.
//!
//! **Order.** `Batches::shuffled`: every epoch visits each window once, in an order drawn from the seed and the number of the epoch
//! (Fisher-Yates with a SplitMix64-style generator written here: no crate, the same order on every machine); windows that do not fill
//! the last batch of an epoch are left out of that epoch; it never ends. `Batches::in_order`: one pass, front to back, the last batch
//! may have fewer rows, then `None`.
//!
//! **Resuming.** `position()` gives `(epoch, cursor)`; `set_position` on a new `Batches` with the same file, sizes and seed continues
//! with the very same batches (what a checkpoint of the trainer needs).

use super::{
    td_plant,
    tokfile::{Split, TokenFile},
};

/// One batch: `rows` sequences of `seq` ids, row after row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    pub rows: usize,
    pub seq: usize,
    /// `rows * seq` ids
    pub inputs: Vec<u32>,
    /// `rows * seq` ids: `targets[r*seq + t]` is the token that follows `inputs[r*seq + t]`
    pub targets: Vec<u32>,
}

pub(crate) struct Batches {
    data: TokenFile,
    split: Split,
    seq: usize,
    batch: usize,
    seed: u64,
    shuffle: bool,
    windows: u64,
    /// the windows of the current epoch in the order they are read (empty when not shuffled)
    order: Vec<u32>,
    epoch: u64,
    cursor: u64,
    row: Vec<u32>,
}

fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The order of the windows in epoch `epoch`.
pub(super) fn epoch_order(windows: u64, seed: u64, epoch: u64) -> Vec<u32> {
    let mut v: Vec<u32> = (0..windows as u32).collect();
    // planted defect 8: no shuffle
    if !td_plant(8) {
        let mut state = seed ^ epoch.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        for i in (1..v.len()).rev() {
            let j = ((next_random(&mut state) as u128 * (i as u128 + 1)) >> 64) as usize;
            v.swap(i, j);
        }
    }
    v
}

impl Batches {
    fn new(data: TokenFile, split: Split, seq: usize, batch: usize, seed: u64, shuffle: bool) -> Result<Batches, String> {
        if seq == 0 || batch == 0 {
            return Err("the sequence length and the batch size must be at least 1".into());
        }
        let tokens = data.len(split);
        let windows = tokens.saturating_sub(1) / seq as u64;
        if windows > u32::MAX as u64 {
            return Err("the token file has too many sequences".into());
        }
        if windows == 0 || (shuffle && windows < batch as u64) {
            return Err("the text is too short for this sequence length and batch size".into());
        }
        let order = if shuffle { epoch_order(windows, seed, 0) } else { Vec::new() };
        Ok(Batches { data, split, seq, batch, seed, shuffle, windows, order, epoch: 0, cursor: 0, row: Vec::new() })
    }

    /// Endless shuffled batches of `batch` rows (the training loop).
    pub(crate) fn shuffled(data: TokenFile, split: Split, seq: usize, batch: usize, seed: u64) -> Result<Batches, String> {
        Batches::new(data, split, seq, batch, seed, true)
    }

    /// One pass in file order (the held-out loss).
    pub(crate) fn in_order(data: TokenFile, split: Split, seq: usize, batch: usize) -> Result<Batches, String> {
        Batches::new(data, split, seq, batch, 0, false)
    }

    /// The sequences of this part.
    pub(crate) fn windows(&self) -> u64 {
        self.windows
    }

    /// The batches of one epoch (shuffled: only whole batches).
    pub(crate) fn batches_per_epoch(&self) -> u64 {
        if self.shuffle {
            self.windows / self.batch as u64
        } else {
            self.windows.div_ceil(self.batch as u64)
        }
    }

    /// `(epoch, cursor)`: the epoch and how many windows of it were already given.
    pub(crate) fn position(&self) -> (u64, u64) {
        (self.epoch, self.cursor)
    }

    /// Goes to a position given by `position()` of a `Batches` made with the same file, sizes and seed.
    pub(crate) fn set_position(&mut self, epoch: u64, cursor: u64) -> Result<(), String> {
        if cursor > self.windows {
            return Err("the saved position is outside this token file".into());
        }
        if self.shuffle && epoch != self.epoch {
            self.order = epoch_order(self.windows, self.seed, epoch);
        }
        self.epoch = epoch;
        self.cursor = cursor;
        Ok(())
    }

    /// The next batch; `None` only at the end of an in-order pass.
    pub(crate) fn next_batch(&mut self) -> Result<Option<Batch>, String> {
        let batch = self.batch as u64;
        let rows: u64 = if self.shuffle {
            if self.cursor + batch > self.windows {
                self.epoch += 1;
                self.cursor = 0;
                self.order = epoch_order(self.windows, self.seed, self.epoch);
            }
            batch
        } else {
            if self.cursor >= self.windows {
                return Ok(None);
            }
            batch.min(self.windows - self.cursor)
        };
        let rows = rows as usize;
        let seq = self.seq;
        let mut out = Batch { rows, seq, inputs: Vec::with_capacity(rows * seq), targets: Vec::with_capacity(rows * seq) };
        for r in 0..rows {
            let at = self.cursor + r as u64;
            let w = if self.shuffle { self.order[at as usize] as u64 } else { at };
            self.row.clear();
            self.data.read(self.split, w * seq as u64, seq + 1, &mut self.row)?;
            out.inputs.extend_from_slice(&self.row[..seq]);
            // planted defect 10: the targets are not moved by one
            if td_plant(10) {
                out.targets.extend_from_slice(&self.row[..seq]);
            } else {
                out.targets.extend_from_slice(&self.row[1..]);
            }
        }
        self.cursor += rows as u64;
        Ok(Some(out))
    }
}

impl Iterator for Batches {
    type Item = Result<Batch, String>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch().transpose()
    }
}
