//! Forecast of a column of a spreadsheet (a71, ROADMAP item 95), in the own engine: no other program, no new crate.
//!
//! 1. `series.rs`   the number column in the order of the date column (or of the rows), on a regular grid with the missing steps marked;
//! 2. `chronos3.rs` the network: Chronos-3 (Amazon, Apache 2.0), one series at a time;
//! 3. `predict.rs`  what the makers' own `predict_df` does around the network (mirrored pass, repeated steps, trend, no negative values, whole numbers);
//! 4. `simple.rs`   the two simple rules (repeat the last value, repeat the last season) and the comparison on the person's own data: the last part of
//!    the column is hidden, everybody forecasts it, and the errors are compared. It ALWAYS runs, and its verdict goes with every forecast.
//! 5. `api.rs`, `catalog.rs` the routes and the one file to download.
//!
//! WHY CHRONOS-3: the cards of Chronos-Bolt and Chronos-2 (read on 2026-12-28) both tell the reader to move to Chronos-3 (2026-12-06); by the makers' own
//! tables its smallest size is more accurate than Chronos-2. `chronos-3-mini` is the size they recommend for processors with few cores.
//!
//! WHAT WAS NOT PROVEN when this was written: nothing here ran, neither on the real file nor on synthetic ones. The network is compared with a plain f64
//! reference written from the source of the makers (`ref_tests.rs`), never with their program. The text input, several columns at once and the forecast of sums
//! (all in Chronos-3) are not here.
//!
//! Planted defects (tests only, `BURITI_PLANT_A71_FORE=<n>`):
//!   1 the length scale of the attention is ignored    2 every pair of the head turns with the time     3 the prefix tokens sit at position 0
//!   4 a missing value enters as an observed zero      5 the mirrored forecast is not flipped           6 a repeated step is not averaged back
//!   7 the gaps between the levels are all equal       8 the season is repeated one step late           9 the hidden part is shown to the model
//!  10 the verdict never prefers a simple rule        11 a month is 30 days                             12 working days run through the weekend
//!  13 a repeated date silently keeps its last row    14 the trend forecast starts from zero            15 two features of the frame token swap places
//!  16 empty cells at the end count as steps

pub(crate) mod api;
pub(crate) mod catalog;
pub(crate) mod chronos3;
pub(crate) mod predict;
pub(crate) mod series;
pub(crate) mod simple;

#[cfg(test)]
mod api_tests;
#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod ref_tests;
#[cfg(test)]
mod unit_tests;

/// The fewest known values a column needs.
pub(crate) const MIN_POINTS: usize = 12;
/// The most steps ahead (the network does 1024 at once; this is a limit of the screen).
pub(crate) const MAX_STEPS: usize = 365;
/// The most past steps the network reads here (it was made for up to 32,768; this keeps a run short on a small computer).
pub(crate) const MAX_CONTEXT: usize = 8192;

/// True when the planted defect `n` is on (read once per process). Always false outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A71_FORE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
