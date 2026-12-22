//! Planted defects for the tests (CLAUDE.md principle 3): `BURITI_PLANT_A33_JINJA=<n>` in the environment of the built test executable
//! switches ONE defect on. Always false outside `cfg(test)`. The ids and the test that catches each one are listed in `tools/plants.js`
//! and in `DECISION-DRAFT.md`.
//!
//!  1 slices: the stop index is off by one          6 `namespace` attribute assignment is ignored
//!  2 `loop.last` is true one iteration early       7 integer `//` rounds toward zero instead of the floor
//!  3 `-` of `{%-` strips to the right instead of the left   8 the data tag is lost through concatenation (`~`)
//!  4 `tojson` sorts the keys                       9 the step budget is disabled
//!  5 `in` on a dict tests the values, not the keys 10 `raise_exception` is swallowed
//! 18 a repeat count (`'' * n`, `[] * n`) is not bounded by itself   19 the fill count of `batch` is not bounded (a60, PARSE-01)
//! 11 `trim_blocks` does not remove the newline after a block tag   12 `{{ x | default(d) }}` ignores the default for undefined
//! 13 `string` indexing with a negative index counts from the wrong end   14 `selectattr` keeps the items it should drop
//! 15 `{{ list }}` prints the Jinja2 repr in llama.cpp mode   16 the system fold joins with a blank line   17 every template is taken to support the system role

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static CURRENT: OnceLock<u32> = OnceLock::new();
    *CURRENT.get_or_init(|| std::env::var("BURITI_PLANT_A33_JINJA").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
pub(crate) fn plant(_: u32) -> bool {
    false
}
