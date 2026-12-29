//! The one model of the forecast, downloaded into `models/forecast/<id>/` (SHA-256 checked, one atomic rename).
//!
//! The size and the hash are the ones the Hugging Face API and the `X-Linked-ETag` header gave on 2026-12-28 (the same in both); they were NOT
//! computed from the bytes here. The file is safetensors (no code inside). `chronos-3-tiny` (49.5 MB) has the same layout and loads too, but is not listed.
//! The makers list the data the model was trained on, with a licence for each source, in `TRAINING_DATA.md` of the same repository.

use std::path::{Path, PathBuf};

use crate::download::PartSpec;

pub(crate) struct ModelEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub license: &'static str,
    pub license_url: &'static str,
    pub credits: &'static [&'static str],
}

/// The id of the download job.
pub(crate) const JOB: &str = "forecast";

pub(crate) static MODEL: ModelEntry = ModelEntry {
    id: "chronos-3-mini",
    name: "Chronos-3 mini",
    file: "model.safetensors",
    url: "https://huggingface.co/amazon/chronos-3-mini/resolve/beab35ff4ac40b6a0c1c814cc2911c87af64cc2f/model.safetensors",
    size: 92_882_932,
    sha256: "dc42c2b3f18cfac3838af76fc325a54a88ddf44b170268a80f719b133504ca4c",
    license: "Apache License 2.0",
    license_url: "https://www.apache.org/licenses/LICENSE-2.0",
    credits: &[
        "Chronos-3 by Amazon, Apache License 2.0: https://huggingface.co/amazon/chronos-3-mini",
        "The makers list the data it was trained on, and the licence of each source, in TRAINING_DATA.md on that page.",
    ],
};

pub(crate) fn folder(models: &Path) -> PathBuf {
    models.join("forecast").join(MODEL.id)
}

pub(crate) fn installed(models: &Path) -> bool {
    folder(models).join(MODEL.file).is_file()
}

/// The file of the download. `base`: the fake server of the tests, which replaces the Hugging Face origin.
pub(crate) fn specs(base: Option<&str>) -> Vec<PartSpec> {
    let url = match (base, MODEL.url.strip_prefix(crate::hf::PUBLIC_BASE)) {
        (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
        _ => MODEL.url.to_string(),
    };
    vec![PartSpec { url, name: MODEL.file.to_string(), size: MODEL.size, sha256: MODEL.sha256.to_string() }]
}
