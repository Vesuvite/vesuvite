//! `VSV_PREPARE_ONLY=compute`: `vesuvite prepare-pipelines` for one form of compute programs, without the hour that the graphics libraries take.

use std::sync::Arc;

use super::{CatalogExclusion, Pending};

const VARIABLE: &str = "VSV_PREPARE_ONLY";

/// What the variable leaves out; an unknown value ends the program, because it would prepare everything instead.
fn left_out(asked: Option<&str>, jobs: &[Arc<Pending>]) -> Result<Vec<CatalogExclusion>, String> {
    match asked.map(str::trim) {
        None | Some("") => Ok(Vec::new()),
        Some("compute") => Ok(jobs
            .iter()
            .filter(|job| !job.is_compute())
            .map(|job| CatalogExclusion { key: job.key().to_owned(), reason: "graphics, left out by VSV_PREPARE_ONLY=compute".into() })
            .collect()),
        Some(other) => Err(format!("{VARIABLE}={other}: only `compute` is known")),
    }
}

pub(super) fn exclusions(jobs: &[Arc<Pending>]) -> Vec<CatalogExclusion> {
    let asked = std::env::var(VARIABLE).ok();
    let out = left_out(asked.as_deref(), jobs).unwrap_or_else(|why| panic!("{why}"));
    if !out.is_empty() {
        tracing::warn!(left_out = out.len(), of = jobs.len(), "prepare-pipelines: {VARIABLE}=compute: graphics pipelines are not prepared");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::left_out;

    #[test]
    fn nothing_is_left_out_unasked_and_an_unknown_value_is_refused() {
        assert!(left_out(None, &[]).unwrap().is_empty());
        assert!(left_out(Some(" "), &[]).unwrap().is_empty());
        assert!(left_out(Some("compute"), &[]).unwrap().is_empty());
        assert!(left_out(Some("graphics"), &[]).unwrap_err().contains("graphics"));
    }
}
