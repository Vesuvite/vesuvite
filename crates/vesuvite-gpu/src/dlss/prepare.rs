#[allow(unused_imports)]
use super::*;

/// Prepares the HostBackend DLSS upscaler before the title runs.
pub fn prepare() -> Result<String, String> {
    let _zone = vesuvite_tracy::zone!("upscaler: prepare");
    let backend = crate::backend::backend().ok_or("no HostBackend")?;
    let caps = backend.upscaler_prepare();
    if !caps.dlss {
        if caps.dlss_file_unfound
            && let Some(missing) = vesuvite_core::dlss_files::missing_in(vesuvite_core::dlss_files::searched(), vesuvite_core::dlss_files::UPSCALER)
        {
            return Err(file_is_missing(missing));
        }
        return Err(caps.reason.unwrap_or_else(|| "DLSS upscaler not available on HostBackend".to_owned()));
    }
    let negate_jitter = parse_negate_jitter(std::env::var("VSV_DLSS_JITTER").ok().as_deref());
    BACKEND_NEGATE_JITTER.store(negate_jitter, Relaxed);
    BACKEND_READY.store(true, Relaxed);
    Ok(format!(
        "HostBackend DLSS upscaler, preset {}{}",
        preset_name(preset()),
        if negate_jitter { ", jitter negated (VSV_DLSS_JITTER=negate)" } else { "" }
    ))
}

pub(super) fn parse_negate_jitter(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim() == "negate")
}
