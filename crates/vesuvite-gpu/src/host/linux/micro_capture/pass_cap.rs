use std::collections::HashSet;

pub(crate) const LEGACY_MAX_PASS_CAPTURE_BYTES: u64 = 64 * 1024 * 1024;
pub(crate) const MAX_PASS_CAPTURE_BYTES: u64 = 256 * 1024 * 1024;
pub(crate) const MAX_VIEW_SUBRESOURCES: u32 = 1024;

pub(crate) const MAX_PASS_MIB_ENV: &str = "VSV_MICRO_CAPTURE_MAX_PASS_MIB";
pub(crate) const MICRO_CAPTURE_HASH_ENV: &str = "VSV_MICRO_CAPTURE_HASH";
pub(crate) const CAPTURE_HASH_ENV: &str = "VSV_CAPTURE_HASH";

pub(crate) fn parse_max_pass_mib_str(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("unlimited")
        || trimmed.eq_ignore_ascii_case("uncapped")
    {
        return Some(u64::MAX);
    }
    trimmed
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
        .map(|n| n.saturating_mul(1024 * 1024))
}

pub(crate) fn parse_max_pass_mib_env() -> Option<u64> {
    std::env::var(MAX_PASS_MIB_ENV)
        .ok()
        .as_deref()
        .and_then(parse_max_pass_mib_str)
}

pub(crate) fn effective_pass_cap(
    cfg_max_pass_bytes: u64,
    env_override: Option<u64>,
    has_hash_filter: bool,
) -> u64 {
    if let Some(bytes) = env_override {
        return bytes;
    }
    if cfg_max_pass_bytes > 0 && cfg_max_pass_bytes < LEGACY_MAX_PASS_CAPTURE_BYTES {
        return cfg_max_pass_bytes;
    }
    if has_hash_filter {
        return u64::MAX;
    }
    cfg_max_pass_bytes.max(MAX_PASS_CAPTURE_BYTES)
}

pub(crate) fn parse_capture_hash_tokens(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    out.sort();
    out.dedup();
    out
}

pub(crate) fn parse_capture_hash_envs_from(
    micro_raw: Option<&str>,
    legacy_raw: Option<&str>,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(raw) = micro_raw {
        out.extend(parse_capture_hash_tokens(raw));
    }
    if let Some(raw) = legacy_raw {
        out.extend(parse_capture_hash_tokens(raw));
    }
    out.sort();
    out.dedup();
    out
}

pub(crate) fn capture_hash_env_tokens() -> Vec<String> {
    parse_capture_hash_envs_from(
        std::env::var(MICRO_CAPTURE_HASH_ENV).ok().as_deref(),
        std::env::var(CAPTURE_HASH_ENV).ok().as_deref(),
    )
}

pub(crate) fn resolve_session_hash_filter(
    cfg_filter: &[String],
    micro_env: Option<&str>,
    legacy_env: Option<&str>,
) -> HashSet<String> {
    let mut filter: HashSet<String> = cfg_filter
        .iter()
        .flat_map(|token| parse_capture_hash_tokens(token))
        .collect();
    if filter.is_empty() {
        filter.extend(parse_capture_hash_envs_from(micro_env, legacy_env));
    }
    filter
}
