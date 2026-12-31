pub const DEFAULT_FRAME_LATENCY: u32 = 1;

pub const MAX_FRAME_LATENCY: u32 = 2;

pub fn capture_world_requested() -> bool {
    std::env::var_os("VSV_CAPTURE_WORLD").is_some()
}

pub fn sync_submit_requested() -> bool {
    std::env::var("VSV_SYNC_SUBMIT").is_ok_and(|v| v == "1")
}

pub fn explicit_frame_latency(lat_env: Option<&str>) -> Option<u32> {
    lat_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<u32>().ok())
        .map(|v| v.min(MAX_FRAME_LATENCY))
}

/// Frames in flight: 0 only when the frames run serially (capture or synchronous submit), else the explicit 1 or 2, else the default.
pub fn resolve_frame_latency(lat_env: Option<&str>, serial: bool) -> u32 {
    if serial {
        return 0;
    }
    explicit_frame_latency(lat_env).filter(|&v| v > 0).unwrap_or(DEFAULT_FRAME_LATENCY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_one_and_unset_resolves_to_it() {
        assert_eq!(DEFAULT_FRAME_LATENCY, 1);
        assert_eq!(resolve_frame_latency(None, false), 1);
    }

    #[test]
    fn serial_frames_are_always_zero() {
        for lat in [None, Some(""), Some("bad"), Some("0"), Some("1"), Some("2"), Some("9")] {
            assert_eq!(resolve_frame_latency(lat, true), 0, "{lat:?}");
        }
    }

    #[test]
    fn zero_is_ignored_outside_serial_frames() {
        assert_eq!(resolve_frame_latency(Some("0"), false), DEFAULT_FRAME_LATENCY);
        assert_eq!(resolve_frame_latency(Some(" 0 "), false), DEFAULT_FRAME_LATENCY);
        assert_eq!(explicit_frame_latency(Some("0")), Some(0), "the zero stays visible to callers that warn");
    }

    #[test]
    fn explicit_one_and_two_are_honoured_and_clamped() {
        assert_eq!(resolve_frame_latency(Some("1"), false), 1);
        assert_eq!(resolve_frame_latency(Some("2"), false), 2);
        assert_eq!(resolve_frame_latency(Some("5"), false), MAX_FRAME_LATENCY);
        assert_eq!(resolve_frame_latency(Some(" 2 "), false), 2);
    }

    #[test]
    fn empty_or_invalid_env_is_the_default() {
        for lat in [Some(""), Some("  "), Some("bogus"), Some("-1"), Some("1.5")] {
            assert_eq!(explicit_frame_latency(lat), None, "{lat:?}");
            assert_eq!(resolve_frame_latency(lat, false), DEFAULT_FRAME_LATENCY, "{lat:?}");
        }
    }
}
