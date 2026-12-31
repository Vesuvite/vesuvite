//! Environment on/off parsers for `VSV_ZERO_COPY` and the opt-in `VSV_PLACED_ARENAS`.

use std::sync::OnceLock;

#[inline]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether write-only buffer objects of the write-combined heap get placed ReBAR arenas (`crate::shadow::placed`): `VSV_PLACED_ARENAS=1`, off by default; read once, said when on.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn placed_arenas() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag_opted_in(std::env::var_os("VSV_PLACED_ARENAS").as_deref());
        if on {
            tracing::info!("perf: placed ReBAR arenas for write-only buffer objects on (VSV_PLACED_ARENAS=1)");
        }
        on
    })
}

/// Whether an opt-in flag's value turns its path on: `1`, `on`, `true` or `yes`, trimmed, any case.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn flag_opted_in(value: Option<&std::ffi::OsStr>) -> bool {
    value.and_then(|v| v.to_str()).map(str::trim).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set VSV_ZERO_COPY=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[cfg(test)]
mod tests {
    use super::{flag_on, flag_opted_in};
    use std::ffi::OsStr;

    #[test]
    fn an_opt_in_flag_is_off_unless_set_to_a_yes() {
        assert!(!flag_opted_in(None));
        for v in ["", "0", "off", "no", "2", "enable"] {
            assert!(!flag_opted_in(Some(OsStr::new(v))), "{v:?} leaves it off");
        }
        for v in ["1", " 1\n", "on", "ON", "true", "Yes"] {
            assert!(flag_opted_in(Some(OsStr::new(v))), "{v:?} turns it on");
        }
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
