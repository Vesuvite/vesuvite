//! B: MODE-dependent float semantics.
use super::super::ir::{FpMode, NanPolicy, Precision, Rounding, Scale};
use super::super::lift_cfg::{Denorm, ModeState};

/// The rounding and denormal controls that govern values of precision `p`.
fn group(state: ModeState, p: Precision) -> (Rounding, Denorm) {
    match p {
        Precision::Single => (state.round32, state.denorm32),
        Precision::Half | Precision::PackedHalf | Precision::Double => {
            (state.round16_64, state.denorm16_64)
        }
    }
}

/// Site metadata: rounding and output flush follow the result precision, input flush the source precision.
pub(in crate::v2) fn fp_mode(state: ModeState, out: Precision, input: Precision) -> FpMode {
    let (rounding, produced) = group(state, out);
    FpMode {
        precision: out,
        rounding,
        nan: NanPolicy::PreservePayload,
        flush_input: group(state, input).1.flush_input,
        flush_output: produced.flush_output,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: state.ieee,
        dx10_clamp: state.dx10_clamp,
    }
}

/// `(f32, f16)` input flush of a mixed-precision op's sources; `false` for a precision it does not read.
pub(super) fn mixed_input_flush(state: ModeState, single: bool, half: bool) -> (bool, bool) {
    (single && state.denorm32.flush_input, half && state.denorm16_64.flush_input)
}

/// VOP3/SDWA OMOD: 1 ×2, 2 ×4, 3 ÷2; hardware ignores it under `MODE.IEEE` or enabled output denormals.
pub(super) fn omod(bits: u8, site: &FpMode) -> Scale {
    match bits & 3 {
        _ if site.ieee || !site.flush_output => Scale::One,
        0 => Scale::One,
        1 => Scale::Two,
        2 => Scale::Four,
        _ => Scale::Half,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTRY: ModeState = ModeState::CONSOLE_ENTRY;

    fn simm(offset: u16, size: u16) -> u16 {
        (size - 1) << 11 | offset << 6 | 1
    }

    #[test]
    fn fp_mode_from_console_entry_when_no_setreg() {
        let f32m = fp_mode(ENTRY, Precision::Single, Precision::Single);
        assert!(f32m.flush_input && f32m.flush_output);
        assert_eq!(f32m.rounding, Rounding::NearestEven);
        assert!(!f32m.ieee && f32m.dx10_clamp && !f32m.legacy && !f32m.clamp);
        assert_eq!(f32m.scale, Scale::One);
        for p in [Precision::Half, Precision::PackedHalf, Precision::Double] {
            let m = fp_mode(ENTRY, p, p);
            assert!(!m.flush_input && !m.flush_output, "{p:?}");
        }
        let narrow = fp_mode(ENTRY, Precision::Single, Precision::Double);
        assert!(!narrow.flush_input && narrow.flush_output);
        let widen = fp_mode(ENTRY, Precision::Double, Precision::Single);
        assert!(widen.flush_input && !widen.flush_output);
    }

    #[test]
    fn fp_mode_follows_production_setreg_transitions() {
        let in_flush = ENTRY.setreg(simm(4, 2), 0).unwrap();
        let m = fp_mode(in_flush, Precision::Single, Precision::Single);
        assert!(m.flush_input && m.flush_output);
        let h = fp_mode(in_flush, Precision::Half, Precision::Half);
        assert!(!h.flush_input && !h.flush_output);
        let rtz = ENTRY.setreg(simm(0, 2), 3).unwrap();
        assert_eq!(fp_mode(rtz, Precision::Single, Precision::Single).rounding, Rounding::Zero);
        assert_eq!(fp_mode(rtz, Precision::Half, Precision::Half).rounding, Rounding::NearestEven);
        let ieee = ENTRY.setreg(simm(8, 2), 0b10).unwrap();
        let m = fp_mode(ieee, Precision::Single, Precision::Single);
        assert!(m.ieee && !m.dx10_clamp);
    }

    #[test]
    fn omod_decodes_all_four_scales() {
        let site = fp_mode(ENTRY, Precision::Single, Precision::Single);
        assert_eq!([0, 1, 2, 3].map(|b| omod(b, &site)), [Scale::One, Scale::Two, Scale::Four, Scale::Half]);
    }

    #[test]
    fn omod_is_ignored_under_ieee_or_enabled_output_denormals() {
        let ieee = fp_mode(ENTRY.setreg(simm(9, 1), 1).unwrap(), Precision::Single, Precision::Single);
        let keep_out = fp_mode(ENTRY.setreg(simm(5, 1), 1).unwrap(), Precision::Single, Precision::Single);
        let keep_in = fp_mode(ENTRY.setreg(simm(4, 1), 1).unwrap(), Precision::Single, Precision::Single);
        let half = fp_mode(ENTRY, Precision::Half, Precision::Half);
        for bits in 0..4 {
            for ignored in [&ieee, &keep_out, &half] {
                assert_eq!(omod(bits, ignored), Scale::One);
            }
        }
        assert_eq!(omod(1, &keep_in), Scale::Two, "input denormals leave OMOD active");
    }

    #[test]
    fn mixed_input_flush_splits_f32_and_f16_sources() {
        assert_eq!(mixed_input_flush(ENTRY, true, true), (true, false), "0xC0 flushes f32 inputs only");
        let keep = ENTRY.setreg(simm(4, 2), 3).unwrap();
        assert_eq!(mixed_input_flush(keep, true, true), (false, false));
        let flush16 = ENTRY.setreg(simm(6, 2), 0).unwrap();
        assert_eq!(mixed_input_flush(flush16, true, true), (true, true));
        assert_eq!(mixed_input_flush(flush16, false, true), (false, true), "absent f32 sources never flush");
        assert_eq!(mixed_input_flush(ENTRY, true, false), (true, false));
    }
}
