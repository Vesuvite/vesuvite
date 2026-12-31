//! Counts the pixel translations whose console depth state the host tests late.
use std::sync::atomic::{AtomicU64, Ordering};

use vesuvite_shader::{DepthUndeclared, TranslationIdentity};

static LATE: [AtomicU64; DepthUndeclared::ALL.len()] = [const { AtomicU64::new(0) }; DepthUndeclared::ALL.len()];

/// Counts a served translation, translated or read back, and returns its cause's count; warns at the first and at every doubling.
pub(super) fn note(identity: &TranslationIdentity) -> Option<(DepthUndeclared, u64)> {
    let cause = identity.execution.depth.undeclared()?;
    let count = LATE[cause as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        tracing::warn!(cause = cause.name(), count, "pixel programs: console depth state not declared, tested late");
    }
    Some((cause, count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::{DbShaderControl, DepthPlan, HwStage};

    #[test]
    fn only_undeclared_states_are_counted_under_their_cause() {
        let mut opts = vesuvite_shader::emit_spirv::SpirvOptions::default();
        opts.host_wave = Some(vesuvite_shader::v2::ir::Width::W32);
        opts.interface = Some(vesuvite_shader::ShaderInterface::Records { k_high: 0 });
        let mut id = super::super::test_support::fixture_v2(&opts, |_| {}).unwrap().translation_identity.unwrap();
        let mut noted = |quad| {
            id.execution.depth = DepthPlan::of(HwStage::Ps, DbShaderControl(1 << 12), quad);
            note(&id)
        };
        let (cause, first) = noted(true).unwrap();
        assert_eq!(cause, DepthUndeclared::QuadMask);
        assert_eq!(noted(false), None);
        assert!(noted(true).unwrap().1 > first);
    }
}
