//! Host lowering of the `Threads` route.
use crate::v2::contracts::{Phase, V2Error, WaveModel, refuse};
use crate::v2::host::HostModule;
use crate::v2::ir::{HostOp, MaskOp, Op, ValueId};
use crate::v2::wave::dependence::own_lane;

/// Each `mbcnt` of all lanes becomes the thread's own lane number, which no mask or subgroup is asked for.
pub(super) fn lower_own_lanes(host: &mut HostModule) -> Result<bool, V2Error> {
    if host.model != WaveModel::Threads {
        return Ok(false);
    }
    let m = &host.module;
    let own: Vec<usize> = (0..m.values.len())
        .filter(|&i| matches!(m.values[i].op, Op::Mask(MaskOp::Mbcnt { .. }, _)) && own_lane(m, ValueId(i as u32)))
        .collect();
    for &i in &own {
        if host.module.values[i].guard.is_some() {
            return Err(refuse(Phase::Wave, "guarded lane number in a thread module"));
        }
        host.module.values[i].op = Op::Host(HostOp::GuestLaneId { half: 0 });
    }
    Ok(!own.is_empty())
}
