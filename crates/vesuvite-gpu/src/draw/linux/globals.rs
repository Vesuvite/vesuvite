//! Which layer globals a stage declares.

use vesuvite_shader::emit::sites::SLOT_RT_COUNTS;
use vesuvite_shader::emit::{
    HostShader, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
};

use crate::rt::SLOT_POOL;

/// The layer globals a stage reads, one bit each: root SRVs `t252..t255` and root UAVs `u252..u254` in space 1.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct DeclaredGlobals(u8);

impl DeclaredGlobals {
    pub(super) const TABLES: u8 = 1 << 0;
    pub(super) const SHIFTS: u8 = 1 << 1;
    pub(super) const MEMORY: u8 = 1 << 2;
    pub(super) const STRIDES: u8 = 1 << 3;
    pub(super) const RT_COUNTS: u8 = 1 << 4;
    pub(super) const FAULTS: u8 = 1 << 5;
    pub(super) const POOL: u8 = 1 << 6;

    /// The stage reads title memory, so the bind needs the memory directory and its fault log.
    pub(super) fn needs_memory(self) -> bool {
        self.0 & (Self::MEMORY | Self::FAULTS) != 0
    }

    /// The globals `host` declares; SRV and UAV slot numbers overlap, so each list is read on its own.
    pub(super) fn of_stage(host: &HostShader) -> Self {
        let srvs = host.root_srvs.iter().map(|&s| match s {
            SLOT_TABLES => Self::TABLES,
            SLOT_SHIFTS => Self::SHIFTS,
            SLOT_MEMORY => Self::MEMORY,
            SLOT_STRIDES => Self::STRIDES,
            _ => 0,
        });
        let uavs = host.root_uavs.iter().map(|&u| match u {
            SLOT_RT_COUNTS => Self::RT_COUNTS,
            SLOT_FAULTS => Self::FAULTS,
            SLOT_POOL => Self::POOL,
            _ => 0,
        });
        Self(srvs.chain(uavs).fold(0, |bits, bit| bits | bit))
    }
}

#[cfg(test)]
mod tests {
    use vesuvite_shader::HwStage;
    use vesuvite_shader::emit::sites::SLOT_RTAS;

    use super::*;

    fn shader(srvs: &[u8], uavs: &[u8]) -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: srvs.to_vec(),
            root_uavs: uavs.to_vec(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    #[test]
    fn mask_reads_layer_slots_from_srv_and_uav_lists_separately() {
        let srv = DeclaredGlobals::of_stage(&shader(
            &[SLOT_TABLES, SLOT_SHIFTS, SLOT_MEMORY, SLOT_STRIDES],
            &[],
        ));
        assert_eq!(
            srv,
            DeclaredGlobals(
                DeclaredGlobals::TABLES
                    | DeclaredGlobals::SHIFTS
                    | DeclaredGlobals::MEMORY
                    | DeclaredGlobals::STRIDES
            )
        );
        let uav =
            DeclaredGlobals::of_stage(&shader(&[], &[SLOT_RT_COUNTS, SLOT_FAULTS, SLOT_POOL]));
        assert_eq!(
            uav,
            DeclaredGlobals(
                DeclaredGlobals::RT_COUNTS | DeclaredGlobals::FAULTS | DeclaredGlobals::POOL
            )
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[252], &[])),
            DeclaredGlobals(DeclaredGlobals::TABLES),
            "t252 is tables"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[], &[252])),
            DeclaredGlobals(DeclaredGlobals::RT_COUNTS),
            "u252 is ray counts"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[253], &[])),
            DeclaredGlobals(DeclaredGlobals::SHIFTS),
            "t253 is shifts"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[], &[253])),
            DeclaredGlobals(DeclaredGlobals::FAULTS),
            "u253 is faults"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[254], &[])),
            DeclaredGlobals(DeclaredGlobals::MEMORY),
            "t254 is memory"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[], &[254])),
            DeclaredGlobals(DeclaredGlobals::POOL),
            "u254 is the pool"
        );
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&[], &[255])),
            DeclaredGlobals::default(),
            "u255 is no global"
        );
        assert!(srv.needs_memory() && uav.needs_memory());
        assert!(!DeclaredGlobals(DeclaredGlobals::TABLES | DeclaredGlobals::POOL).needs_memory());
    }

    #[test]
    fn title_root_slots_and_rtas_slots_declare_nothing() {
        let rtas: Vec<u8> = (SLOT_RTAS..SLOT_RTAS + vesuvite_shader::emit::sites::RTAS_VIEWS).collect();
        let mut srvs = vec![0, 1, 5, 63, 200, 247];
        srvs.extend(&rtas);
        let mut uavs = vec![0, 7, 64, 247];
        uavs.extend(&rtas);
        assert_eq!(
            DeclaredGlobals::of_stage(&shader(&srvs, &uavs)),
            DeclaredGlobals::default()
        );
    }
}
