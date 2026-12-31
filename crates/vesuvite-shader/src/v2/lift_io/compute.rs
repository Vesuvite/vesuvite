//! D: compute and system-value inputs.
use super::super::contracts::{Phase, V2Error, refuse};
use super::super::ir::{SysValue, Ty};
use super::super::lift_cfg::Skeleton;
use super::{AbiReg, Entry, EntryAbi, SiteInfo, fill_barrier, layout_user_sgprs, refuse_at};
use crate::{ComputeIo, HwStage, NativeProgram};

/// What a user SGPR outside the root layout holds: nothing the host fills, so a live read refuses.
pub(super) const UNLAID_USER_SGPR: &str = "user SGPR outside the root layout read as data";

/// [`cs_abi`] once `rsrc2`'s user SGPRs cover the root layout; the corpus never has fewer. A user SGPR the
/// layout leaves out is a deferred refusal, as v1's `Undef`: unread or stale-only reads are discharged.
pub(super) fn cs_abi_checked(native: &NativeProgram, io: &ComputeIo) -> Result<EntryAbi, V2Error> {
    if io.user_sgprs() < layout_user_sgprs(native)? {
        return Err(refuse(
            Phase::Lift,
            "CS user SGPR count disagrees with the layout",
        ));
    }
    let mut abi = cs_abi(io)?;
    let mut laid_mask = 0u64;
    for rp in &native.layout {
        for k in 0..rp.sgprs {
            let idx = u32::from(rp.user_data) + k;
            if idx < 64 {
                laid_mask |= 1u64 << idx;
            }
        }
    }
    if laid_mask != 0 {
        for n in 0..io.user_sgprs() {
            if (laid_mask >> n) & 1 == 0 {
                abi.refused(AbiReg::Sgpr(u16::from(HwStage::Cs.user_sgpr(n))), UNLAID_USER_SGPR);
            }
        }
    }
    Ok(abi)
}

/// Thread ids in `v0..`, group ids and group info in the SGPRs after the user data.
pub(super) fn cs_abi(io: &ComputeIo) -> Result<EntryAbi, V2Error> {
    let mut abi = EntryAbi::user_sgprs(HwStage::Cs, io.user_sgprs(), None);
    let (ids, info) = io.system_sgprs();
    for (c, sgpr) in ids.into_iter().enumerate() {
        if let Some(sgpr) = sgpr {
            abi.sys(AbiReg::Sgpr(u16::from(sgpr)), Ty::U32, SysValue::WorkgroupId(c as u8));
        }
    }
    if let Some(sgpr) = info {
        abi.sys(AbiReg::Sgpr(u16::from(sgpr)), Ty::U32, SysValue::GroupInfo);
    }
    if io.rsrc2 & 1 != 0 {
        let scratch = u16::from(io.initialized_sgprs()) - 1;
        abi.set(AbiReg::Sgpr(scratch), Entry::Refuse("scratch wave offset"));
    }
    for c in 0..io.thread_id_vgprs() {
        abi.sys(AbiReg::Vgpr(u16::from(c)), Ty::U32, SysValue::LocalId(c));
    }
    Ok(abi)
}

pub(super) fn lift_cs(s: &mut Skeleton, sites: &[SiteInfo]) -> Result<(), V2Error> {
    for site in sites {
        match site.name {
            "s_barrier" => fill_barrier(s, site)?,
            _ => {
                return Err(refuse_at(
                    site.offset,
                    "compute instruction not owned by interfaces",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::ir::{IoOp, Op, Ty};
    use super::super::super::lift_cfg::Owner;
    use super::super::tests::{SiteBuild, module, native, raw, skeleton};
    use super::super::*;
    use crate::{ComputeIo, StageIo};

    const S_BARRIER: u32 = 0xbf8a_0000;

    fn cs() -> NativeProgram {
        native(
            HwStage::Cs,
            StageIo::Cs(ComputeIo {
                rsrc2: 1 << 11,
                threads: [64, 1, 1],
            }),
        )
    }

    #[test]
    fn barrier_has_no_lane_gate() {
        let n = cs();
        let (s, ids) = skeleton(
            module(HwStage::Cs, &[]),
            &[S_BARRIER],
            &[SiteBuild {
                inst: 0,
                uses: vec![],
                defs: &[],
                effects: &[Owner::D],
            }],
        );
        let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
        let slot = s.site(ids[0]).unwrap().effects[0].value;
        let m = s.seal().unwrap();
        let Op::Io(io) = &m.values[slot.index()].op else {
            panic!("barrier effect");
        };
        assert!(matches!(io.op, IoOp::Barrier { .. }));
        assert!(m.values[slot.index()].op.traits().wave_level);
        assert_ne!(io.lanes.0, m.blocks[0].exec.0, "never gated on EXEC");
        assert_eq!(
            m.values[io.lanes.0.index()].op,
            Op::Mask(super::super::super::ir::MaskOp::Launch, Args::new(&[]))
        );
        assert_eq!(m.values[io.lanes.0.index()].ty, Ty::Mask);
    }

    #[test]
    fn user_sgprs_below_the_root_layout_refuse() {
        let table = |user_data| crate::RootParam {
            root: crate::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: 0,
        };
        let io = |user_sgprs: u32| ComputeIo {
            rsrc2: user_sgprs << 1,
            threads: [64, 1, 1],
        };
        let mut n = cs();
        n.layout = vec![table(0), table(4)];
        let abi = super::cs_abi_checked(&n, &io(5)).unwrap();
        assert_eq!(
            abi.len(),
            super::cs_abi(&io(5)).unwrap().len(),
            "a covered layout changes nothing"
        );
        for under in [0, 4] {
            let r = super::cs_abi_checked(&n, &io(under)).unwrap_err();
            assert!(
                format!("{r:?}").contains("CS user SGPR count disagrees with the layout"),
                "{r:?}"
            );
        }
        assert!(super::cs_abi_checked(&n, &io(6)).is_ok());
    }

    #[test]
    fn user_sgprs_outside_the_root_layout_are_deferred_refusals() {
        // 1250's RT layout: table 0 at dword 4, table 1 at 5, the resource heap at 6; the shader reads s3 too.
        let root = |root, user_data, slot| crate::RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot,
        };
        let mut n = cs();
        n.layout = vec![
            root(crate::RootType::Table, 4, 0),
            root(crate::RootType::Table, 5, 1),
            root(crate::RootType::ResourceHeap, 6, 0),
        ];
        let io = ComputeIo { rsrc2: 7 << 1, threads: [64, 1, 1] };
        let abi = super::cs_abi_checked(&n, &io).unwrap();
        let op = |s: u16| match abi.value(AbiReg::Sgpr(s)).unwrap() {
            Some(v) => v.single_op().expect("a single-op entry"),
            None => panic!("s{s} is a user SGPR"),
        };
        for s in 0..4u16 {
            assert_eq!(op(s), (Ty::U32, Op::Refused(super::UNLAID_USER_SGPR)), "s{s} is outside the layout");
        }
        for s in 4..7u8 {
            assert_eq!(op(u16::from(s)), (Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(s))));
        }
        let bare = super::cs_abi_checked(&cs(), &io).unwrap();
        assert!(
            matches!(bare.value(AbiReg::Sgpr(3)).unwrap(), Some(v) if v.single_op() == Some((Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(3))))),
            "a module without a layout keeps its raw user SGPRs"
        );
    }

    #[test]
    fn non_interface_compute_sites_refuse() {
        let n = cs();
        let (s, _) = skeleton(
            module(HwStage::Cs, &[]),
            &[0xbf80_0000],
            &[SiteBuild {
                inst: 0,
                uses: vec![],
                defs: &[],
                effects: &[Owner::D],
            }],
        );
        assert!(LiftIo.lift(&raw(&n, &[]), s).is_err());
    }
}
