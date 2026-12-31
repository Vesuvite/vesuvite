use super::{
    record_leaves::RecordLeaves,
    places::Places,
    raw_buffer::RawState,
    run,
    tests::{certified, ctx_of, native_host, seal_meta},
};
use crate::v2::host::SliceOwner;
use crate::v2::ir::{Op, Ty, Width};
use crate::v2::wave::build::Build;

#[test]
fn negative_constant_with_zero_offset_is_out_of_bounds() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let offset = b.value(0, Ty::U32, Op::Bits(0));
    let mut host = native_host(b);
    let mut places = Places::default();
    let (_, fits) = RawState::default()
        .emitter(&mut host, &mut places, &mut RecordLeaves::default(), offset, false)
        .byte_offset(Some(offset), None, -36, SliceOwner::Shared);
    let block = &mut host.module.blocks[0];
    let at = block.instructions.len() - 1;
    block
        .instructions
        .splice(at..at, places.made_before(offset).iter().copied());
    host.verify().unwrap();

    let fits = &host.module.values[fits
        .expect("negative offset requires a bounds result")
        .index()];
    assert_eq!(fits.ty, Ty::BOOL);
    assert_eq!(fits.op, Op::Bits(0));
}

#[test]
fn lowering_sets_completion_flag_without_descriptors() {
    let (execution, plan) = certified();
    let mut host = native_host(Build::cs(Width::W32, [32, 1, 1]));
    seal_meta(&mut host);
    host.verify().unwrap();
    let ctx = ctx_of(&execution, &plan, host.module.values.len());

    assert!(run(&mut host, &ctx).unwrap().is_identity());
    assert!(host.lowering_meta.desc_lowered);
    host.verify().unwrap();
}

#[test]
fn u32_range_tracks_mul24_mad24_logical_index_and_folds_nested_const_offset() {
    use super::range::u32_range;
    use crate::v2::ir::{Args, HostOp, IntOp};
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let idx = b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half: 0 }));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let m24 = b.value(0, Ty::U32, Op::Int(IntOp::Mul24 { signed: false }, Args::new(&[idx, k16])));
    let mad24 = b.value(0, Ty::U32, Op::Int(IntOp::Mad24 { signed: false }, Args::new(&[idx, k16, k8])));
    let add_k = b.value(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[m24, k8])));
    let mut host = native_host(b);

    let r_idx = u32_range(&host, idx);
    assert_eq!((r_idx.lo, r_idx.hi), (0, 63));
    let r_m24 = u32_range(&host, m24);
    assert_eq!((r_m24.lo, r_m24.hi, r_m24.possible_ones & 15), (0, 63 * 16, 0));
    let r_mad = u32_range(&host, mad24);
    assert_eq!((r_mad.lo, r_mad.hi, r_mad.possible_ones & 7), (8, 63 * 16 + 8, 0));

    let mut places = Places::default();
    let (byte, fits) = RawState::default()
        .emitter(&mut host, &mut places, &mut RecordLeaves::default(), add_k, false)
        .byte_offset(Some(add_k), None, 4, SliceOwner::Shared);
    assert!(fits.is_none(), "bounded nested add+const needs no wrap check");
    let Op::Int(IntOp::Add, a) = &host.module.values[byte.index()].op else {
        panic!("expected single folded Add(m24, 12)");
    };
    assert_eq!(a.as_slice()[0], m24);
    assert_eq!(host.module.values[a.as_slice()[1].index()].op, Op::Bits(12));
}

/// The start cut from a record's word is known to be below 16, whatever kind of read the word is; the word itself can be anything.
#[test]
fn the_start_of_a_record_is_below_16_and_its_word_is_unknown() {
    use super::range::{U32Range, u32_range};
    use crate::v2::ir::{Args, HostField, HostOp, IntOp, PushKey};
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let [k20, k15] = [20, 15].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let words = [
        HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 0 } },
        HostOp::HostBlockAddress { field: HostField::FaultRingSize },
        HostOp::TableWord { slot: 0, entry: 1, word: 4 },
        HostOp::HeapWord { base, index: k20, word: 4 },
    ];
    let cut = words.map(|op| {
        let word = b.value(0, Ty::U32, Op::Host(op));
        let high = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[word, k20])));
        (word, b.value(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[high, k15]))))
    });
    let host = native_host(b);
    for (word, start) in cut {
        assert_eq!(u32_range(&host, word), U32Range::TOP);
        assert_eq!(u32_range(&host, start), U32Range { lo: 0, hi: 15, possible_ones: 15 });
    }
}

/// Only what is made from a carrier alone moves to the entry when a second block asks for it. A pick hangs on its index too.
#[test]
fn a_pick_asked_for_in_two_blocks_stays_out_of_the_entry() {
    use super::places::LeafCx;
    use crate::v2::host::DescFlags;
    use crate::v2::ir::{HandleKey, HostField, HostOp};
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let base = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let index = b.value(0, Ty::U32, Op::Bits(3));
    let mut host = native_host(b);
    seal_meta(&mut host);
    let pick = HostOp::HeapWord { base, index, word: 4 };
    let handle = HostOp::BindHandle { slot: index, key: HandleKey::Sampler };
    for (op, carrier, ty, moves) in [(pick, base, Ty::U32, false), (handle, index, Ty::Desc(crate::v2::ir::DescKind::Sampler), true)] {
        let mut places = Places::with_entry_carrier(carrier);
        let [first, second] = [1, 2].map(|block| {
            places.start_block(block);
            LeafCx::at(&mut host, &mut places, if block == 1 { base } else { index }).cached(ty, op, SliceOwner::Shared, DescFlags::NONE)
        });
        assert_eq!(first == second, moves, "{op:?}");
        assert_eq!(places.made_at_entry().is_empty(), !moves, "{op:?}");
    }
}
