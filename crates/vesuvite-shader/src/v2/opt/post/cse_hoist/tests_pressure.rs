use super::pressure::{OpCost, SpanScratch};
use super::tests::{
    Diamond, LoopCfg, block_of, certified_native, make_chain, make_diamond, make_loop, native_host, pushed_word,
    record_cuts, run_budget, run_default, slot_in, start_in,
};
use super::*;
use crate::v2::cfg::Terminator;
use crate::v2::host::{HostModule, Image, PostRemap};
use crate::v2::ir::{
    DescKind, HandleKey, HostField, HostOp, HostTexel, IntOp, Op, Ty, ValueId, Width,
};
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static TEST_NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn analyze_pressure(host: &HostModule) -> (Dominance, CfgInfo, PressureModel) {
    host.verify().unwrap();
    let (e, plan) = certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &TEST_NO_UNIFORMITY, 0);
    let dom = Dominance::forward(&host.module);
    let cfg = CfgInfo::compute(&host.module, &dom);
    let pressure = PressureModel::analyze(host, &ctx, &dom, &cfg);
    (dom, cfg, pressure)
}

fn zero_budget() -> PressureBudget {
    PressureBudget {
        max_uniform_live_dwords: 0,
        max_varying_live_dwords: 0,
        max_uniform_hoist_delta_dwords: 0,
        max_varying_hoist_delta_dwords: 0,
        cheap_max_uniform_live_dwords: 0,
        cheap_max_varying_live_dwords: 0,
        cheap_max_span_blocks: 0,
        expensive_max_span_blocks: 0,
        max_cross_block_hoists: 0,
        max_ro_load_dom_dist_uniform: 0,
        max_ro_load_dom_dist_varying: 0,
    }
}

fn add_live_pressure(b: &mut Build, def_blk: usize, use_blk: usize, seed: ValueId, count: u32) {
    let mut live = Vec::with_capacity(count as usize);
    for i in 1..=count {
        let k = b.value(def_blk, Ty::U32, Op::Bits(u64::from(i + 100)));
        let v = b.value(def_blk, Ty::U32, Op::Int(IntOp::Xor, args(&[seed, k])));
        live.push(v);
    }
    let mut acc = live[0];
    for &v in &live[1..] {
        acc = b.value(use_blk, Ty::U32, Op::Int(IntOp::Or, args(&[acc, v])));
    }
    b.effect(use_blk, |a| lds_store(a, acc, seed));
}

fn assert_sibling_hoisted_and_csed(
    host: &HostModule,
    remap: &PostRemap,
    a: ValueId,
    b: ValueId,
    target_block: usize,
) -> ValueId {
    let sa = remap.get(a).expect("first sibling resolved");
    let sb = remap.get(b).expect("second sibling resolved");
    assert_eq!(sa, sb, "siblings must CSE into one value");
    let expected = if remap.kept(a).is_some() {
        (Image::Kept(sa), Image::Replaced(sa))
    } else {
        (Image::Replaced(sa), Image::Kept(sa))
    };
    assert_eq!((remap.image(a), remap.image(b)), expected);
    assert_eq!(block_of(host, sa), Some(target_block), "survivor must be hoisted to target block");
    sa
}

#[test]
fn entry_invariants_duplicated_in_sibling_branches_hoist_to_entry_and_cse() {
    let Diamond { mut b, yes, no, .. } = make_diamond(Width::W32);
    let table_y = b.value(yes, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 3, word: 4 }));
    let heap_y = b.value(yes, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let push_y = pushed_word(&mut b, yes, 8);
    let pick_y = b.value(yes, Ty::U32, Op::Host(HostOp::HeapWord { base: heap_y, index: push_y, word: 4 }));
    b.effect(yes, |a| lds_store(a, table_y, pick_y));

    let table_n = b.value(no, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 3, word: 4 }));
    let heap_n = b.value(no, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    let push_n = pushed_word(&mut b, no, 8);
    let pick_n = b.value(no, Ty::U32, Op::Host(HostOp::HeapWord { base: heap_n, index: push_n, word: 4 }));
    b.effect(no, |a| lds_store(a, table_n, pick_n));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);

    let kept_table = assert_sibling_hoisted_and_csed(&host, &remap, table_y, table_n, 0);
    let kept_heap = assert_sibling_hoisted_and_csed(&host, &remap, heap_y, heap_n, 0);
    let kept_push = assert_sibling_hoisted_and_csed(&host, &remap, push_y, push_n, 0);

    let entry_insts = &host.module.blocks[0].instructions;
    let header_end = entry_insts
        .iter()
        .take_while(|&&id| {
            matches!(
                host.module.values[id.index()].op,
                Op::EntryEffect | Op::EntryExec | Op::Input(_) | Op::Slot(_) | Op::Phi(_) | Op::DescriptorPhi(_)
            )
        })
        .count();
    for kept in [kept_table, kept_heap, kept_push] {
        let pos = entry_insts.iter().position(|&id| id == kept).unwrap();
        assert!(pos >= header_end, "hoisted entry invariant must stay after header prefix");
    }
}

#[test]
fn single_cold_branch_table_word_not_blindly_hoisted_to_entry() {
    let Diamond { mut b, lid, yes, no, .. } = make_diamond(Width::W32);
    let cold = b.value(yes, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 2, word: 4 }));
    b.effect(yes, |a| lds_store(a, cold, lid));
    b.effect(no, |a| lds_store(a, lid, lid));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    let kept = remap.kept(cold).unwrap();
    assert_eq!(block_of(&host, kept), Some(yes), "single cold-branch TableWord must stay in its branch");
}

#[test]
fn entry_invariant_inside_loop_hoists_under_low_pressure_and_suppresses_under_tight_budget() {
    let build = || {
        let LoopCfg { mut b, body, iv, .. } = make_loop(Width::W32);
        let words = [1, 2, 3].map(|entry| b.value(body, Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry, word: 4 })));
        for word in words {
            b.effect(body, |a| lds_store(a, iv, word));
        }
        b.close_effect_phis();
        (native_host(b), body, words)
    };

    let (mut host_lo, _body, words) = build();
    let r_lo = run_default(&mut host_lo);
    for word in words {
        assert_eq!(block_of(&host_lo, r_lo.kept(word).unwrap()), Some(0));
    }

    let (mut host_hi, body, words) = build();
    let tight = PressureBudget {
        max_uniform_live_dwords: 0,
        max_uniform_hoist_delta_dwords: 0,
        ..PressureBudget::default()
    };
    let r_hi = run_budget(&mut host_hi, tight);
    for word in words {
        assert_eq!(block_of(&host_hi, r_hi.kept(word).unwrap()), Some(body));
    }
}

#[test]
fn licm_cheap_varying_ops_hoist_under_low_pressure_and_suppress_under_high_live_or_tight_budget() {
    let build = |extra_varying_live: u32| {
        let LoopCfg { mut b, lid, body, exit, iv, .. } = make_loop(Width::W32);
        if extra_varying_live > 0 {
            add_live_pressure(&mut b, 0, exit, lid, extra_varying_live);
        }
        let k16 = b.value(0, Ty::U32, Op::Bits(16));
        let inv_addr = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k16])));
        let inv_cast = b.value(body, Ty::F32, Op::Bitcast(inv_addr));
        let addr_i = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[inv_addr, iv])));
        b.effect(body, |a| lds_store(a, addr_i, inv_cast));
        b.close_effect_phis();
        (native_host(b), body, inv_addr, inv_cast)
    };

    // 1) Low pressure: both invariant cheap ops hoist to preheader (block 0).
    let (mut host_lo, _body, inv_addr, inv_cast) = build(0);
    let r_lo = run_default(&mut host_lo);
    assert_eq!(block_of(&host_lo, r_lo.kept(inv_addr).unwrap()), Some(0));
    assert_eq!(block_of(&host_lo, r_lo.kept(inv_cast).unwrap()), Some(0));

    // 2) Realistic high varying VGPR live count (> cheap_max_varying_live_dwords = 32): suppressed.
    let (mut host_live, body2, inv_addr2, inv_cast2) = build(36);
    let r_live = run_default(&mut host_live);
    assert_eq!(block_of(&host_live, r_live.kept(inv_addr2).unwrap()), Some(body2));
    assert_eq!(block_of(&host_live, r_live.kept(inv_cast2).unwrap()), Some(body2));

    // 3) Tight PressureBudget: suppressed even with low live count.
    let (mut host_tight, body3, inv_addr3, inv_cast3) = build(0);
    let tight = PressureBudget {
        cheap_max_varying_live_dwords: 0,
        ..PressureBudget::default()
    };
    let r_tight = run_budget(&mut host_tight, tight);
    assert_eq!(block_of(&host_tight, r_tight.kept(inv_addr3).unwrap()), Some(body3));
    assert_eq!(block_of(&host_tight, r_tight.kept(inv_cast3).unwrap()), Some(body3));
}

#[test]
fn licm_expensive_descriptor_chain_hoists_under_default_and_suppresses_under_ur_ceiling() {
    let build = |extra_uniform_live: u32| {
        let LoopCfg { mut b, sgpr, body, exit, iv, .. } = make_loop(Width::W32);
        if extra_uniform_live > 0 {
            add_live_pressure(&mut b, 0, exit, sgpr, extra_uniform_live);
        }
        let hkey = HandleKey::TypedBuffer { texel: HostTexel::Float, storage: false };
        let (mask, shift) = record_cuts(&mut b);
        let heap = b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }));
        let word = b.value(body, Ty::U32, Op::Host(HostOp::HeapWord { base: heap, index: sgpr, word: 4 }));
        let slot = slot_in(&mut b, body, word, mask);
        let start = start_in(&mut b, body, word, shift);
        let blen = b.value(body, Ty::U32, Op::Host(HostOp::BufferLen { slot, ro: true }));
        let bind = b.value(body, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot, key: hkey }));
        let off = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[start, iv])));
        let ld = b.effect(body, |a| buffer_load(a, bind, off, ValueId(0), false));
        let got = b.value(body, Ty::U32, Op::Loaded(EffectId(ld)));
        b.effect(body, |a| lds_store(a, got, blen));
        b.close_effect_phis();
        (native_host(b), body, [word, slot, start, blen, bind])
    };

    // 1) Default UR/VGPR budget: entire 5-dword chain hoists out of loop to block 0.
    let (mut host_ok, _body, chain) = build(0);
    let r_ok = run_default(&mut host_ok);
    for id in chain {
        assert_eq!(block_of(&host_ok, r_ok.kept(id).unwrap()), Some(0), "chain op {id:?} should hoist out of loop");
    }

    // 2) Realistic high UR live pressure (> max_uniform_live_dwords = 48): entire chain stays in loop.
    let (mut host_ur, body_ur, chain_ur) = build(52);
    let r_ur = run_default(&mut host_ur);
    for id in chain_ur {
        assert_eq!(block_of(&host_ur, r_ur.kept(id).unwrap()), Some(body_ur), "high UR pressure suppresses hoist");
    }

    // 3) Tight max_uniform_hoist_delta_dwords = 3: the record's word, slot and start hoist, rest suppressed.
    let (mut host_delta, body_d, [word_d, slot_d, start_d, blen_d, bind_d]) = build(0);
    let tight_delta = PressureBudget {
        max_uniform_hoist_delta_dwords: 3,
        ..PressureBudget::default()
    };
    let r_delta = run_budget(&mut host_delta, tight_delta);
    for id in [word_d, slot_d, start_d] {
        assert_eq!(block_of(&host_delta, r_delta.kept(id).unwrap()), Some(0));
    }
    for id in [blen_d, bind_d] {
        assert_eq!(block_of(&host_delta, r_delta.kept(id).unwrap()), Some(body_d), "delta=3 suppresses rest of chain");
    }
}

#[test]
fn lca_sibling_descriptor_chain_hoists_and_cses_and_suppresses_under_budget_or_zero_cap() {
    let build = |extra_uniform_live: u32| {
        let Diamond { mut b, sgpr, yes, no, merge, .. } = make_diamond(Width::W32);
        let (mask, shift) = record_cuts(&mut b);
        let word = pushed_word(&mut b, 0, 8);
        if extra_uniform_live > 0 {
            add_live_pressure(&mut b, 0, merge, sgpr, extra_uniform_live);
        }
        let hkey = HandleKey::TypedBuffer { texel: HostTexel::Float, storage: false };
        let k0 = b.value(0, Ty::U32, Op::Bits(0));

        let slot_y = slot_in(&mut b, yes, word, mask);
        let start_y = start_in(&mut b, yes, word, shift);
        let bind_y = b.value(yes, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot: slot_y, key: hkey }));
        let ld_y = b.effect(yes, |a| buffer_load(a, bind_y, k0, ValueId(0), false));
        let v_y = b.value(yes, Ty::U32, Op::Loaded(EffectId(ld_y)));
        b.effect(yes, |a| lds_store(a, v_y, start_y));

        let slot_n = slot_in(&mut b, no, word, mask);
        let start_n = start_in(&mut b, no, word, shift);
        let bind_n = b.value(no, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot: slot_n, key: hkey }));
        let ld_n = b.effect(no, |a| buffer_load(a, bind_n, k0, ValueId(0), false));
        let v_n = b.value(no, Ty::U32, Op::Loaded(EffectId(ld_n)));
        b.effect(no, |a| lds_store(a, v_n, start_n));
        b.close_effect_phis();
        (native_host(b), yes, no, [slot_y, start_y, bind_y], [slot_n, start_n, bind_n])
    };

    // 1) Low pressure: hoisted to LCA (block 0) and CSE'd into one chain.
    let (mut host_ok, _, _, y_ids, n_ids) = build(0);
    let r_ok = run_default(&mut host_ok);
    for (y, n) in y_ids.into_iter().zip(n_ids) {
        assert_sibling_hoisted_and_csed(&host_ok, &r_ok, y, n, 0);
    }

    // 2) max_cross_block_hoists == 0: suppressed, both arms stay separate.
    let (mut host_cap, yes_c, no_c, y_c, n_c) = build(0);
    let cap0 = PressureBudget { max_cross_block_hoists: 0, ..PressureBudget::default() };
    let r_cap = run_budget(&mut host_cap, cap0);
    for (y, n) in y_c.into_iter().zip(n_c) {
        assert_eq!(block_of(&host_cap, r_cap.kept(y).unwrap()), Some(yes_c));
        assert_eq!(block_of(&host_cap, r_cap.kept(n).unwrap()), Some(no_c));
    }

    // 3) High UR live pressure (> max_uniform_live_dwords = 48): suppressed.
    let (mut host_hi, yes_h, no_h, y_h, n_h) = build(52);
    let r_hi = run_default(&mut host_hi);
    for (y, n) in y_h.into_iter().zip(n_h) {
        assert_eq!(block_of(&host_hi, r_hi.kept(y).unwrap()), Some(yes_h));
        assert_eq!(block_of(&host_hi, r_hi.kept(n).unwrap()), Some(no_h));
    }
}

#[test]
fn same_block_duplicate_cheap_ops_always_merge_even_under_zero_budget() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let add1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k5])));
    let add2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[k5, lid])));
    let bc1 = b.value(0, Ty::F32, Op::Bitcast(add1));
    let bc2 = b.value(0, Ty::F32, Op::Bitcast(add2));
    b.effect(0, |a| lds_store(a, add1, bc1));
    b.effect(0, |a| lds_store(a, add2, bc2));

    let mut host = native_host(b);
    let remap = run_budget(&mut host, zero_budget());
    let kept_add = remap.kept(add1).unwrap();
    let kept_bc = remap.kept(bc1).unwrap();
    assert_eq!(remap.image(add2), Image::Replaced(kept_add));
    assert_eq!(remap.image(bc2), Image::Replaced(kept_bc));
}

#[test]
fn cross_block_dominated_cheap_ops_respect_pressure_and_span_budgets() {
    let build = |chain_len: usize, extra_varying_live: u32| {
        let (mut b, lid, _) = make_chain(chain_len);
        let last = chain_len - 1;
        if extra_varying_live > 0 {
            add_live_pressure(&mut b, 0, last, lid, extra_varying_live);
        }
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let add0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
        let bc0 = b.value(0, Ty::F32, Op::Bitcast(add0));
        b.effect(0, |a| lds_store(a, add0, bc0));

        let add_last = b.value(last, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
        let bc_last = b.value(last, Ty::F32, Op::Bitcast(add_last));
        let u_last = b.value(last, Ty::U32, Op::Int(IntOp::Add, args(&[add_last, lid])));
        b.effect(last, |a| lds_store(a, u_last, bc_last));
        b.close_effect_phis();
        (native_host(b), add0, bc0, add_last, bc_last)
    };

    // 1) Low pressure, span = 3 <= cheap_max_span_blocks (4): merges across blocks.
    let (mut host_ok, add0, bc0, add_last, bc_last) = build(3, 0);
    let r_ok = run_default(&mut host_ok);
    assert_eq!(r_ok.image(add_last), Image::Replaced(r_ok.kept(add0).unwrap()));
    assert_eq!(r_ok.image(bc_last), Image::Replaced(r_ok.kept(bc0).unwrap()));

    // 2) High varying live pressure (> cheap_max_varying_live_dwords = 32): suppressed.
    let (mut host_live, _, _, add_last_l, bc_last_l) = build(3, 36);
    let r_live = run_default(&mut host_live);
    assert!(r_live.kept(add_last_l).is_some() && r_live.kept(bc_last_l).is_some());

    // 3) Tight cheap_max_varying_live_dwords: suppressed.
    let (mut host_tight, _, _, add_last_t, bc_last_t) = build(3, 0);
    let tight = PressureBudget { cheap_max_varying_live_dwords: 0, ..PressureBudget::default() };
    let r_tight = run_budget(&mut host_tight, tight);
    assert!(r_tight.kept(add_last_t).is_some() && r_tight.kept(bc_last_t).is_some());

    // 4) Span = 6 > cheap_max_span_blocks (4): suppressed even under low live pressure.
    let (mut host_span, _, _, add_last_s, bc_last_s) = build(6, 0);
    let r_span = run_default(&mut host_span);
    assert!(r_span.kept(add_last_s).is_some() && r_span.kept(bc_last_s).is_some());
}

#[test]
fn already_live_dominating_value_merges_for_free_even_above_ceiling() {
    let build = |extra_varying_live: u32| {
        let (mut b, lid, _) = make_chain(3);
        if extra_varying_live > 0 {
            add_live_pressure(&mut b, 0, 2, lid, extra_varying_live);
        }
        let k9 = b.value(0, Ty::U32, Op::Bits(9));
        let dom_add = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k9])));
        // Duplicate in block 1, while `dom_add` is already used in block 2 (live-in at 1 and 2).
        let dup_add = b.value(1, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k9])));
        b.effect(1, |a| lds_store(a, dup_add, lid));
        b.effect(2, |a| lds_store(a, dom_add, lid));
        b.close_effect_phis();
        (native_host(b), dom_add, dup_add)
    };

    // Even with zero ceilings/spans, extending an already-live value costs 0 extra dwords and succeeds.
    let (mut host_zero, dom0, dup0) = build(0);
    let r_zero = run_budget(&mut host_zero, zero_budget());
    assert_eq!(r_zero.image(dup0), Image::Replaced(r_zero.kept(dom0).unwrap()));

    // Also succeeds under realistic high live pressure (> 32 varying dwords).
    let (mut host_hi, dom1, dup1) = build(40);
    let r_hi = run_default(&mut host_hi);
    assert_eq!(r_hi.image(dup1), Image::Replaced(r_hi.kept(dom1).unwrap()));
}

#[test]
fn sparse_liveness_exact_peak_pressure_for_block_local_chains() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sgpr = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let u1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, k1])));
    let u2 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, k2])));
    let u3 = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[u1, u2])));
    let v1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    let v2 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k2])));
    let v3 = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[v1, v2])));
    b.effect(0, |a| lds_store(a, v3, u3));

    let host = native_host(b);
    let (_, _, pressure) = analyze_pressure(&host);
    assert_eq!(pressure.uniform_live(0), 2);
    assert_eq!(pressure.varying_live(0), 4);
    for v in [lid, sgpr, u1, u2, u3, v1, v2, v3] {
        assert!(!pressure.is_live_in(0, v));
    }
}

#[test]
fn sparse_liveness_exact_peak_pressure_for_cross_block_values() {
    let (mut b, lid, sgpr) = make_chain(3);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let u_a = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, k1])));
    let u_b = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[sgpr, k2])));
    let v_cross = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k1])));
    let v_local = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k3])));
    b.effect(0, |a| lds_store(a, v_local, lid));
    let u_sum = b.value(2, Ty::U32, Op::Int(IntOp::Add, args(&[u_a, u_b])));
    b.effect(2, |a| lds_store(a, v_cross, u_sum));
    b.close_effect_phis();

    let host = native_host(b);
    let (_, _, pressure) = analyze_pressure(&host);
    assert_eq!((pressure.uniform_live(0), pressure.varying_live(0)), (2, 5));
    assert_eq!((pressure.uniform_live(1), pressure.varying_live(1)), (2, 3));
    assert_eq!((pressure.uniform_live(2), pressure.varying_live(2)), (2, 3));
    for v in [u_a, u_b, v_cross] {
        assert!(!pressure.is_live_in(0, v));
        assert!(pressure.is_live_in(1, v));
        assert!(pressure.is_live_in(2, v));
    }
    for v in [lid, sgpr, v_local, u_sum] {
        assert!(!pressure.is_live_in(1, v));
        assert!(!pressure.is_live_in(2, v));
    }
}

#[test]
fn sparse_liveness_tracks_loop_back_edge_phi_arms() {
    let LoopCfg { mut b, lid, header, body, exit, iv, .. } = make_loop(Width::W32);
    let Terminator::Jump(body_edge) = b.m.blocks[body].terminator else {
        panic!("expected jump from loop body to continuing block");
    };
    let cont = body_edge.to.0;
    let k7 = b.value(0, Ty::U32, Op::Bits(7));
    let init_acc = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k7])));
    let acc = b.phi(header, Ty::U32);
    let acc_body = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[acc, lid])));
    b.set_phi(acc, vec![(edge_id(0, 0), init_acc), (edge_id(cont, 0), acc_body)]);
    b.effect(exit, |a| lds_store(a, acc, iv));
    b.close_effect_phis();

    let host = native_host(b);
    let (_, _, pressure) = analyze_pressure(&host);
    assert!(pressure.is_live_in(cont, acc_body));
    assert!(!pressure.is_live_in(body, acc_body));
    assert!(!pressure.is_live_in(header, acc_body));
    assert!(!pressure.is_live_in(exit, acc_body));
    assert!(!pressure.is_live_in(0, init_acc));
    assert!(!pressure.is_live_in(header, init_acc));
    assert!(pressure.is_live_in(header, lid));
    assert!(pressure.is_live_in(body, lid));
    assert!(pressure.is_live_in(cont, lid));
    assert!(!pressure.is_live_in(exit, lid));
    assert!(pressure.is_live_in(body, iv));
    assert!(pressure.is_live_in(cont, iv));
    assert!(pressure.is_live_in(exit, iv));
    assert!(pressure.is_live_in(body, acc));
    assert!(!pressure.is_live_in(cont, acc));
    assert!(pressure.is_live_in(exit, acc));
    assert_eq!(pressure.varying_live(0), 4);
    assert_eq!(pressure.varying_live(header), 6);
    assert_eq!(pressure.varying_live(body), 5);
    assert_eq!(pressure.varying_live(cont), 5);
}

#[test]
fn sparse_liveness_extends_previously_block_local_value_and_updates_is_live_in() {
    let (mut b, lid, _) = make_chain(3);
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let v_local = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k5])));
    b.effect(0, |a| lds_store(a, v_local, lid));
    b.effect(2, |a| lds_store(a, lid, lid));
    b.close_effect_phis();

    let host = native_host(b);
    let (dom, cfg, mut pressure) = analyze_pressure(&host);
    let mut scratch = SpanScratch::new(host.module.blocks.len());
    assert!(!pressure.is_live_in(1, v_local));
    assert!(!pressure.is_live_in(2, v_local));
    let before = (pressure.varying_live(0), pressure.varying_live(1), pressure.varying_live(2));

    let span = cfg.collect_span(&dom, 0, &[2], None, &mut scratch);
    assert!(pressure.can_extend(v_local, OpCost::Cheap, span, false, &PressureBudget::default()));
    pressure.record_extend(v_local, span);

    assert!(!pressure.is_live_in(0, v_local));
    assert!(pressure.is_live_in(1, v_local));
    assert!(pressure.is_live_in(2, v_local));
    assert_eq!(pressure.varying_live(0), before.0);
    assert_eq!(pressure.varying_live(1), before.1 + 1);
    assert_eq!(pressure.varying_live(2), before.2 + 1);
    assert!(pressure.can_extend(v_local, OpCost::Cheap, span, false, &zero_budget()));
    pressure.record_extend(v_local, span);
    assert_eq!(pressure.varying_live(1), before.1 + 1);
    assert_eq!(pressure.varying_live(2), before.2 + 1);
}

#[test]
fn collect_span_bounded_early_outs_on_new_and_accepts_already_live() {
    let (mut b, lid, _) = make_chain(10);
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let v_new = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k1])));
    let v_live = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k2])));
    let v_partial = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, k3])));
    b.effect(0, |a| lds_store(a, v_new, lid));
    b.effect(4, |a| lds_store(a, v_partial, lid));
    b.effect(9, |a| lds_store(a, v_live, lid));
    b.close_effect_phis();

    let host = native_host(b);
    let (dom, cfg, pressure) = analyze_pressure(&host);
    let mut scratch = SpanScratch::new(host.module.blocks.len());
    for blk in 1..=9 {
        assert!(!pressure.is_live_in(blk, v_new));
        assert!(pressure.is_live_in(blk, v_live));
    }

    let aborted = cfg.collect_span_bounded(
        &dom,
        0,
        &[9],
        None,
        4,
        |blk| blk != 0 && !pressure.is_live_in(blk, v_new),
        &mut scratch,
    );
    assert!(aborted.is_none());
    assert_eq!(scratch.blocks.len(), 5);

    let partial = cfg.collect_span_bounded(
        &dom,
        0,
        &[9],
        None,
        4,
        |blk| blk != 0 && !pressure.is_live_in(blk, v_partial),
        &mut scratch,
    );
    assert!(partial.is_none());

    let late_new = cfg.collect_span_bounded(&dom, 0, &[9], None, 4, |blk| blk == 2, &mut scratch);
    assert!(late_new.is_none());
    assert_eq!(scratch.blocks.len(), 8);

    let accepted_live = cfg
        .collect_span_bounded(
            &dom,
            0,
            &[9],
            None,
            4,
            |blk| blk != 0 && !pressure.is_live_in(blk, v_live),
            &mut scratch,
        )
        .expect("already-live value must not abort past max_span");
    assert_eq!(accepted_live.len(), 10);
    assert!(pressure.can_extend(v_live, OpCost::Cheap, accepted_live, false, &zero_budget()));

    let exact_limit = cfg
        .collect_span_bounded(
            &dom,
            0,
            &[9],
            None,
            10,
            |blk| blk != 0 && !pressure.is_live_in(blk, v_new),
            &mut scratch,
        )
        .expect("span equal to max_span must succeed");
    assert_eq!(exact_limit.len(), 10);
}
