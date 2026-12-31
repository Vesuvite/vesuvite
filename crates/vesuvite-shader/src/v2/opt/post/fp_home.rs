use super::rows::Rows;
use super::{PostCtx, PostPinned};
use crate::v2::cfg::Terminator;
use crate::v2::contracts::{Phase, V2Error, WaveModel};
use crate::v2::host::{HostModule, HostRemap, SliceOwner};
use crate::v2::ir::{
    EffectId, FxMap, HostOp, ImageOp, MemAccess, MemOp, MemSpace, Module, Op, Scalar, Ty, Value,
    ValueId,
};
use crate::v2::pass::PassSpec;

#[allow(dead_code, reason = "referenced by fp_lower tests")]
pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::fp_home", Phase::Wave);

fn owner(host: &HostModule, v: ValueId) -> SliceOwner { host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner) }

fn slice_safe(host: &HostModule, dst_owner: SliceOwner, src: ValueId) -> bool {
    let s = owner(host, src);
    s == SliceOwner::Shared || s == dst_owner
}

fn is_phi(op: &Op) -> bool { matches!(op, Op::Phi(_) | Op::DescriptorPhi(_)) }

fn arms_of(values: &[Value], i: usize) -> Vec<ValueId> {
    let mut xs: Vec<ValueId> = match &values[i].op {
        Op::Select { yes, no, .. } => vec![*yes, *no],
        Op::Phi(arms) => arms.iter().map(|(_, a)| *a).filter(|a| a.index() != i).collect(),
        Op::Host(
            HostOp::SubgroupBroadcast { value, .. }
            | HostOp::SubgroupBroadcastFirst { value }
            | HostOp::Shuffle { value, .. },
        ) => vec![*value],
        _ => Vec::new(),
    };
    xs.sort_unstable();
    xs.dedup();
    xs
}

fn f32_src(host: &HostModule, placed: &[Option<(usize, usize)>], dst_i: usize, arm: ValueId) -> Option<ValueId> {
    let Op::Bitcast(s) = &host.module.values.get(arm.index())?.op else { return None };
    let s = *s;
    let sv = host.module.values.get(s.index())?;
    (sv.ty == Ty::F32
        && placed.get(s.index()).copied().flatten().is_some()
        && slice_safe(host, owner(host, ValueId(dst_i as u32)), s))
    .then_some(s)
}

fn mem_load_f32_ty(a: &MemAccess) -> Option<Ty> {
    let ok = matches!(
        a.op,
        MemOp::Load | MemOp::Image(ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::Load { .. })
    );
    if !ok || a.flags.byte || a.flags.d16 || a.flags.tfe || a.flags.lwe { return None; }
    match a.result? {
        Ty::U32 => Some(Ty::F32),
        Ty::V(Scalar::U32, n @ 2..=4) => Some(Ty::V(Scalar::F32, n)),
        _ => None,
    }
}

fn fill_placed(m: &Module, placed: &mut Vec<Option<(usize, usize)>>) {
    placed.resize(m.values.len(), None);
    placed.fill(None);
    for (bi, blk) in m.blocks.iter().enumerate() {
        for (pi, &id) in blk.instructions.iter().enumerate() {
            if let Some(slot) = placed.get_mut(id.index()) { *slot = Some((bi, pi)); }
        }
    }
}

fn f32_direct(m: &Module, pinned: &PostPinned, u: usize) -> bool {
    let v = &m.values[u];
    !pinned.is_kept(ValueId(u as u32)) && v.ty == Ty::F32 && matches!(v.op, Op::Bitcast(_))
}

fn build_use_info(m: &Module, placed: &[Option<(usize, usize)>]) -> (Rows, Vec<bool>) {
    let n = m.values.len();
    let mut users: Vec<(u32, u32)> = Vec::with_capacity(2 * n);
    for (i, v) in m.values.iter().enumerate() {
        if placed[i].is_none() { continue; }
        v.op.for_each_operand(|x| {
            let xi = x.index();
            if xi != i && xi < n && placed[xi].is_some() { users.push((x.0, i as u32)); }
        });
    }
    let mut term_used = vec![false; n];
    for b in &m.blocks {
        if let Terminator::Switch { selector, .. } = &b.terminator
            && let Some(slot) = term_used.get_mut(selector.index())
        {
            *slot = true;
        }
    }
    (Rows::of(n, &users), term_used)
}

fn hoist_typed(
    host: &mut HostModule,
    placed: &[Option<(usize, usize)>],
    before_inst: &mut [Option<ValueId>],
    dirty: &mut [bool],
    idx: usize,
    ty: Ty,
    op: Op,
) -> ValueId {
    let (offset, guard) = (host.module.values[idx].offset, host.module.values[idx].guard);
    let o = owner(host, ValueId(idx as u32));
    let fid = super::alloc_value(host, Value { offset, ty, op, guard }, o);
    host.module.values[idx].op = Op::Bitcast(fid);
    host.module.values[idx].guard = None;
    before_inst[idx] = Some(fid);
    if let Some((bi, _)) = placed[idx] { dirty[bi] = true; }
    fid
}

fn home_loads(host: &mut HostModule, pinned: &PostPinned, placed: &[Option<(usize, usize)>]) -> bool {
    let old_len = host.module.values.len();
    let mut loads_of: FxMap<usize, Vec<usize>> = FxMap::default();
    let mut has_cand = false;
    for (i, v) in host.module.values.iter().enumerate() {
        if let Op::Loaded(EffectId(eff)) = &v.op {
            loads_of.entry(eff.index()).or_default().push(i);
            if placed[i].is_some() && !pinned.is_kept(ValueId(i as u32)) && matches!(v.ty, Ty::U32 | Ty::V(Scalar::U32, 2..=4)) {
                has_cand = true;
            }
        }
    }
    if !has_cand { return false; }

    let (users, term_used) = build_use_info(&host.module, placed);
    let paired_shuffle = host.model == WaveModel::LanePairs && !host.half_origin.is_empty();
    let is_float_use = |m: &Module, src: usize, u: usize| {
        if f32_direct(m, pinned, u) { return true; }
        let v = &m.values[u];
        let as_data = match &v.op {
            Op::Select { yes, no, .. } => yes.index() == src || no.index() == src,
            Op::Host(HostOp::SubgroupBroadcast { value, lane }) => value.index() == src && lane.index() != src,
            Op::Host(HostOp::SubgroupBroadcastFirst { value }) => value.index() == src,
            Op::Host(HostOp::Shuffle { value, lane, .. }) => !paired_shuffle && value.index() == src && lane.index() != src,
            _ => false,
        };
        as_data && !pinned.is_kept(ValueId(u as u32)) && v.ty == Ty::U32 && !term_used[u]
            && !users[u].is_empty() && users[u].iter().all(|&w| f32_direct(m, pinned, w))
    };

    let mut plan: Vec<(usize, Ty, Vec<usize>, Vec<(usize, u8)>)> = Vec::new();
    for (&eff_i, lds) in &loads_of {
        if eff_i >= old_len || placed[eff_i].is_none() || pinned.is_kept(ValueId(eff_i as u32)) { continue; }
        let Op::Mem(a) = &host.module.values[eff_i].op else { continue };
        let Some(new_ty) = mem_load_f32_ty(a) else { continue };
        let orig_ty = a.result.unwrap();
        if !lds.iter().all(|&li| {
            placed[li].is_some() && !pinned.is_kept(ValueId(li as u32)) && host.module.values[li].ty == orig_ty && !term_used[li]
        }) {
            continue;
        }
        match new_ty {
            Ty::F32 => {
                let (mut f_u, mut u_u) = (0usize, 0usize);
                for &li in lds {
                    for &u in &users[li] {
                        if is_float_use(&host.module, li, u) { f_u += 1; } else { u_u += 1; }
                    }
                }
                if f_u > 0 && u_u == 0 { plan.push((eff_i, new_ty, lds.clone(), Vec::new())); }
            }
            Ty::V(Scalar::F32, n) => {
                let (mut extracts, mut ok) = (Vec::new(), true);
                let (mut f_ch, mut u_ch, mut vec_f) = (0usize, 0usize, 0usize);
                for &li in lds {
                    for &u in &users[li] {
                        let uv = &host.module.values[u];
                        if !pinned.is_kept(ValueId(u as u32)) && uv.ty == new_ty && matches!(uv.op, Op::Bitcast(_)) {
                            vec_f += 1;
                        } else if !pinned.is_kept(ValueId(u as u32))
                            && uv.ty == Ty::U32
                            && !term_used[u]
                            && let Op::Extract { value, index } = &uv.op
                            && value.index() == li
                            && *index < n
                        {
                            extracts.push((u, *index));
                            let (mut hf, mut hu) = (false, false);
                            for &eu in &users[u] {
                                if is_float_use(&host.module, u, eu) { hf = true; } else { hu = true; }
                            }
                            if hu { u_ch += 1; } else if hf { f_ch += 1; }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok { break; }
                }
                if !ok { continue; }
                let mp = host.mem_meta.mem_plan.get(&ValueId(eff_i as u32)).copied();
                let wide = mp.is_some_and(|p| p.wide_width == n);
                let masked = mp.is_some_and(|p| p.live_word_mask != 0);
                let is_img = a.space == MemSpace::Image || a.format.is_some();
                let gain = if wide {
                    (f_ch + vec_f >= 1 && u_ch == 0) || f_ch > 1 + u_ch
                } else if is_img {
                    f_ch + vec_f > 0 && u_ch == 0
                } else {
                    u_ch == 0 && (vec_f > 0 || f_ch >= usize::from(n) || (f_ch > 0 && masked))
                };
                if gain { plan.push((eff_i, new_ty, lds.clone(), extracts)); }
            }
            _ => {}
        }
    }
    if plan.is_empty() { return false; }
    plan.sort_unstable_by_key(|&(eff_i, _, _, _)| eff_i);

    let mut dirty = vec![false; host.module.blocks.len()];
    let mut before_inst: Vec<Option<ValueId>> = vec![None; old_len];
    let mut f_vec: Vec<Option<ValueId>> = vec![None; old_len];
    let mut f_scalar: Vec<Option<ValueId>> = vec![None; old_len];
    for (eff_i, new_ty, lds, extracts) in plan {
        if let Op::Mem(a) = &mut host.module.values[eff_i].op { a.result = Some(new_ty); }
        for li in lds {
            let f_ld = hoist_typed(host, placed, &mut before_inst, &mut dirty, li, new_ty, Op::Loaded(EffectId(ValueId(eff_i as u32))));
            if new_ty == Ty::F32 { f_scalar[li] = Some(f_ld); } else { f_vec[li] = Some(f_ld); }
        }
        for (ei, index) in extracts {
            if before_inst[ei].is_some() { continue; }
            let Op::Extract { value: ld_id, .. } = &host.module.values[ei].op else { continue };
            let Some(f_ld) = f_vec[ld_id.index()] else { continue };
            f_scalar[ei] = Some(hoist_typed(host, placed, &mut before_inst, &mut dirty, ei, Ty::F32, Op::Extract { value: f_ld, index }));
        }
    }
    for u in 0..old_len {
        if pinned.is_kept(ValueId(u as u32)) { continue; }
        let Op::Bitcast(src) = &host.module.values[u].op else { continue };
        let src = *src;
        let uty = host.module.values[u].ty;
        let repl = if uty == Ty::F32 {
            f_scalar.get(src.index()).copied().flatten()
        } else {
            f_vec.get(src.index()).copied().flatten().filter(|&f| host.module.values[f.index()].ty == uty)
        };
        if let Some(f) = repl && slice_safe(host, owner(host, ValueId(u as u32)), f) {
            host.module.values[u].op = Op::Bitcast(f);
        }
    }
    for (bi, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty { continue; }
        let orig = std::mem::take(&mut host.module.blocks[bi].instructions);
        let mut next = Vec::with_capacity(orig.len() + 8);
        for id in orig {
            if let Some(f) = before_inst.get(id.index()).copied().flatten() { next.push(f); }
            next.push(id);
        }
        host.module.blocks[bi].instructions = next;
    }
    true
}

fn analyze(host: &HostModule, pinned: &PostPinned, placed: &[Option<(usize, usize)>]) -> Vec<bool> {
    let m = &host.module;
    let n = m.values.len();
    let (users, term_u32) = build_use_info(m, placed);
    let paired_shuffle = host.model == WaveModel::LanePairs && !host.half_origin.is_empty();
    let homeable = |i: usize| -> bool {
        if placed[i].is_none() || pinned.is_kept(ValueId(i as u32)) { return false; }
        let Some(v) = m.values.get(i) else { return false; };
        if v.ty != Ty::U32 { return false; }
        match &v.op {
            Op::Select { yes, no, .. } => {
                placed.get(yes.index()).copied().flatten().is_some()
                    && placed.get(no.index()).copied().flatten().is_some()
            }
            Op::Phi(arms) => arms.iter().all(|(_, a)| placed.get(a.index()).copied().flatten().is_some()),
            Op::Host(HostOp::SubgroupBroadcast { value, .. } | HostOp::SubgroupBroadcastFirst { value }) => {
                placed.get(value.index()).copied().flatten().is_some()
            }
            Op::Host(HostOp::Shuffle { value, .. }) => {
                !paired_shuffle && placed.get(value.index()).copied().flatten().is_some()
            }
            _ => false,
        }
    };

    let mut home = vec![false; n];
    let mut work = Vec::new();
    for i in 0..n {
        if !homeable(i) { continue; }
        let xs = arms_of(&m.values, i);
        if xs.iter().any(|&x| f32_src(host, placed, i, x).is_some())
            || users[i].iter().any(|&u| f32_direct(m, pinned, u))
        {
            home[i] = true;
            work.push(i);
        }
    }

    while let Some(i) = work.pop() {
        for x in arms_of(&m.values, i) {
            let xi = x.index();
            if homeable(xi) && !home[xi] { home[xi] = true; work.push(xi); }
        }
        for &u in &users[i] {
            if homeable(u) && !home[u] { home[u] = true; work.push(u); }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            if !home[i] { continue; }
            let (mut u32_arms, mut f32_arms) = (0usize, 0usize);
            for &x in &arms_of(&m.values, i) {
                let xi = x.index();
                if f32_src(host, placed, i, x).is_some() || (xi < n && home[xi]) {
                    f32_arms += 1;
                } else if !matches!(m.values.get(xi).map(|a| &a.op), Some(Op::Bits(_))) {
                    u32_arms += 1;
                }
            }
            let (mut has_u32_read, mut has_f32_read) = (term_u32[i], false);
            for &u in &users[i] {
                if f32_direct(m, pinned, u) || home[u] { has_f32_read = true; } else { has_u32_read = true; }
            }
            if u32_arms + usize::from(has_u32_read) > f32_arms + usize::from(has_f32_read) {
                home[i] = false;
                changed = true;
            }
        }
    }

    let mut visited = vec![false; n];
    let (mut comp, mut stack) = (Vec::new(), Vec::new());
    for start in 0..n {
        if !home[start] || visited[start] { continue; }
        comp.clear();
        visited[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            comp.push(i);
            for x in arms_of(&m.values, i) {
                let xi = x.index();
                if xi < n && home[xi] && !visited[xi] { visited[xi] = true; stack.push(xi); }
            }
            for &u in &users[i] {
                if home[u] && !visited[u] { visited[u] = true; stack.push(u); }
            }
        }
        let (mut ext_u32_arms, mut ext_f32_arms, mut ext_u32_reads, mut ext_f32_reads) = (0, 0, 0, 0);
        for &i in &comp {
            for x in arms_of(&m.values, i) {
                let xi = x.index();
                if xi < n && home[xi] { continue; }
                if f32_src(host, placed, i, x).is_some() {
                    ext_f32_arms += 1;
                } else if !matches!(m.values.get(xi).map(|a| &a.op), Some(Op::Bits(_))) {
                    ext_u32_arms += 1;
                }
            }
            let (mut has_u32, mut has_f32) = (term_u32[i], false);
            for &u in &users[i] {
                if home[u] { continue; }
                if f32_direct(m, pinned, u) { has_f32 = true; } else { has_u32 = true; }
            }
            ext_u32_reads += usize::from(has_u32);
            ext_f32_reads += usize::from(has_f32);
        }
        let (comp_f32, comp_u32) = (ext_u32_arms + ext_u32_reads, ext_f32_arms + ext_f32_reads);
        if !((ext_f32_arms > 0 && comp_f32 <= comp_u32) || comp_f32 < comp_u32) {
            for &i in &comp { home[i] = false; }
        }
    }
    home
}

pub(in crate::v2) fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let old_len = host.module.values.len();
    let num_blocks = host.module.blocks.len();
    if !host.module.values.iter().any(|v| {
        (v.ty == Ty::U32
            && matches!(
                v.op,
                Op::Select { .. }
                    | Op::Phi(_)
                    | Op::Loaded(_)
                    | Op::Host(
                        HostOp::SubgroupBroadcast { .. }
                            | HostOp::SubgroupBroadcastFirst { .. }
                            | HostOp::Shuffle { .. }
                    )
            ))
            || (matches!(v.ty, Ty::V(Scalar::U32, 2..=4)) && matches!(v.op, Op::Loaded(_)))
    }) {
        return Ok(HostRemap::identity(old_len, num_blocks));
    }

    let mut placed: Vec<Option<(usize, usize)>> = Vec::new();
    fill_placed(&host.module, &mut placed);

    let pinned = PostPinned::compute(host, ctx);
    let loads_changed = home_loads(host, &pinned, &placed);
    if loads_changed {
        fill_placed(&host.module, &mut placed);
    }

    let cur_len = host.module.values.len();
    let home = analyze(host, &pinned, &placed);
    if !home.iter().any(|&h| h) {
        return Ok(if loads_changed {
            HostRemap::grown(old_len, cur_len, num_blocks, num_blocks)
        } else {
            HostRemap::identity(old_len, num_blocks)
        });
    }

    let mut f_id: Vec<Option<ValueId>> = vec![None; cur_len];
    let mut dirty = vec![false; num_blocks];
    for i in 0..cur_len {
        if !home[i] { continue; }
        let (offset, guard) = (host.module.values[i].offset, host.module.values[i].guard);
        let o = owner(host, ValueId(i as u32));
        f_id[i] = Some(super::alloc_value(host, Value { offset, ty: Ty::F32, op: Op::Bits(0), guard }, o));
        if let Some((bi, _)) = placed[i] { dirty[bi] = true; }
    }

    let mut after_phi: Vec<Option<ValueId>> = vec![None; cur_len];
    let mut after_def: Vec<Option<ValueId>> = vec![None; cur_len];
    let mut const_memo: FxMap<(usize, u64), usize> = FxMap::default();
    let mut const_anchors: Vec<(ValueId, ValueId, usize, usize)> = Vec::new();
    let mut bitcast_memo: Vec<Option<ValueId>> = vec![None; cur_len];

    let mut materialize_arm = |host: &mut HostModule, dst_i: usize, arm: ValueId| -> ValueId {
        let ai = arm.index();
        if let Some(f) = f_id.get(ai).copied().flatten() { return f; }
        if let Some(s) = f32_src(host, &placed, dst_i, arm) { return s; }
        let (ab, ap) = placed[ai].expect("homeable arm must be placed");
        if let Op::Bits(k) = &host.module.values[ai].op {
            let k32 = *k & u64::from(u32::MAX);
            if let Some(&slot) = const_memo.get(&(ab, k32)) {
                let (c_id, anchor_a, _, anchor_pos) = &mut const_anchors[slot];
                if ap < *anchor_pos { *anchor_a = arm; *anchor_pos = ap; }
                return *c_id;
            }
            let offset = host.module.values[ai].offset;
            let c_id = super::alloc_value(host, Value { offset, ty: Ty::F32, op: Op::Bits(k32), guard: None }, SliceOwner::Shared);
            const_memo.insert((ab, k32), const_anchors.len());
            const_anchors.push((c_id, arm, ab, ap));
            return c_id;
        }
        if let Some(bc) = bitcast_memo[ai] { return bc; }
        let offset = host.module.values[ai].offset;
        let o = owner(host, arm);
        let bc = super::alloc_value(host, Value { offset, ty: Ty::F32, op: Op::Bitcast(arm), guard: None }, o);
        bitcast_memo[ai] = Some(bc);
        if is_phi(&host.module.values[ai].op) { after_phi[ai] = Some(bc); } else { after_def[ai] = Some(bc); }
        dirty[ab] = true;
        bc
    };

    for i in 0..cur_len {
        let Some(f) = f_id[i] else { continue };
        let orig_op = std::mem::replace(&mut host.module.values[i].op, Op::Bitcast(f));
        host.module.values[i].guard = None;
        let new_op = match orig_op {
            Op::Select { condition, yes, no } => {
                let (yes, no) = (materialize_arm(host, i, yes), materialize_arm(host, i, no));
                Op::Select { condition, yes, no }
            }
            Op::Phi(arms) => Op::Phi(arms.into_iter().map(|(e, a)| (e, materialize_arm(host, i, a))).collect()),
            Op::Host(HostOp::SubgroupBroadcast { value, lane }) => {
                Op::Host(HostOp::SubgroupBroadcast { value: materialize_arm(host, i, value), lane })
            }
            Op::Host(HostOp::SubgroupBroadcastFirst { value }) => {
                Op::Host(HostOp::SubgroupBroadcastFirst { value: materialize_arm(host, i, value) })
            }
            Op::Host(HostOp::Shuffle { kind, value, lane }) => {
                Op::Host(HostOp::Shuffle { kind, value: materialize_arm(host, i, value), lane })
            }
            other => { host.module.values[i].op = other; continue; }
        };
        host.module.values[f.index()].op = new_op;
    }

    for (c_id, anchor_a, ab, _) in const_anchors {
        debug_assert!(after_def[anchor_a.index()].is_none());
        after_def[anchor_a.index()] = Some(c_id);
        dirty[ab] = true;
    }

    for u in 0..cur_len {
        if pinned.is_kept(ValueId(u as u32)) || host.module.values[u].ty != Ty::F32 { continue; }
        let Op::Bitcast(src) = &host.module.values[u].op else { continue };
        let src = *src;
        if let Some(f) = f_id.get(src.index()).copied().flatten()
            && slice_safe(host, owner(host, ValueId(u as u32)), f)
        {
            host.module.values[u].op = Op::Bitcast(f);
        }
    }

    for (bi, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty { continue; }
        let orig = std::mem::take(&mut host.module.blocks[bi].instructions);
        let phi_end = orig.iter().take_while(|&&id| {
            is_phi(&host.module.values[f_id.get(id.index()).copied().flatten().unwrap_or(id).index()].op)
        }).count();
        let mut next = Vec::with_capacity(orig.len() + 4);
        for &id in &orig[..phi_end] {
            next.push(f_id.get(id.index()).copied().flatten().unwrap_or(id));
        }
        for &id in &orig[..phi_end] {
            if f_id.get(id.index()).copied().flatten().is_some() { next.push(id); }
            if let Some(bc) = after_phi.get(id.index()).copied().flatten() { next.push(bc); }
        }
        for &id in &orig[phi_end..] {
            if let Some(f) = f_id.get(id.index()).copied().flatten() { next.push(f); }
            next.push(id);
            if let Some(after) = after_def.get(id.index()).copied().flatten() { next.push(after); }
        }
        host.module.blocks[bi].instructions = next;
    }

    Ok(HostRemap::grown(old_len, host.module.values.len(), num_blocks, num_blocks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::certify::Execution;
    use crate::v2::cfg::{BlockId, Edge};
    use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
    use crate::v2::driver::Observer;
    use crate::v2::host::HalfOrigin;
    use crate::v2::ir::{ExecMask, SysValue, Width};
    use crate::v2::pass::{PassEvent, PassRunner};
    use crate::v2::wave::Wave;
    use crate::v2::wave::barriers::Uniformity;
    use crate::v2::wave::build::{Build, caps, cmp_lt, edge_id, lds_store, options};

    static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

    fn certified() -> (Execution, WavePlan) {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        b.effect(0, |a| lds_store(a, lid, lid));
        b.m.lds_bytes = 128;
        let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
        let e = plan.execution().clone();
        (e, plan)
    }

    fn make_host(
        b: Build, model: WaveModel, physical: [u32; 3],
        half_origin: Vec<HalfOrigin>, high_twin: FxMap<ValueId, ValueId>,
    ) -> HostModule {
        HostModule {
            module: b.m, width: Width::W32, model, physical: Some(physical), chunks: 1,
            converges: true, scratch: None, lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(), half_origin, high_twin,
            lowered_serial_stores: Vec::new(), lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(), lowering_meta: Default::default(),
        }
    }

    fn native_host(b: Build) -> HostModule {
        make_host(b, WaveModel::Native(Width::W32), [32, 1, 1], Vec::new(), FxMap::default())
    }

    fn run_verified(host: &mut HostModule) -> HostRemap {
        host.verify().unwrap();
        let (e, plan) = certified();
        let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
        let remap = run(host, &ctx).unwrap();
        host.verify().unwrap();
        remap
    }

    fn edge(to: usize) -> Edge { Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) } }

    fn unwrap_bitcast(host: &HostModule, id: ValueId) -> ValueId {
        match &host.module.values[id.index()].op {
            Op::Bitcast(src) => *src,
            other => panic!("expected Bitcast at {id:?}, got {other:?}"),
        }
    }

    fn unwrap_select(host: &HostModule, id: ValueId) -> (ValueId, ValueId, ValueId) {
        match &host.module.values[id.index()].op {
            Op::Select { condition, yes, no } => (*condition, *yes, *no),
            other => panic!("expected Select at {id:?}, got {other:?}"),
        }
    }

    #[test]
    fn preserves_a_select_in_a_pinned_read_cone_and_a_pinned_cast_user() {
        use crate::v2::wave::dependence::{LaneSet, PinnedRead};

        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let cond = b.value(0, Ty::BOOL, Op::Bits(1));
        let f = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let u = b.value(0, Ty::U32, Op::Bitcast(f));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let select = Op::Select { condition: cond, yes: u, no: zero };
        let pinned_select = b.value(0, Ty::U32, select.clone());
        let read_source = b.value(0, Ty::F32, Op::Bitcast(pinned_select));
        let free_select = b.value(0, Ty::U32, select.clone());
        let routed_cast = b.value(0, Ty::F32, Op::Bitcast(free_select));
        let free_cast = b.value(0, Ty::F32, Op::Bitcast(free_select));
        let mut host = native_host(b);
        host.verify().unwrap();

        let (e, plan) = certified();
        let mut route = plan.route().clone();
        route.pinned.reads.insert(zero, PinnedRead { source: read_source, lanes: LaneSet::At(0), empty: None });
        route.fp32.software.push(routed_cast);
        let ctx = PostCtx::new(&e, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
        run(&mut host, &ctx).unwrap();

        assert_eq!(host.module.values[pinned_select.index()].op, select);
        let f_home = unwrap_bitcast(&host, free_select);
        assert_eq!(host.module.values[free_cast.index()].op, Op::Bitcast(f_home));
        assert_eq!(host.module.values[routed_cast.index()].op, Op::Bitcast(free_select));
        host.verify().unwrap();
    }

    #[test]
    fn homes_select_of_bitcast_and_bits_and_short_circuits_user() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let f_in = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let f_as_u = b.value(0, Ty::U32, Op::Bitcast(f_in));
        let k_arm = b.value(0, Ty::U32, Op::Bits(0x4000_0000));
        let sel = b.value(0, Ty::U32, Op::Select { condition: cond, yes: f_as_u, no: k_arm });
        b.m.values[sel.index()].guard = Some(ExecMask(ValueId(0)));
        let f_user = b.value(0, Ty::F32, Op::Bitcast(sel));
        let u_out = b.value(0, Ty::U32, Op::Bitcast(f_user));
        b.effect(0, |a| lds_store(a, lid, u_out));
        b.m.lds_bytes = 128;
        let old_len = b.m.values.len();

        let mut host = native_host(b);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        assert_eq!((remap.values.old_len(), remap.values.new_len()), (old_len, host.module.values.len()));
        assert!(remap.blocks.is_identity());
        assert_eq!(host.module.values[sel.index()].ty, Ty::U32);
        assert_eq!(host.module.values[sel.index()].guard, None);
        let f_sel = unwrap_bitcast(&host, sel);
        assert_eq!(host.module.values[f_sel.index()].ty, Ty::F32);
        assert_eq!(host.module.values[f_sel.index()].guard, Some(ExecMask(ValueId(0))));
        let (condition, yes, no) = unwrap_select(&host, f_sel);
        assert_eq!((condition, yes), (cond, f_in));
        assert_eq!(host.module.values[no.index()].ty, Ty::F32);
        assert_eq!(host.module.values[no.index()].op, Op::Bits(0x4000_0000));
        assert_eq!(host.module.values[f_user.index()].op, Op::Bitcast(f_sel));
    }

    #[test]
    fn homes_loop_phi_with_self_edge_in_leading_prefix() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let f_init = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let u_init = b.value(0, Ty::U32, Op::Bitcast(f_init));
        let header = b.block();
        let latch = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        let phi = b.phi(header, Ty::U32);
        b.branch(header, cond, latch, exit);
        b.effect_phi(latch);
        b.m.blocks[latch].terminator = Terminator::Continue(edge(header));
        b.effect_phi(exit);
        let f_read = b.value(exit, Ty::F32, Op::Bitcast(phi));
        let u_read = b.value(exit, Ty::U32, Op::Bitcast(f_read));
        b.effect(exit, |a| lds_store(a, lid, u_read));
        b.set_phi(phi, vec![(edge_id(0, 0), u_init), (edge_id(latch, 0), phi)]);
        b.close_effect_phis();
        b.m.lds_bytes = 128;

        let mut host = native_host(b);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        assert_eq!(host.module.values[phi.index()].ty, Ty::U32);
        let f_phi = unwrap_bitcast(&host, phi);
        assert_eq!(host.module.values[f_phi.index()].ty, Ty::F32);
        assert_eq!(
            host.module.values[f_phi.index()].op,
            Op::Phi(vec![(edge_id(0, 0), f_init), (edge_id(latch, 0), f_phi)])
        );
        assert_eq!(host.module.values[f_read.index()].op, Op::Bitcast(f_phi));

        let insts = &host.module.blocks[header].instructions;
        let f_pos = insts.iter().position(|&id| id == f_phi).unwrap();
        let u_pos = insts.iter().position(|&id| id == phi).unwrap();
        let phi_prefix = insts
            .iter()
            .take_while(|&&id| is_phi(&host.module.values[id.index()].op))
            .count();
        assert!(f_pos < phi_prefix, "f32 phi must remain in leading phi prefix");
        assert!(u_pos >= phi_prefix, "u32 bitcast must follow phi prefix");
    }

    #[test]
    fn prunes_pure_u32_and_unprofitable_component_to_identity() {
        let mut b1 = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b1.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = b1.value(0, Ty::U32, Op::Bits(1));
        let k2 = b1.value(0, Ty::U32, Op::Bits(2));
        let cond = b1.value(0, Ty::BOOL, cmp_lt(lid, k2));
        let sel = b1.value(0, Ty::U32, Op::Select { condition: cond, yes: lid, no: k1 });
        b1.effect(0, |a| lds_store(a, lid, sel));
        b1.m.lds_bytes = 128;
        let mut host1 = native_host(b1);
        assert!(run_verified(&mut host1).is_identity());

        // Phase-3 component prune: ext_u32_arms=1, ext_f32_arms=0, ext_f32_reads=1 -> tie without f32 arm.
        let mut b2 = Build::cs(Width::W32, [32, 1, 1]);
        let u_ext = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k4 = b2.value(0, Ty::U32, Op::Bits(4));
        let cond2 = b2.value(0, Ty::BOOL, cmp_lt(u_ext, k4));
        let header = b2.block();
        let latch = b2.block();
        let exit = b2.block();
        b2.jump(0, header);
        b2.effect_phi(header);
        let p1 = b2.phi(header, Ty::U32);
        let k0 = b2.value(header, Ty::U32, Op::Bits(0));
        let p2 = b2.value(header, Ty::U32, Op::Select { condition: cond2, yes: p1, no: k0 });
        let f_user = b2.value(header, Ty::F32, Op::Bitcast(p2));
        b2.branch(header, cond2, latch, exit);
        b2.effect_phi(latch);
        b2.m.blocks[latch].terminator = Terminator::Continue(edge(header));
        b2.effect_phi(exit);
        b2.set_phi(p1, vec![(edge_id(0, 0), u_ext), (edge_id(latch, 0), p2)]);
        b2.close_effect_phis();

        let mut host2 = native_host(b2);
        assert!(run_verified(&mut host2).is_identity());
        assert!(matches!(host2.module.values[p1.index()].op, Op::Phi(_)));
        assert!(matches!(host2.module.values[p2.index()].op, Op::Select { .. }));
        assert_eq!(host2.module.values[f_user.index()].op, Op::Bitcast(p2));
    }

    #[test]
    fn homes_mixed_select_phi_web_with_external_u32_and_switch_selector() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let u_ext = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let cond = b.value(0, Ty::BOOL, cmp_lt(u_ext, k4));
        let f0 = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let u_f0 = b.value(0, Ty::U32, Op::Bitcast(f0));
        let f1 = b.value(0, Ty::F32, Op::Bits(0x4000_0000));
        let u_f1 = b.value(0, Ty::U32, Op::Bitcast(f1));
        let sel0 = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_f0, no: u_ext });
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        let p = b.phi(header, Ty::U32);
        let f_use_p = b.value(header, Ty::F32, Op::Bitcast(p));
        b.m.blocks[header].terminator = Terminator::Switch {
            selector: p,
            default: edge(exit),
            cases: vec![(0, edge(body))],
        };
        b.effect_phi(body);
        let sel1 = b.value(body, Ty::U32, Op::Select { condition: cond, yes: u_f1, no: p });
        let f_use_sel1 = b.value(body, Ty::F32, Op::Bitcast(sel1));
        b.m.blocks[body].terminator = Terminator::Continue(edge(header));
        b.effect_phi(exit);
        b.set_phi(p, vec![(edge_id(0, 0), sel0), (edge_id(body, 0), sel1)]);
        b.close_effect_phis();

        let mut host = native_host(b);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        assert_eq!(host.module.values[p.index()].ty, Ty::U32);
        assert!(matches!(
            host.module.blocks[header].terminator,
            Terminator::Switch { selector, .. } if selector == p
        ));
        let f_sel0 = unwrap_bitcast(&host, sel0);
        let f_p = unwrap_bitcast(&host, p);
        let f_sel1 = unwrap_bitcast(&host, sel1);
        let (_, yes, no) = unwrap_select(&host, f_sel0);
        assert_eq!(yes, f0);
        assert_eq!(host.module.values[no.index()].ty, Ty::F32);
        assert_eq!(host.module.values[no.index()].op, Op::Bitcast(u_ext));
        assert_eq!(host.module.values[f_use_p.index()].op, Op::Bitcast(f_p));
        assert_eq!(host.module.values[f_use_sel1.index()].op, Op::Bitcast(f_sel1));
    }

    #[test]
    fn respects_lane_pairs_h3_slice_ownership_and_no_cross_peel() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let cond = b.value(0, Ty::BOOL, Op::Bits(1));
        let f_s0 = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let f_s1 = b.value(0, Ty::F32, Op::Bits(0x4000_0000));
        let u_from_s0 = b.value(0, Ty::U32, Op::Bitcast(f_s0));
        let u_from_s1_shared = b.value(0, Ty::U32, Op::Bitcast(f_s1));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let sel_cross_only =
            b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_from_s1_shared, no: k0 });
        let sel_mixed = b.value(
            0,
            Ty::U32,
            Op::Select { condition: cond, yes: u_from_s0, no: u_from_s1_shared },
        );
        let f_user = b.value(0, Ty::F32, Op::Bitcast(sel_mixed));
        let old_len = b.m.values.len();

        let mut origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; old_len];
        origin[f_s0.index()] = HalfOrigin { guest: Some(ValueId(99)), owner: SliceOwner::Slice(0) };
        origin[f_s1.index()] = HalfOrigin { guest: Some(ValueId(99)), owner: SliceOwner::Slice(1) };
        origin[u_from_s0.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
        origin[sel_cross_only.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
        origin[sel_mixed.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
        origin[f_user.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
        let mut high_twin = FxMap::default();
        high_twin.insert(f_s0, f_s1);

        let mut host = make_host(b, WaveModel::LanePairs, [64, 1, 1], origin, high_twin);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        assert_eq!(host.half_origin.len(), host.module.values.len());
        assert_eq!(host.high_twin.get(&f_s0), Some(&f_s1));
        assert!(matches!(host.module.values[sel_cross_only.index()].op, Op::Select { .. }));

        let f_sel = unwrap_bitcast(&host, sel_mixed);
        assert_eq!(owner(&host, f_sel), SliceOwner::Slice(0));
        let (_, yes, no) = unwrap_select(&host, f_sel);
        assert_eq!(yes, f_s0);
        assert_ne!(no, f_s1, "must not peel opposite-slice Bitcast operand");
        assert_eq!(host.module.values[no.index()].op, Op::Bitcast(u_from_s1_shared));
        assert_eq!(owner(&host, no), SliceOwner::Shared);
        assert_eq!(host.module.values[f_user.index()].op, Op::Bitcast(f_sel));
    }

    #[test]
    fn duplicate_per_block_bits_anchors_at_earliest_definition() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let cond = b.value(0, Ty::BOOL, Op::Bits(1));
        let f_in = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let f_as_u = b.value(0, Ty::U32, Op::Bitcast(f_in));
        let k_early = b.value(0, Ty::U32, Op::Bits(0x4000_0000));
        let k_late = b.value(0, Ty::U32, Op::Bits(0x4000_0000));
        let sel_late = b.value(0, Ty::U32, Op::Select { condition: cond, yes: f_as_u, no: k_late });
        let sel_early =
            b.value(0, Ty::U32, Op::Select { condition: cond, yes: f_as_u, no: k_early });
        // Place sel_early (higher ValueId) before k_late/sel_late in block order.
        b.m.blocks[0].instructions = vec![
            ValueId(0), ValueId(1), cond, f_in, f_as_u, k_early, sel_early, k_late, sel_late,
        ];

        let mut host = native_host(b);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        let (_, _, c_early) = unwrap_select(&host, unwrap_bitcast(&host, sel_early));
        let (_, _, c_late) = unwrap_select(&host, unwrap_bitcast(&host, sel_late));
        assert_eq!(c_early, c_late, "per-block constant should be memoized once");
    }

    #[test]
    fn runs_through_pass_runner_and_verifies_host_module() {
        #[derive(Default)]
        struct RecordingObs {
            events: Vec<PassEvent>,
        }
        impl Observer for RecordingObs {
            const RECORDS_PASSES: bool = true;
            fn pass_event(&mut self, event: &PassEvent) {
                self.events.push(*event);
            }
        }

        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let f_in = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let u_in = b.value(0, Ty::U32, Op::Bitcast(f_in));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let sel = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k0 });
        let f_out = b.value(0, Ty::F32, Op::Bitcast(sel));
        let old_len = b.m.values.len();

        let mut host = native_host(b);
        host.verify().unwrap();
        let (e, plan) = certified();
        let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, old_len);
        let mut obs = RecordingObs::default();
        let mut runner = PassRunner::with_controls(&mut obs, 0, host.module.stage, true, None);
        let remap = runner.run_host(&SPEC, 0, &mut host, |h| run(h, &ctx)).unwrap();

        assert!(!remap.is_identity());
        assert_eq!(obs.events.len(), 1);
        assert_eq!(obs.events[0].pass, "post::fp_home");
        assert!(obs.events[0].changed);
        assert!(obs.events[0].values_after > obs.events[0].values_before);
        assert_eq!(host.module.values[f_out.index()].op, Op::Bitcast(unwrap_bitcast(&host, sel)));
        host.verify().unwrap();
    }

    #[test]
    fn skips_anchored_and_high_twin_u32_selects() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let cond = b.value(0, Ty::BOOL, Op::Bits(1));
        let f_in = b.value(0, Ty::F32, Op::Bits(0x3f80_0000));
        let u_in = b.value(0, Ty::U32, Op::Bitcast(f_in));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let sel_lo = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k0 });
        let sel_hi = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k0 });
        let sel_anchor = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k0 });
        let sel_free = b.value(0, Ty::U32, Op::Select { condition: cond, yes: u_in, no: k0 });
        let _u_lo = b.value(0, Ty::F32, Op::Bitcast(sel_lo));
        let _u_hi = b.value(0, Ty::F32, Op::Bitcast(sel_hi));
        let _u_anchor = b.value(0, Ty::F32, Op::Bitcast(sel_anchor));
        let f_free_user = b.value(0, Ty::F32, Op::Bitcast(sel_free));
        let n = b.m.values.len();

        let mut origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
        origin[sel_lo.index()] = HalfOrigin { guest: Some(ValueId(77)), owner: SliceOwner::Slice(0) };
        origin[sel_hi.index()] = HalfOrigin { guest: Some(ValueId(77)), owner: SliceOwner::Slice(1) };
        let mut high_twin = FxMap::default();
        high_twin.insert(sel_lo, sel_hi);

        let mut host = make_host(b, WaveModel::LanePairs, [64, 1, 1], origin, high_twin);
        host.lowered_rendezvous.push(crate::v2::host::LoweredRendezvousIf {
            header: BlockId(0), yes_entry: BlockId(0), no_entry: BlockId(0), merge: BlockId(0),
            after_yes: None, yes_blocks: Vec::new(), no_blocks: Vec::new(),
            take_yes: sel_anchor, take_no: cond, one_barrier: false, per_wave_vote: false,
        });
        let (e, plan) = certified();
        let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, n);
        let remap = run(&mut host, &ctx).unwrap();

        assert!(!remap.is_identity());
        assert!(matches!(host.module.values[sel_lo.index()].op, Op::Select { .. }), "high_twin key must not be homed");
        assert!(matches!(host.module.values[sel_hi.index()].op, Op::Select { .. }), "high_twin value must not be homed");
        assert!(matches!(host.module.values[sel_anchor.index()].op, Op::Select { .. }), "anchored value must not be homed");
        let f_free = unwrap_bitcast(&host, sel_free);
        assert_eq!(host.module.values[f_free_user.index()].op, Op::Bitcast(f_free));
    }

    #[test]
    fn homes_vector_load_extract_and_broadcast_shuffle() {
        use crate::v2::ir::ShuffleKind;
        use crate::v2::wave::build::lds_load;

        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let cond = b.value(0, Ty::BOOL, cmp_lt(lid, k0));
        let eff = b.effect(0, |a| {
            let mut op = lds_load(a, lid);
            if let Op::Mem(m) = &mut op { m.result = Some(Ty::V(Scalar::U32, 2)); }
            op
        });
        let ld = b.value(0, Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(eff)));
        let e0 = b.value(0, Ty::U32, Op::Extract { value: ld, index: 0 });
        let e1 = b.value(0, Ty::U32, Op::Extract { value: ld, index: 1 });
        let sel = b.value(0, Ty::U32, Op::Select { condition: cond, yes: e0, no: k0 });
        let bc0 = b.value(0, Ty::F32, Op::Bitcast(sel));
        let shfl = b.value(0, Ty::U32, Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: e1, lane: k0 }));
        let bc1 = b.value(0, Ty::F32, Op::Bitcast(shfl));
        b.m.lds_bytes = 128;

        let mut host = native_host(b);
        let remap = run_verified(&mut host);

        assert!(!remap.is_identity());
        assert!(matches!(&host.module.values[eff.index()].op, Op::Mem(m) if m.result == Some(Ty::V(Scalar::F32, 2))));
        let f_ld = unwrap_bitcast(&host, ld);
        let f_e0 = unwrap_bitcast(&host, e0);
        let f_e1 = unwrap_bitcast(&host, e1);
        assert_eq!(host.module.values[f_ld.index()].ty, Ty::V(Scalar::F32, 2));
        assert_eq!(host.module.values[f_e0.index()].op, Op::Extract { value: f_ld, index: 0 });
        assert_eq!(host.module.values[f_e1.index()].op, Op::Extract { value: f_ld, index: 1 });
        let f_sel = unwrap_bitcast(&host, sel);
        assert_eq!(unwrap_select(&host, f_sel).1, f_e0);
        assert_eq!(host.module.values[bc0.index()].op, Op::Bitcast(f_sel));
        let f_shfl = unwrap_bitcast(&host, shfl);
        assert_eq!(host.module.values[f_shfl.index()].op, Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: f_e1, lane: k0 }));
        assert_eq!(host.module.values[bc1.index()].op, Op::Bitcast(f_shfl));
    }
}
