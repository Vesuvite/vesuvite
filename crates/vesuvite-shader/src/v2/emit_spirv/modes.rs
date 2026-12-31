//! G: entry execution modes and F267 per-site FP32 mode selection.
use super::super::certify::quad_mode_supported;
#[cfg(test)]
use super::super::contracts::WavePlan;
use super::super::contracts::{Convergence, DepthMode, EntryFp32Mode};
#[cfg(test)]
use super::super::ir::{FpMode, Precision};
use super::super::ir::{FxMap, FxSet, HostOp, HostScope, Op};
use super::types::{SCOPE_SUBGROUP, builtin, cap, dec, inst, mode, op};
use super::{Ctx, R, no};
use crate::HwStage;

/// How one float site meets its guest denorm mode under the sealed entry mode: always native f32.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Site {
    /// Inputs need an explicit flush the host does not perform.
    pub explicit_in: bool,
    /// Results need an explicit flush the host does not perform.
    pub explicit_out: bool,
}

/// The entry-wide fp32 denorm mode sealed on the `WavePlan` (F267).
#[cfg(test)]
pub(super) struct Fp32 {
    entry: EntryFp32Mode,
}

#[cfg(test)]
impl Fp32 {
    pub fn new(plan: &WavePlan) -> Self {
        Self {
            entry: plan.execution().fp32_mode,
        }
    }

    /// Unconstrained hosts are modeled as real target hardware (denormals kept, RNE pinned); only a FlushToZero entry flushes for the guest.
    pub fn site(&self, mode: &FpMode) -> Site {
        let host_flushes = mode.precision == Precision::Single && self.entry == EntryFp32Mode::FlushToZero;
        Site {
            explicit_in: mode.flush_input && !host_flushes,
            explicit_out: mode.flush_output && !host_flushes,
        }
    }
}

/// Convergence-sensitive instructions reachable from the entry, helper calls included.
#[derive(Default)]
struct Sensitive {
    subgroup: bool,
    derivative: bool,
    helper: bool,
    workgroup_barrier: bool,
    subgroup_barrier: bool,
    image_read: bool,
    image_write: bool,
}

const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const MODE_ROUNDING_MODE_RTE: u32 = 4462;
const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;
const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_LINES_EXT: u32 = 5269;
const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const MODE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5290;
const CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR: u32 = 5350;
const EXT_COMPUTE_SHADER_DERIVATIVES: &str = "SPV_KHR_compute_shader_derivatives";

/// The entry's certified compute derivatives, in linear groups of four (quad groups would remap the guest's lanes).
pub(super) fn compute_derivatives(c: &Ctx) -> bool {
    let e = c.plan.execution();
    e.stage == HwStage::Cs
        && e.quad_derivatives
        && quad_mode_supported(c.m, &c.plan.options().target, e.model, e.physical)
}

fn u32_constants(globals: &[u32]) -> FxMap<u32, u32> {
    let mut out = FxMap::default();
    if let Some(insts) = Insts::new(globals) {
        for i in insts {
            if i[0] as u16 == op::CONSTANT && i.len() == 4 {
                out.insert(i[2], i[3]);
            }
        }
    }
    out
}

fn classify(i: &[u32], consts: &FxMap<u32, u32>, s: &mut Sensitive) {
    match i[0] as u16 {
        365 | 366 | 5110 | 5111 => {
            s.subgroup = true;
            s.derivative = true;
        }
        333..=364 | 4421..=4432 => s.subgroup = true,
        207..=215 | 87 | 89 | 91 | 93 | 105 | 305 | 307 | 309 | 311 => s.derivative = true,
        5380 | 5381 => s.helper = true,
        op::CONTROL_BARRIER => {
            if i.get(1).and_then(|id| consts.get(id)).copied() == Some(SCOPE_SUBGROUP) {
                s.subgroup_barrier = true;
            } else {
                s.workgroup_barrier = true;
            }
        }
        op::IMAGE_READ => s.image_read = true,
        op::IMAGE_WRITE => s.image_write = true,
        _ => {}
    }
}

/// A storage image or texel buffer declared with `Unknown` format: every one v2 emits.
fn has_formatless_storage_image(globals: &[u32]) -> bool {
    Insts::new(globals).is_some_and(|mut is| {
        is.any(|i| i[0] as u16 == op::TYPE_IMAGE && i.len() >= 9 && i[7] == 2 && i[8] == 0)
    })
}

/// Non-quad subgroup ops: exact without a reconvergence mode where every launched invocation is active.
fn plain_subgroup(opcode: u16) -> bool {
    matches!(opcode, 333..=364 | 4421..=4432)
}

/// Ends the entry's straight-line prefix: control flow, a call, or a change of helper status.
fn diverges(opcode: u16) -> bool {
    matches!(opcode, op::FUNCTION_CALL | 245..=255 | 4416 | 5380)
}

/// Instructions of a word stream whose lengths `Insts::new` checked up front.
#[derive(Clone)]
struct Insts<'a>(&'a [u32]);

impl<'a> Insts<'a> {
    /// `None` on a malformed stream (a zero or overrunning instruction length).
    fn new(words: &'a [u32]) -> Option<Self> {
        let mut rest = words;
        while let Some(&w) = rest.first() {
            let n = (w >> 16) as usize;
            if n == 0 || n > rest.len() {
                return None;
            }
            rest = &rest[n..];
        }
        Some(Self(words))
    }
}

impl<'a> Iterator for Insts<'a> {
    type Item = &'a [u32];

    fn next(&mut self) -> Option<&'a [u32]> {
        let n = (*self.0.first()? >> 16) as usize;
        let (i, r) = self.0.split_at_checked(n).filter(|_| n != 0)?;
        self.0 = r;
        Some(i)
    }
}

/// Scan the entry and every helper it transitively calls; `exempt_prefix` exempts the entry's straight-line prefix.
fn scan(entry_fn: &[u32], helper_fns: &[u32], globals: &[u32], exempt_prefix: bool) -> R<Sensitive> {
    let bad = || no("malformed function stream");
    let consts = u32_constants(globals);
    let mut s = Sensitive::default();
    let mut callees: Vec<u32> = Vec::new();
    let mut seen_label = false;
    let mut diverged = !exempt_prefix;
    let mut rest = entry_fn;
    while let Some(&w) = rest.first() {
        let n = (w >> 16) as usize;
        if n == 0 || n > rest.len() {
            return Err(bad());
        }
        let (i, next) = rest.split_at(n);
        rest = next;
        let opcode = w as u16;
        if !diverged {
            if opcode == op::LABEL && !seen_label {
                seen_label = true;
            } else if diverges(opcode) {
                diverged = true;
            }
        }
        if !diverged && plain_subgroup(opcode) {
            continue;
        }
        classify(i, &consts, &mut s);
        if opcode == op::FUNCTION_CALL {
            let callee = *i.get(3).ok_or_else(bad)?;
            if !callees.contains(&callee) {
                callees.push(callee);
            }
        }
    }
    if callees.is_empty() {
        return Ok(s);
    }
    let mut helpers: FxMap<u32, &[u32]> = FxMap::default();
    let mut current: Option<(u32, usize)> = None;
    let mut pos = 0usize;
    while pos < helper_fns.len() {
        let w = helper_fns[pos];
        let n = (w >> 16) as usize;
        if n == 0 || pos + n > helper_fns.len() {
            return Err(bad());
        }
        let i = &helper_fns[pos..pos + n];
        match w as u16 {
            op::FUNCTION if n == 5 => {
                if current.replace((i[2], pos + n)).is_some() {
                    return Err(bad());
                }
            }
            op::FUNCTION_END => {
                let (id, start) = current.take().ok_or_else(bad)?;
                helpers.insert(id, &helper_fns[start..pos]);
            }
            _ if current.is_none() => return Err(bad()),
            _ => {}
        }
        pos += n;
    }
    if current.is_some() {
        return Err(bad());
    }
    let mut seen: FxSet<u32> = callees.iter().copied().collect();
    let mut work: Vec<&[u32]> = Vec::with_capacity(callees.len());
    for callee in callees {
        let &b = helpers
            .get(&callee)
            .ok_or_else(|| no("call to a function that was not emitted"))?;
        work.push(b);
    }
    while let Some(mut body) = work.pop() {
        while let Some(&w) = body.first() {
            let n = (w >> 16) as usize;
            let (i, next) = body.split_at(n);
            body = next;
            let opcode = w as u16;
            classify(i, &consts, &mut s);
            if opcode == op::FUNCTION_CALL {
                let callee = *i.get(3).ok_or_else(bad)?;
                if seen.insert(callee) {
                    let &b = helpers
                        .get(&callee)
                        .ok_or_else(|| no("call to a function that was not emitted"))?;
                    work.push(b);
                }
            }
        }
    }
    Ok(s)
}

fn writes_frag_depth(annotations: &[u32]) -> bool {
    Insts::new(annotations).is_some_and(|mut is| {
        is.any(|i| {
            i[0] as u16 == op::DECORATE
                && i.len() == 4
                && i[2] == dec::BUILT_IN
                && i[3] == builtin::FRAG_DEPTH
        })
    })
}

/// `OpExecutionMode` words for the entry; adds the capabilities and extensions they need.
pub(super) fn entry_modes(c: &mut Ctx, entry: u32, entry_fn: &[u32], helper_fns: &[u32]) -> R<Vec<u32>> {
    let plan = c.plan;
    let e = plan.execution();
    let uniform = e.convergence == Convergence::SubgroupUniform;
    // A pixel entry is scanned as its quad variant, whose mask prologue diverges first, so admitting one admits both.
    let sens = scan(entry_fn, helper_fns, &c.s.globals, e.stage != HwStage::Ps)?;
    if (sens.subgroup || sens.subgroup_barrier) && !e.collectives_converge() {
        return Err(no("subgroup op without a certified reconvergence mode"));
    }
    // Exchange barriers' participation is F's `ExchangePlan` proof (sites, rendezvous votes), carried by the host barriers lowered from it.
    if sens.workgroup_barrier
        && e.barriers.0.is_empty()
        && !c.io.mesh_framed()
        && c.layout.lds_zero_init.is_none()
    {
        let exchanges = plan.route().exchange.as_ref().is_some_and(|x| {
            !x.sites.is_empty()
                || !x.rendezvous.is_empty()
                || !x.rendezvous_loops.is_empty()
                || plan.module().values.iter().any(|v| {
                    matches!(
                        v.op,
                        Op::Host(HostOp::WorkgroupBarrier {
                            scope: HostScope::Workgroup | HostScope::Device,
                            ..
                        })
                    )
                })
        });
        if !exchanges {
            return Err(no("emitted barrier without a certified participation proof"));
        }
    }
    let compute_derivatives = compute_derivatives(c);
    if e.stage == HwStage::Cs && e.quad_derivatives && !compute_derivatives {
        return Err(no("compute derivatives without a linear derivative group"));
    }
    if sens.helper && e.stage != HwStage::Ps {
        return Err(no("helper-lane op outside a pixel shader"));
    }
    if sens.derivative && e.stage != HwStage::Ps && !compute_derivatives {
        return Err(no("derivative outside a pixel shader or certified compute group"));
    }
    if sens.derivative && !e.quad_derivatives {
        return Err(no("derivative without a certified quad mode"));
    }
    if has_formatless_storage_image(&c.s.globals) {
        if sens.image_read {
            c.s.cap(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        }
        if sens.image_write {
            c.s.cap(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
    }
    let mut out = Vec::new();
    let mut emit = |m: u32, args: &[u32]| {
        let mut a = vec![entry, m];
        a.extend_from_slice(args);
        inst(&mut out, op::EXECUTION_MODE, &a);
    };
    match (e.stage, e.physical) {
        (HwStage::Cs, Some(size)) => emit(mode::LOCAL_SIZE, &size),
        (HwStage::Ps, None) => {
            emit(mode::ORIGIN_UPPER_LEFT, &[]);
            let replaces = c.io.frag_depth || writes_frag_depth(&c.s.annotations);
            if replaces {
                emit(mode::DEPTH_REPLACING, &[]);
            }
            match e.depth.mode() {
                DepthMode::Late => {}
                DepthMode::Early => emit(mode::EARLY_FRAGMENT_TESTS, &[]),
                DepthMode::Less | DepthMode::Greater if !replaces => return Err(no("conservative depth without a depth export")),
                DepthMode::Less => emit(mode::DEPTH_LESS, &[]),
                DepthMode::Greater => emit(mode::DEPTH_GREATER, &[]),
            }
        }
        (HwStage::Vs, None) => {}
        (HwStage::Ms, Some(size)) => {
            let (max_v, max_p, topology) = c.io.mesh.ok_or_else(|| no("mesh output maxima"))?;
            emit(mode::LOCAL_SIZE, &size);
            emit(MODE_OUTPUT_VERTICES, &[max_v]);
            emit(MODE_OUTPUT_PRIMITIVES_EXT, &[max_p]);
            match topology {
                1 => emit(MODE_OUTPUT_LINES_EXT, &[]),
                2 => emit(MODE_OUTPUT_TRIANGLES_EXT, &[]),
                _ => return Err(no("mesh output topology")),
            }
        }
        _ => return Err(no("launch shape for the stage")),
    }
    if e.quad_derivatives && !matches!(e.stage, HwStage::Ps | HwStage::Cs) {
        return Err(no("quad derivatives outside a pixel or compute shader"));
    }
    if e.maximal {
        emit(mode::MAXIMALLY_RECONVERGES, &[]);
        c.s.ext("SPV_KHR_maximal_reconvergence");
    }
    if compute_derivatives {
        emit(MODE_DERIVATIVE_GROUP_LINEAR_KHR, &[]);
        c.s.cap(CAP_COMPUTE_DERIVATIVE_GROUP_LINEAR_KHR);
        c.s.ext(EXT_COMPUTE_SHADER_DERIVATIVES);
    } else if e.quad_derivatives {
        emit(mode::QUAD_DERIVATIVES, &[]);
        c.s.cap(cap::QUAD_CONTROL_KHR);
        c.s.ext("SPV_KHR_quad_control");
    }
    if uniform {
        emit(mode::SUBGROUP_UNIFORM_CONTROL_FLOW, &[]);
        c.s.ext("SPV_KHR_subgroup_uniform_control_flow");
    }
    match e.fp32_mode {
        EntryFp32Mode::Unconstrained => {}
        EntryFp32Mode::FlushToZero => {
            emit(mode::DENORM_FLUSH_TO_ZERO, &[32]);
            c.s.cap(cap::DENORM_FLUSH_TO_ZERO);
        }
        EntryFp32Mode::Preserve => {
            emit(mode::DENORM_PRESERVE, &[32]);
            c.s.cap(cap::DENORM_PRESERVE);
        }
    }
    // Preserve signed zeros, Infs and NaNs under both Exact and NvObservation; only RoundingModeRTE and f16 DenormPreserve stay Exact-only.
    emit(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[32]);
    c.s.cap(CAP_SIGNED_ZERO_INF_NAN_PRESERVE);
    let has_native_half = c.native_half && c.s.caps.contains(&cap::FLOAT16);
    if has_native_half {
        emit(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[16]);
    }
    if !c.relaxed() {
        emit(MODE_ROUNDING_MODE_RTE, &[32]);
        c.s.cap(CAP_ROUNDING_MODE_RTE);
        if has_native_half {
            emit(mode::DENORM_PRESERVE, &[16]);
            emit(MODE_ROUNDING_MODE_RTE, &[16]);
            c.s.cap(cap::DENORM_PRESERVE);
            c.s.cap(CAP_ROUNDING_MODE_RTE);
            // 32_BIT_ONLY float controls (RADV) make width-16 modes also bind width 64, so they must agree; never SignedZeroInfNanPreserve 64 or Float64.
            if c.float_controls_32_only {
                emit(mode::DENORM_PRESERVE, &[64]);
                emit(MODE_ROUNDING_MODE_RTE, &[64]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BALLOT: u16 = 339;
    const QUAD_BROADCAST: u16 = 365;

    fn stream(body: &[(u16, usize)]) -> Vec<u32> {
        let mut w = Vec::new();
        inst(&mut w, op::FUNCTION, &[1, 2, 0, 3]);
        inst(&mut w, op::LABEL, &[4]);
        for &(o, n) in body {
            inst(&mut w, o, &vec![5; n]);
        }
        inst(&mut w, op::FUNCTION_END, &[]);
        w
    }

    fn subgroup(body: &[(u16, usize)]) -> bool {
        scan(&stream(body), &[], &[], true).unwrap().subgroup
    }

    #[test]
    fn entry_prefix_ballots_need_no_reconvergence_mode() {
        assert!(!subgroup(&[(BALLOT, 4), (BALLOT, 4), (op::RETURN, 0)]));
    }

    #[test]
    fn pixel_entry_prefix_ballots_stay_sensitive_as_in_their_quad_variant() {
        let plain = stream(&[(BALLOT, 4), (op::RETURN, 0)]);
        assert!(scan(&plain, &[], &[], false).unwrap().subgroup, "the unmasked entry, scanned as masked");
        let masked = stream(&[(op::SELECTION_MERGE, 2), (op::BRANCH_CONDITIONAL, 3), (op::LABEL, 1), (op::DEMOTE_TO_HELPER_INVOCATION, 0), (op::BRANCH, 1), (op::LABEL, 1), (BALLOT, 4), (op::RETURN, 0)]);
        assert!(scan(&masked, &[], &[], true).unwrap().subgroup, "the masked entry's ballot follows its prologue");
    }

    #[test]
    fn ballots_after_control_flow_or_demotion_stay_sensitive() {
        let branch = [(op::BRANCH, 1), (op::LABEL, 1), (BALLOT, 4)];
        assert!(subgroup(&branch));
        assert!(subgroup(&[(op::SELECTION_MERGE, 2), (BALLOT, 4)]));
        assert!(subgroup(&[(op::DEMOTE_TO_HELPER_INVOCATION, 0), (BALLOT, 4)]));
    }

    #[test]
    fn mesh_entries_declare_their_launch_shape_and_output_maxima() {
        use super::super::super::contracts::{CertifiedRoute, WavePlan};
        use super::super::super::ir::Width;
        use super::super::super::wave::{build, select};
        let mut b = build::Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
        b.m.interface.mesh = Some((64, 32, 2));
        b.m.verify().unwrap();
        let o = build::options(build::caps(Width::W64, true));
        let route = select(&b.m, &o).unwrap().request();
        let p = WavePlan::seal(CertifiedRoute::certify(b.m, o, route).unwrap());
        let modes = |mesh| {
            let mut c = Ctx::new(&p).unwrap();
            c.io.mesh = mesh;
            let words = entry_modes(&mut c, 9, &[], &[])?;
            let mut out = Vec::new();
            let mut rest = &words[..];
            while let Some(&w) = rest.first() {
                let (i, r) = rest.split_at((w >> 16) as usize);
                assert_eq!((i[0] & 0xffff) as u16, op::EXECUTION_MODE);
                assert_eq!(i[1], 9);
                out.push(i[2..].to_vec());
                rest = r;
            }
            R::Ok(out)
        };
        let triangles = modes(Some((64, 32, 2))).unwrap();
        for expected in [
            vec![mode::LOCAL_SIZE, 64, 1, 1],
            vec![MODE_OUTPUT_VERTICES, 64],
            vec![MODE_OUTPUT_PRIMITIVES_EXT, 32],
            vec![MODE_OUTPUT_TRIANGLES_EXT],
        ] {
            assert!(
                triangles.contains(&expected),
                "{expected:?} in {triangles:?}"
            );
        }
        let lines = modes(Some((8, 4, 1))).unwrap();
        assert!(lines.contains(&vec![MODE_OUTPUT_LINES_EXT]));
        assert!(!lines.contains(&vec![MODE_OUTPUT_TRIANGLES_EXT]));
        assert!(modes(Some((8, 4, 3))).is_err(), "unknown topology");
        assert!(modes(None).is_err(), "mesh maxima are never invented");
    }

    #[test]
    fn f267_every_fp32_mode_pins_rte32_and_preserves_signed_zeros() {
        use super::super::helpers::fixture::{ctx, plan};
        for fp32 in [EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve, EntryFp32Mode::Unconstrained] {
            let p = plan(fp32);
            let mut c = ctx(&p);
            let words = entry_modes(&mut c, 9, &[], &[]).unwrap();
            let insts = Insts::new(&words).unwrap();
            let has = |m: u32| insts.clone().any(|i| i[2..] == [m, 32]);
            assert!(has(MODE_ROUNDING_MODE_RTE), "{fp32:?}: native f32 sites assume RNE");
            assert!(has(MODE_SIGNED_ZERO_INF_NAN_PRESERVE), "{fp32:?}: -0.0 literals and NaNs fold without it");
            assert!(c.s.caps.contains(&CAP_ROUNDING_MODE_RTE), "{fp32:?}");
            assert!(c.s.caps.contains(&CAP_SIGNED_ZERO_INF_NAN_PRESERVE), "{fp32:?}");
            assert!(!c.s.caps.contains(&cap::FLOAT64), "{fp32:?}: entry modes never need Float64");
        }
    }

    #[test]
    fn f267_only_a_flush_to_zero_entry_leaves_the_guest_flush_to_the_host() {
        use super::super::helpers::fixture::{mode, plan};
        for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve] {
            let fp = Fp32::new(&plan(fp32));
            let host = fp32 == EntryFp32Mode::FlushToZero;
            for (fin, fout) in [(false, false), (true, false), (false, true), (true, true)] {
                let site = fp.site(&mode(fin, fout));
                assert_eq!(site, Site { explicit_in: fin && !host, explicit_out: fout && !host }, "{fp32:?} {fin} {fout}");
            }
            let mut half = mode(true, true);
            half.precision = Precision::Half;
            assert_eq!(fp.site(&half), Site { explicit_in: true, explicit_out: true }, "{fp32:?}: f16 flushes are always explicit");
        }
    }

    #[test]
    fn formatless_storage_access_declares_only_the_capability_it_uses() {
        use super::super::helpers::fixture::{ctx, plan};
        use super::super::types::TypeKey;
        let p = plan(EntryFp32Mode::Preserve);
        for (storage, body, read, write) in [
            (true, vec![(op::IMAGE_READ, 4)], true, false),
            (true, vec![(op::IMAGE_WRITE, 3)], false, true),
            (true, vec![(op::IMAGE_READ, 4), (op::IMAGE_WRITE, 3)], true, true),
            (false, vec![(op::IMAGE_READ, 4)], false, false),
        ] {
            let mut c = ctx(&p);
            let sampled = c.s.f32();
            c.s.ty(TypeKey::Image { sampled, dim: 5, arrayed: false, ms: false, storage, depth: false });
            entry_modes(&mut c, 9, &stream(&body), &[]).unwrap();
            assert_eq!(c.s.caps.contains(&cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT), read, "{storage} {body:?}");
            assert_eq!(c.s.caps.contains(&cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT), write, "{storage} {body:?}");
        }
    }

    /// A sealed W32 CS plan on a maximal FTZ+preserve host with the given native-half and 32_BIT_ONLY float controls.
    fn w14_plan(m: super::super::super::ir::Module, native_half: bool, controls_32_only: bool) -> WavePlan {
        use super::super::super::contracts::{CertifiedRoute, SpirvProfile};
        use super::super::super::ir::Width;
        use super::super::super::wave::{build, select};
        let mut target = build::caps(Width::W32, true);
        target.profile = SpirvProfile::new(true, false, true, native_half, true, true);
        target.float_controls_32_only = controls_32_only;
        let o = build::options(target);
        let route = select(&m, &o).unwrap().request();
        WavePlan::seal(CertifiedRoute::certify(m, o, route).unwrap())
    }

    fn mode_operands(words: &[u32]) -> Vec<Vec<u32>> {
        Insts::new(words).unwrap().map(|i| i[2..].to_vec()).collect()
    }

    #[test]
    fn w14_width64_modes_mirror_width16_only_under_32_bit_only_controls() {
        use super::super::super::ir::Width;
        use super::super::super::wave::build::Build;
        for native_half in [false, true] {
            for uses_f16 in [false, true] {
                for controls_32_only in [false, true] {
                    let label = format!("native_half={native_half} f16={uses_f16} 32_BIT_ONLY={controls_32_only}");
                    let p = w14_plan(Build::cs(Width::W32, [32, 1, 1]).m, native_half, controls_32_only);
                    let mut c = Ctx::new(&p).unwrap();
                    if uses_f16 {
                        c.s.f16();
                    }
                    let modes = mode_operands(&entry_modes(&mut c, 9, &[], &[]).unwrap());
                    let has = |m: u32, w: u32| modes.contains(&vec![m, w]);
                    let half = native_half && uses_f16;
                    let wide = half && controls_32_only;
                    assert_eq!(has(mode::DENORM_PRESERVE, 16), half, "{label}");
                    assert_eq!(has(MODE_ROUNDING_MODE_RTE, 16), half, "{label}");
                    assert_eq!(has(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 16), half, "{label}");
                    assert_eq!(has(mode::DENORM_PRESERVE, 64), wide, "{label}");
                    assert_eq!(has(MODE_ROUNDING_MODE_RTE, 64), wide, "{label}");
                    assert!(!has(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 64), "{label}: never SignedZeroInfNanPreserve 64");
                    assert!(!has(mode::DENORM_FLUSH_TO_ZERO, 64) && !has(mode::DENORM_FLUSH_TO_ZERO, 16), "{label}");
                    assert!(!c.s.caps.contains(&cap::FLOAT64), "{label}: never Float64");
                    if wide {
                        assert!(c.s.caps.contains(&cap::DENORM_PRESERVE) && c.s.caps.contains(&CAP_ROUNDING_MODE_RTE), "{label}");
                    }
                }
            }
        }
    }

    #[test]
    fn w14_native_half_module_certifies_and_validates_with_and_without_32_bit_only() {
        use super::super::super::contracts::SpirvEmitter;
        use super::super::super::wave::build::*;
        let fp =|precision: Precision| FpMode {
            precision,
            rounding: Rounding::NearestEven,
            nan: NanPolicy::PreservePayload,
            flush_input: false,
            flush_output: false,
            absolute: [false; 3],
            negate: [false; 3],
            negate_hi: [false; 3],
            scale: Scale::One,
            clamp: false,
            legacy: false,
            ieee: true,
            dx10_clamp: true,
        };
        let module = || {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = b.value(0, Ty::F16, Op::Bits(0x3c00));
            let y = b.value(0, Ty::F16, Op::Fp(FpOp::Add, args(&[x, x]), fp(Precision::Half)));
            let wide = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, args(&[y]), fp(Precision::Single)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            b.effect(0, |after| lds_store(after, zero, wide));
            b.m.lds_bytes = 4;
            b.m.verify().unwrap();
            b.m
        };
        for controls_32_only in [false, true] {
            let p = w14_plan(module(), true, controls_32_only);
            let enc = super::super::Emitter.encode(&p).unwrap_or_else(|e| panic!("32_BIT_ONLY={controls_32_only}: {e:?}"));
            p.check_emission(&enc).unwrap_or_else(|e| panic!("32_BIT_ONLY={controls_32_only}: {e:?}"));
            let entry = super::super::super::certify::scan_entry_modes(&enc.words).unwrap();
            assert!(entry.half_modes, "32_BIT_ONLY={controls_32_only}: the module uses native f16");
            assert_eq!(entry.denorm64_preserve, controls_32_only, "ALL hosts never see width-64 modes");
            assert!(!entry.capabilities.contains(&cap::FLOAT64), "32_BIT_ONLY={controls_32_only}: never Float64");
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("32_BIT_ONLY={controls_32_only}: {e}"));
            }
            let other = w14_plan(module(), true, !controls_32_only);
            assert!(other.check_emission(&enc).is_err(), "32_BIT_ONLY={controls_32_only}: width-64 modes must match the host's float controls");
        }
    }

    #[test]
    fn nv_observation_keeps_szinp_and_omits_rte_and_denorm16() {
        use super::super::helpers::fixture::{ctx, plan_float};
        use super::super::super::contracts::{CertifiedRoute, FloatContract, SpirvEmitter, SpirvProfile};
        use super::super::super::wave::{build::*, select};
        for fp32 in [EntryFp32Mode::Unconstrained, EntryFp32Mode::FlushToZero, EntryFp32Mode::Preserve] {
            for half in [false, true] {
                for float in [FloatContract::Exact, FloatContract::NvObservation] {
                    let label = format!("{fp32:?} half={half} {float:?}");
                    let p = plan_float(fp32, float, half);
                    let mut c = ctx(&p);
                    if half {
                        c.s.f16();
                    }
                    let modes = mode_operands(&entry_modes(&mut c, 9, &[], &[]).unwrap());
                    let has = |m: u32, w: u32| modes.contains(&vec![m, w]);
                    let exact = float == FloatContract::Exact;
                    assert_eq!(has(mode::DENORM_FLUSH_TO_ZERO, 32), fp32 == EntryFp32Mode::FlushToZero, "{label}");
                    assert_eq!(has(mode::DENORM_PRESERVE, 32), fp32 == EntryFp32Mode::Preserve, "{label}");
                    assert_eq!(has(MODE_ROUNDING_MODE_RTE, 32), exact, "{label}");
                    assert!(has(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32), "{label}: SZINP 32 prevents fast-math NaN/zero folds");
                    assert_eq!(has(mode::DENORM_PRESERVE, 16), exact && half, "{label}");
                    assert_eq!(has(MODE_ROUNDING_MODE_RTE, 16), exact && half, "{label}");
                    assert_eq!(has(MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 16), half, "{label}: SZINP 16 whenever native_half + Float16");
                    assert_eq!(c.s.caps.contains(&CAP_ROUNDING_MODE_RTE), exact, "{label}");
                    assert!(c.s.caps.contains(&CAP_SIGNED_ZERO_INF_NAN_PRESERVE), "{label}");
                    assert_eq!(
                        c.s.caps.contains(&cap::DENORM_PRESERVE),
                        fp32 == EntryFp32Mode::Preserve || (exact && half),
                        "{label}"
                    );
                    assert_eq!(
                        c.s.caps.contains(&cap::DENORM_FLUSH_TO_ZERO),
                        fp32 == EntryFp32Mode::FlushToZero,
                        "{label}"
                    );
                    assert!(!c.s.caps.contains(&cap::FLOAT64), "{label}");
                }
            }
        }
        let fp = |precision: Precision| FpMode {
            precision,
            rounding: Rounding::NearestEven,
            nan: NanPolicy::PreservePayload,
            flush_input: false,
            flush_output: false,
            absolute: [false; 3],
            negate: [false; 3],
            negate_hi: [false; 3],
            scale: Scale::One,
            clamp: false,
            legacy: false,
            ieee: true,
            dx10_clamp: true,
        };
        let module = || {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let x = b.value(0, Ty::F16, Op::Bits(0x3c00));
            let y = b.value(0, Ty::F16, Op::Fp(FpOp::Add, args(&[x, x]), fp(Precision::Half)));
            let wide = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, args(&[y]), fp(Precision::Single)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            b.effect(0, |after| lds_store(after, zero, wide));
            b.m.lds_bytes = 4;
            b.m.verify().unwrap();
            b.m
        };
        for (preserve32, controls_32_only) in [(false, false), (true, false), (true, true)] {
            let m = module();
            let mut target = caps(Width::W32, true);
            target.profile = SpirvProfile::new(true, false, true, true, preserve32, preserve32);
            target.float_controls_32_only = controls_32_only;
            let mut o = options(target);
            o.float = FloatContract::NvObservation;
            let route = select(&m, &o).unwrap().request();
            let p = WavePlan::seal(CertifiedRoute::certify(m, o, route).unwrap());
            let enc = super::super::Emitter.encode(&p).unwrap_or_else(|e| panic!("{preserve32}/{controls_32_only}: {e:?}"));
            p.check_emission(&enc).unwrap_or_else(|e| panic!("{preserve32}/{controls_32_only}: {e:?}"));
            let entry = super::super::super::certify::scan_entry_modes(&enc.words).unwrap();
            assert!(!entry.half_modes && !entry.denorm64_preserve, "{preserve32}/{controls_32_only}");
            assert!(!entry.capabilities.contains(&CAP_ROUNDING_MODE_RTE), "{preserve32}/{controls_32_only}");
            assert!(entry.capabilities.contains(&CAP_SIGNED_ZERO_INF_NAN_PRESERVE), "{preserve32}/{controls_32_only}");
            assert_eq!(entry.capabilities.contains(&cap::DENORM_PRESERVE), preserve32, "{preserve32}/{controls_32_only}");
            assert!(!entry.capabilities.contains(&cap::DENORM_FLUSH_TO_ZERO), "{preserve32}/{controls_32_only}");
            assert!(!entry.capabilities.contains(&cap::FLOAT64), "{preserve32}/{controls_32_only}");
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                    .unwrap_or_else(|e| panic!("{preserve32}/{controls_32_only}: {e}"));
            }
        }
    }

    #[test]
    fn quad_ops_are_never_exempt() {
        let s = scan(&stream(&[(QUAD_BROADCAST, 5)]), &[], &[], true).unwrap();
        assert!(s.subgroup && s.derivative);
    }

    #[test]
    fn workgroup_barrier_without_proof_refuses_even_when_collectives_converge() {
        use super::super::super::contracts::{CertifiedRoute, V2Error};
        use super::super::super::ir::Width;
        use super::super::super::wave::{build, select};
        use super::super::types::{BARRIER_SEMANTICS, SCOPE_WORKGROUP};

        let barrier_stream = |scope: u32, sem: u32| {
            let mut w = Vec::new();
            inst(&mut w, op::FUNCTION, &[1, 2, 0, 3]);
            inst(&mut w, op::LABEL, &[4]);
            inst(&mut w, op::CONTROL_BARRIER, &[scope, scope, sem]);
            inst(&mut w, op::RETURN, &[]);
            inst(&mut w, op::FUNCTION_END, &[]);
            w
        };

        let maximal = w14_plan(build::Build::cs(Width::W32, [32, 1, 1]).m, false, false);
        assert!(maximal.execution().collectives_converge());
        assert!(maximal.execution().barriers.0.is_empty());

        let mut c = Ctx::new(&maximal).unwrap();
        let wg_scope = c.uc(SCOPE_WORKGROUP);
        let sem = c.uc(BARRIER_SEMANTICS);
        let wg_fn = barrier_stream(wg_scope, sem);
        let Err(V2Error::Refused(r)) = entry_modes(&mut c, 9, &wg_fn, &[]) else {
            panic!("workgroup barrier without proof must refuse even when collectives converge");
        };
        assert_eq!(r.obligation, "emitted barrier without a certified participation proof");

        let mut c_sg = Ctx::new(&maximal).unwrap();
        let sg_scope = c_sg.uc(SCOPE_SUBGROUP);
        let sg_sem = c_sg.uc(BARRIER_SEMANTICS);
        let sg_fn = barrier_stream(sg_scope, sg_sem);
        entry_modes(&mut c_sg, 9, &sg_fn, &[]).expect("subgroup barrier allowed when collectives converge");

        let independent = {
            let m = build::Build::cs(Width::W32, [32, 1, 1]).m;
            let o = build::options(build::caps(Width::W32, false));
            let route = select(&m, &o).unwrap().request();
            WavePlan::seal(CertifiedRoute::certify(m, o, route).unwrap())
        };
        assert!(!independent.execution().collectives_converge());
        let mut c_ind = Ctx::new(&independent).unwrap();
        let sg_scope_i = c_ind.uc(SCOPE_SUBGROUP);
        let sg_sem_i = c_ind.uc(BARRIER_SEMANTICS);
        let sg_fn_i = barrier_stream(sg_scope_i, sg_sem_i);
        let Err(V2Error::Refused(r)) = entry_modes(&mut c_ind, 9, &sg_fn_i, &[]) else {
            panic!("subgroup barrier must require collectives_converge");
        };
        assert_eq!(r.obligation, "subgroup op without a certified reconvergence mode");
    }
}
