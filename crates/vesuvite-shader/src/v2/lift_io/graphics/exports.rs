use super::super::super::contracts::{Phase, V2Error, refuse};
#[cfg(test)]
use super::super::super::contracts::Reflection;
use super::super::super::ir::{
    Args, CvtOp, ExecMask, ExportFormat, ExportTarget, FxSet, IoAccess, IoOp, MaskOp, Op, Ty,
};
#[cfg(test)]
use super::super::super::ir::{ImageOp, LodMode, MemOp, Module};
use super::super::super::lift_cfg::{Operand, Owner, PatchSite, SiteCx, SiteId, Skeleton};
use super::super::{SiteInfo, fp32, refuse_at};
use super::live_lanes;
#[cfg(test)]
use crate::{HwStage, NativeProgram, StageIo};
use crate::{ExportPatch, VsOutput, gfx10};

/// Which exports a stage may make.
#[derive(Clone, Copy)]
pub(in crate::v2::lift_io) enum Exports<'a> {
    Vs(&'a [VsOutput]),
    /// With the accepted export patch windows.
    Ps(&'a [PatchWindow]),
    Ms(&'a [VsOutput]),
}

fn param_target(outputs: &[VsOutput], n: u8, mesh: bool) -> Result<ExportTarget, &'static str> {
    let mut found = outputs.iter().filter(|o| o.param & 0x7F == n);
    match (found.next(), found.next()) {
        (Some(o), None) if mesh || o.param & 0x80 == 0 => Ok(ExportTarget::Param(n)),
        (Some(_), Some(_)) => Err("parameter export the stage data lists twice"),
        (None, _) if !mesh && outputs.is_empty() && n == 0 => Ok(ExportTarget::Param(0)),
        _ => Err("parameter export the stage data does not list"),
    }
}

/// A 16-bit parameter without a `pack2` partner: each channel's low half is its value, carried as `f32`.
fn half_param(stage: Exports<'_>, target: ExportTarget) -> bool {
    let (Exports::Vs(outputs) | Exports::Ms(outputs), ExportTarget::Param(n)) = (stage, target) else {
        return false;
    };
    outputs.iter().any(|o| o.param & 0x7F == n && o.fp16 && !o.pack2)
}

pub(in crate::v2::lift_io) fn export_target(stage: Exports<'_>, t: u8) -> Result<ExportTarget, &'static str> {
    match (stage, t) {
        (Exports::Ps(_), 0..=7) => Ok(ExportTarget::Mrt(t)),
        (Exports::Ps(_), 8) => Ok(ExportTarget::Z),
        (Exports::Ps(_), 9) => Ok(ExportTarget::Null),
        (Exports::Vs(_) | Exports::Ms(_), 12..=16) => Ok(ExportTarget::Pos(t - 12)),
        (Exports::Ms(_), 20) => Ok(ExportTarget::Prim),
        (Exports::Vs(o), 32..=63) => param_target(o, t - 32, false),
        (Exports::Ms(o), 32..=63) => param_target(o, t - 32, true),
        _ => Err("export target"),
    }
}

/// What runs after a site, by CFG reachability: helper-sensitive ops and visible memory effects.
#[derive(Debug, Default, PartialEq, Eq)]
struct Downstream {
    helper: bool,
    memory: bool,
}

fn downstream(s: &Skeleton, from: SiteId) -> Downstream {
    let m = s.module();
    let Some(start) = s.site(from) else {
        return Downstream {
            helper: true,
            memory: true,
        };
    };
    let mut blocks = FxSet::default();
    let mut stack: Vec<usize> = m
        .blocks
        .get(start.block.0)
        .map(|b| b.terminator.edges().map(|e| e.to.0).collect())
        .unwrap_or_default();
    while let Some(b) = stack.pop() {
        if blocks.insert(b)
            && let Some(block) = m.blocks.get(b)
        {
            stack.extend(block.terminator.edges().map(|e| e.to.0));
        }
    }
    let mut out = Downstream::default();
    let mut k = 0;
    while let Some(site) = s.site(SiteId(k)) {
        let later = (site.block == start.block && k > from.0) || blocks.contains(&site.block.0);
        k += 1;
        if !later {
            continue;
        }
        let values = site
            .defs
            .iter()
            .map(|d| d.value)
            .chain(site.effects.iter().map(|e| e.value));
        for v in values {
            let op = &m.values[v.index()].op;
            let t = op.traits();
            out.helper |= t.helper_sensitive || t.derivative;
            out.memory |= matches!(op, Op::Mem(_)) && t.volatile;
        }
    }
    out
}

/// Fill an `exp` site; a pixel `done vm` export also kills (or demotes, F263) the live lanes outside EXEC.
pub(in crate::v2::lift_io) fn fill_export(
    s: &mut Skeleton,
    site: &SiteInfo,
    stage: Exports<'_>,
) -> Result<(), V2Error> {
    let gfx10::Fields::Exp {
        target,
        src,
        compr,
        done,
        vm,
    } = site.fields
    else {
        return Err(refuse_at(site.offset, "export form"));
    };
    let pixel = matches!(stage, Exports::Ps(_));
    let target = export_target(stage, target).map_err(|why| refuse_at(site.offset, why))?;
    let expected = match stage {
        Exports::Ps(windows) => windows
            .iter()
            .find(|w| w.export == site.offset)
            .map(|w| w.site),
        _ => None,
    };
    if site.patch != expected {
        return Err(refuse_at(
            site.offset,
            "export patch site disagrees with the patch metadata",
        ));
    }
    let (last, valid) = site.patch.map_or((done, vm), |p| (p.done, p.vm));
    let kills = pixel && last && valid;
    let (after, kill_after) = match (kills, &site.effects[..]) {
        (false, &[a]) => (a, None),
        (true, &[a, k]) => (a, Some(k)),
        _ => return Err(refuse_at(site.offset, "export effect slots")),
    };
    let entry_exec = s.module().blocks[s.module().entry.0].exec.0;
    let rest = kill_after.map(|_| downstream(s, site.id));
    let mut cx = s.cx(site.id, Owner::D);
    let lanes = if pixel {
        live_lanes(&mut cx)
    } else {
        cx.exec()
    };
    let op = match site.patch {
        Some(p) => {
            if target != ExportTarget::Mrt(p.mrt) || !compr {
                return Err(refuse_at(site.offset, "export patch site"));
            }
            patch_export(&mut cx, &p)?
        }
        None => {
            let unpacked_half = !compr && half_param(stage, target);
            let mut data = Vec::new();
            for (k, ch) in src.iter().enumerate() {
                if ch.is_none() {
                    continue;
                }
                data.push(if unpacked_half {
                    let word = cx.read(Operand::Src(k as u8), Ty::U32)?;
                    let low = cx.push(Ty::U16, Op::Extract { value: word, index: 0 });
                    let half = cx.push(Ty::F16, Op::Bitcast(low));
                    let mode = fp32(cx.mode());
                    cx.push(Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[half]), mode))
                } else {
                    cx.read(Operand::Src(k as u8), Ty::U32)?
                });
            }
            let channels = (0..4)
                .filter(|&k| src[k].is_some())
                .fold(0, |m, k| m | 1 << k);
            IoOp::Export {
                target,
                format: if compr {
                    ExportFormat::Compressed16
                } else {
                    ExportFormat::Full32
                },
                data,
                channels,
                done,
                valid_mask: vm,
                slot: None,
            }
        }
    };
    let effect = cx.fill_effect(Op::Io(Box::new(IoAccess { after, op, lanes, guard: None })))?;
    let (Some(_), Some(rest)) = (kill_after, rest) else {
        return Ok(());
    };
    if rest.memory {
        return Err(refuse_at(
            site.offset,
            "memory effect after the final pixel export",
        ));
    }
    let exec = cx.exec().0;
    let killed = ExecMask(cx.push(
        Ty::Mask,
        Op::Mask(MaskOp::AndN2, Args::new(&[entry_exec, exec])),
    ));
    let op = if rest.helper {
        IoOp::Demote
    } else {
        IoOp::Kill { condition: None }
    };
    cx.fill_effect(Op::Io(Box::new(IoAccess {
        after: effect,
        op,
        lanes: killed,
        guard: None,
    })))?;
    Ok(())
}

/// The full 32-bit export the patch makes, from the window-entry SSA of its source VGPRs.
pub(super) fn patch_export(cx: &mut SiteCx<'_>, p: &PatchSite) -> Result<IoOp, V2Error> {
    let mut data = Vec::new();
    for (i, src) in p.srcs.iter().enumerate() {
        if src.is_some() != (p.channels >> i & 1 != 0) {
            return Err(cx.refuse(Phase::Lift, "export patch channels"));
        }
        if src.is_some() {
            data.push(cx.read(Operand::PatchSrc(i as u8), Ty::U32)?);
        }
    }
    Ok(IoOp::Export {
        target: ExportTarget::Mrt(p.mrt),
        format: ExportFormat::Full32Abgr,
        data,
        channels: p.channels,
        done: p.done,
        valid_mask: p.vm,
        slot: None,
    })
}

/// An accepted export patch: the original window and the patch site at its `exp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchWindow {
    pub site: PatchSite,
    /// Byte range of the window in `native.code`; patch sources read the registers at its start.
    pub window: std::ops::Range<usize>,
    /// Byte offset of the original compressed `exp`.
    pub export: usize,
    /// Window ALU instructions whose defs A must prove unused outside the window.
    pub internal: Vec<usize>,
}

fn is_nop(i: &gfx10::Instruction) -> bool {
    matches!(i.name(), Some("s_nop" | "v_nop"))
}

/// Interpret `patch` read-only against the decoded original `code` (§2.8.7 steps 1-4).
pub fn interpret_export_patch(
    code: &[gfx10::Instruction],
    patch: &ExportPatch,
    wave64: bool,
) -> Result<PatchWindow, V2Error> {
    let shape = |why| refuse(Phase::Decode, why);
    if patch.code.is_empty() {
        return Err(shape("export patch shape"));
    }
    let mut bytes: Vec<u8> = patch.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let len = bytes.len();
    bytes.extend(0xbf81_0000u32.to_le_bytes());
    let decoded: Vec<_> = gfx10::decode(&bytes)
        .map_err(|_| shape("export patch decode"))?
        .into_iter()
        .filter(|i| i.offset < len)
        .collect();
    let covered: usize = decoded.iter().map(|i| 4 * i.words.len()).sum();
    if covered != len {
        return Err(shape("export patch decode"));
    }
    let mut exp = None;
    for i in &decoded {
        match i.fields(wave64) {
            gfx10::Fields::Exp {
                target,
                src,
                compr: false,
                done,
                vm,
            } if target == patch.mrt && exp.is_none() => {
                let mut srcs = [None; 4];
                for (k, s) in src.iter().enumerate() {
                    srcs[k] = match s {
                        Some(gfx10::Operand::Vector { reg, .. }) => Some(*reg),
                        Some(_) => return Err(shape("export patch shape")),
                        None => None,
                    };
                }
                let channels = (0..4)
                    .filter(|&k| srcs[k].is_some())
                    .fold(0, |m, k| m | 1 << k);
                exp = Some(PatchSite {
                    mrt: patch.mrt,
                    channels,
                    srcs,
                    done,
                    vm,
                });
            }
            _ if is_nop(i) => {}
            _ => return Err(shape("export patch shape")),
        }
    }
    let site = exp.ok_or_else(|| shape("export patch shape"))?;
    let start = (patch.offset as usize).checked_mul(4);
    let window = start
        .and_then(|a| Some(a..a.checked_add(len)?))
        .ok_or_else(|| shape("export patch window"))?;
    let inside: Vec<_> = code.iter().filter(|i| window.contains(&i.offset)).collect();
    let mut at = window.start;
    for i in &inside {
        if i.offset != at {
            return Err(shape("export patch window"));
        }
        at += 4 * i.words.len();
    }
    if at != window.end {
        return Err(shape("export patch window"));
    }
    let mut export = None;
    let mut internal = Vec::new();
    for i in &inside {
        match (i.encoding, i.fields(wave64)) {
            (
                _,
                gfx10::Fields::Exp {
                    target,
                    compr: true,
                    ..
                },
            ) if target == patch.mrt && export.is_none() => export = Some(i.offset),
            _ if is_nop(i) => {}
            (
                gfx10::Encoding::Vop1
                | gfx10::Encoding::Vop2
                | gfx10::Encoding::Vop3
                | gfx10::Encoding::Vop3p,
                _,
            ) => internal.push(i.offset),
            _ => return Err(shape("export patch window shape")),
        }
    }
    let export = export.ok_or_else(|| shape("export patch window shape"))?;
    Ok(PatchWindow {
        site,
        window,
        export,
        internal,
    })
}

/// `export_patch_census`: compressed MRT exports of a PS and the patches that type them.
#[cfg(test)]
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PatchCensus {
    pub compressed_mrt: u32,
    pub patched: u32,
    pub refusals: Vec<(usize, &'static str)>,
}

#[cfg(test)]
pub fn export_patch_census(native: &NativeProgram, code: &[gfx10::Instruction]) -> PatchCensus {
    let mut out = PatchCensus::default();
    let StageIo::Ps { patches, .. } = &native.io else {
        return out;
    };
    let mut covered = FxSet::default();
    for p in patches {
        match interpret_export_patch(code, p, native.wave64) {
            Ok(w) => {
                covered.insert(w.export);
            }
            Err(V2Error::Refused(r)) => out.refusals.push((p.offset as usize * 4, r.obligation)),
            Err(_) => out
                .refusals
                .push((p.offset as usize * 4, "export patch input")),
        }
    }
    for i in code {
        if let gfx10::Fields::Exp {
            target: 0..=7,
            compr: true,
            ..
        } = i.fields(native.wave64)
        {
            out.compressed_mrt += 1;
            if covered.contains(&i.offset) {
                out.patched += 1;
            } else {
                out.refusals
                    .push((i.offset, "compressed export without a patch"));
            }
        }
    }
    out
}

/// F263: helper-lane, derivative and implicit-LOD sensitivity of a module, kept apart from CS promotion.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HelperUse {
    /// A pixel stage, the only one with helper lanes.
    pub pixel: bool,
    pub derivatives: bool,
    pub implicit_lod: bool,
    pub helper_lanes: bool,
    pub demote: bool,
}

#[cfg(test)]
impl HelperUse {
    /// Wave admission must keep helper lanes live and quad-complete.
    pub fn helper_aware(&self) -> bool {
        self.pixel && (self.derivatives || self.implicit_lod || self.helper_lanes || self.demote)
    }

    pub fn apply(&self, r: &mut Reflection) {
        r.helper_lanes = self.helper_aware();
        r.ps_quads = self.pixel.then_some(self.demote);
    }
}

#[cfg(test)]
pub fn helper_use(m: &Module) -> HelperUse {
    let mut out = HelperUse {
        pixel: m.stage == HwStage::Ps,
        ..HelperUse::default()
    };
    for v in &m.values {
        let t = v.op.traits();
        out.derivatives |= t.derivative;
        out.helper_lanes |= t.helper_sensitive;
        match &v.op {
            Op::Mem(a) => {
                out.implicit_lod |= matches!(
                    a.op,
                    MemOp::Image(
                        ImageOp::Sample {
                            lod: LodMode::Implicit | LodMode::Bias,
                            ..
                        } | ImageOp::Gather4 {
                            lod: LodMode::Implicit | LodMode::Bias,
                            ..
                        } | ImageOp::GetLod
                    )
                )
            }
            Op::Io(io) => out.demote |= io.op == IoOp::Demote,
            _ => {}
        }
    }
    out
}
