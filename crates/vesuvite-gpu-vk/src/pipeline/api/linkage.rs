use std::collections::HashMap;
use std::sync::Arc;

use vesuvite_gpu_abi::parity::{
    CreationPath, Decorations, IncompleteReason, InterfaceType, LinkCaps, ParitySink,
    PrimitiveIdWriteStatus, ProgramInterface, Validator, reflect_spirv_bytes, spv,
};
use vesuvite_gpu_abi::{ComputePipelineDesc, GraphicsPipelineDesc, ShaderBytecode};

struct StageSlot<'a> {
    location: u32,
    component: u32,
    ty: &'a InterfaceType,
    per_primitive: bool,
    flat: bool,
    no_perspective: bool,
    centroid: bool,
    sample: bool,
    per_vertex_bad: bool,
}

fn reflect_one(
    bc: &ShaderBytecode,
    exec_model: u32,
    label: &str,
    linkage_stage: bool,
    sink: Option<&dyn ParitySink>,
) -> Option<Arc<ProgramInterface>> {
    match reflect_spirv_bytes(bc.bytes(), exec_model, Some("main")) {
        Ok(iface) => Some(Arc::new(iface)),
        Err(err) => {
            if linkage_stage && let Some(sink) = sink {
                sink.record_incomplete(
                    Validator::Linkage,
                    IncompleteReason::MalformedSpirv,
                    &format!("{label} reflection failed: {err}"),
                );
            }
            None
        }
    }
}

pub(crate) fn reflect_graphics_stages(
    desc: &GraphicsPipelineDesc,
    is_mesh: bool,
    sink: &dyn ParitySink,
) -> (Vec<(u32, Arc<ProgramInterface>)>, bool) {
    let mut stages = Vec::with_capacity(3);
    let mut malformed = false;
    let has_ps = desc.ps.is_some();
    let has_gs = desc.gs.is_some();

    let stage0 = if is_mesh {
        desc.ms.as_ref().map(|bc| (spv::exec_model::MESH_EXT, bc, "ms"))
    } else {
        desc.vs.as_ref().map(|bc| (spv::exec_model::VERTEX, bc, "vs"))
    };
    if let Some((model, bc, label)) = stage0 {
        let needed = has_ps && !has_gs;
        if let Some(iface) = reflect_one(bc, model, label, needed, Some(sink)) {
            stages.push((model, iface));
        } else if needed {
            malformed = true;
        }
    }
    if let Some(gs) = desc.gs.as_ref() {
        let needed = has_ps;
        if let Some(iface) = reflect_one(gs, spv::exec_model::GEOMETRY, "gs", needed, Some(sink)) {
            stages.push((spv::exec_model::GEOMETRY, iface));
        } else if needed {
            malformed = true;
        }
    }
    if let Some(ps) = desc.ps.as_ref() {
        if let Some(iface) = reflect_one(ps, spv::exec_model::FRAGMENT, "ps", true, Some(sink)) {
            stages.push((spv::exec_model::FRAGMENT, iface));
        } else {
            malformed = true;
        }
    }
    (stages, malformed)
}

pub(super) fn reflect_compute_stage(
    desc: &ComputePipelineDesc,
) -> Vec<(u32, Arc<ProgramInterface>)> {
    reflect_one(&desc.cs, spv::exec_model::GL_COMPUTE, "cs", false, None)
        .map(|iface| vec![(spv::exec_model::GL_COMPUTE, iface)])
        .unwrap_or_default()
}

pub(crate) fn select_last_pre_rast_stage<'a>(
    stages: &'a [(u32, Arc<ProgramInterface>)],
) -> Option<(u32, &'a ProgramInterface)> {
    for model in [
        spv::exec_model::GEOMETRY,
        spv::exec_model::MESH_EXT,
        spv::exec_model::MESH_NV,
        spv::exec_model::VERTEX,
    ] {
        if let Some((_, iface)) = stages.iter().find(|(m, _)| *m == model) {
            return Some((model, iface.as_ref()));
        }
    }
    None
}

fn unwrap_per_vertex_array(ty: &InterfaceType) -> Result<&InterfaceType, ()> {
    match ty {
        InterfaceType::Array {
            elem,
            len: Some(3),
            ..
        } => Ok(elem.as_ref()),
        _ => Err(()),
    }
}

fn extract_slots<'a>(
    iface: &'a ProgramInterface,
    storage_class: u32,
    unwrap_mesh: bool,
    unwrap_per_vertex: bool,
) -> (Vec<StageSlot<'a>>, Vec<u32>) {
    let mut slots = Vec::new();
    let mut unlocated = Vec::new();
    for var in iface
        .variables
        .iter()
        .filter(|v| v.storage_class == storage_class && v.in_entry_interface)
    {
        if var.decorations.builtin.is_some() {
            continue;
        }
        let mut ty = &var.ty;
        if unwrap_mesh && let InterfaceType::Array { elem, .. } = ty {
            ty = elem.as_ref();
        }
        let mut per_vertex_bad = false;
        if unwrap_per_vertex && var.decorations.per_vertex {
            match unwrap_per_vertex_array(ty) {
                Ok(inner) => ty = inner,
                Err(()) => per_vertex_bad = true,
            }
        }
        if let Some(location) = var.decorations.location {
            slots.push(StageSlot {
                location,
                component: var.decorations.component.unwrap_or(0),
                ty,
                per_primitive: var.decorations.per_primitive,
                flat: var.decorations.flat,
                no_perspective: var.decorations.no_perspective,
                centroid: var.decorations.centroid,
                sample: var.decorations.sample,
                per_vertex_bad,
            });
            continue;
        }
        if let InterfaceType::Struct { members } = ty {
            for m in members {
                if m.decorations.builtin.is_some() {
                    continue;
                }
                let m_ty = &m.ty;
                let m_bad = per_vertex_bad;
                if let Some(location) = m.decorations.location {
                    slots.push(StageSlot {
                        location,
                        component: m.decorations.component.unwrap_or(0),
                        ty: m_ty,
                        per_primitive: var.decorations.per_primitive || m.decorations.per_primitive,
                        flat: var.decorations.flat || m.decorations.flat,
                        no_perspective: var.decorations.no_perspective
                            || m.decorations.no_perspective,
                        centroid: var.decorations.centroid || m.decorations.centroid,
                        sample: var.decorations.sample || m.decorations.sample,
                        per_vertex_bad: m_bad,
                    });
                } else if storage_class == spv::storage::INPUT {
                    unlocated.push(var.id);
                }
            }
        } else if storage_class == spv::storage::INPUT {
            unlocated.push(var.id);
        }
    }
    (slots, unlocated)
}

fn scalar_component_slots(ty: &InterfaceType) -> Option<u32> {
    match ty {
        InterfaceType::Float { width } | InterfaceType::Int { width, .. } => {
            Some(if *width == 64 { 2 } else { 1 })
        }
        InterfaceType::Bool => Some(1),
        _ => None,
    }
}

fn slot_footprint(loc: u32, comp: u32, ty: &InterfaceType) -> Result<Vec<(u32, u8)>, &'static str> {
    if comp >= 4 {
        return Err("component >= 4");
    }
    match ty {
        InterfaceType::Float { .. } | InterfaceType::Int { .. } | InterfaceType::Bool => {
            let w = scalar_component_slots(ty).unwrap_or(1);
            if (w == 2 && (comp & 1) != 0) || comp + w > 4 {
                return Err("scalar component out of range");
            }
            Ok(vec![(loc, ((1u8 << w) - 1) << comp)])
        }
        InterfaceType::Vector { elem, count } => {
            if *count == 0 || *count > 4 {
                return Err("invalid vector width");
            }
            let w = scalar_component_slots(elem).unwrap_or(1);
            if w == 2 && *count >= 3 {
                if comp != 0 {
                    return Err("64-bit wide vector must start at component 0");
                }
                let hi = if *count == 3 { 0b0011 } else { 0b1111 };
                return Ok(vec![(loc, 0b1111), (loc.saturating_add(1), hi)]);
            }
            let total = w.saturating_mul(*count);
            if (w == 2 && (comp & 1) != 0) || comp + total > 4 {
                return Err("vector component out of range");
            }
            Ok(vec![(loc, ((1u8 << total) - 1) << comp)])
        }
        InterfaceType::Matrix { col, cols } => {
            let base = slot_footprint(0, comp, col)?;
            let span = base.iter().map(|(l, _)| l + 1).max().unwrap_or(1);
            let mut out = Vec::new();
            for c in 0..(*cols).min(64) {
                for &(rel, mask) in &base {
                    out.push((loc.saturating_add(c.saturating_mul(span)).saturating_add(rel), mask));
                }
            }
            Ok(out)
        }
        InterfaceType::Array { elem, len, .. } => {
            let Some(n) = *len else {
                return Ok(vec![(loc, 0xF)]);
            };
            let base = slot_footprint(0, comp, elem)?;
            let span = base.iter().map(|(l, _)| l + 1).max().unwrap_or(1);
            let mut out = Vec::new();
            for i in 0..n.min(64) {
                for &(rel, mask) in &base {
                    out.push((loc.saturating_add(i.saturating_mul(span)).saturating_add(rel), mask));
                }
            }
            Ok(out)
        }
        InterfaceType::Struct { members } => {
            let mut out = Vec::new();
            let mut cur = loc;
            for m in members {
                if m.decorations.builtin.is_some() {
                    continue;
                }
                let m_loc = m.decorations.location.unwrap_or(cur);
                let m_comp = m.decorations.component.unwrap_or(0);
                let sub = slot_footprint(m_loc, m_comp, &m.ty)?;
                let span = sub
                    .iter()
                    .map(|(l, _)| l.saturating_sub(m_loc) + 1)
                    .max()
                    .unwrap_or(1);
                out.extend(sub);
                cur = m_loc.saturating_add(span);
            }
            if out.is_empty() {
                out.push((loc, 0xF));
            }
            Ok(out)
        }
        _ => Ok(vec![(loc, 0xF)]),
    }
}

fn footprints_overlap(a: &[(u32, u8)], b: &[(u32, u8)]) -> bool {
    a.iter()
        .any(|&(la, ma)| b.iter().any(|&(lb, mb)| la == lb && (ma & mb) != 0))
}

fn member_decorations_match(p: &Decorations, c: &Decorations, interp_must_match: bool) -> bool {
    let base = p.location == c.location
        && p.component.unwrap_or(0) == c.component.unwrap_or(0)
        && p.builtin == c.builtin
        && p.per_primitive == c.per_primitive
        && p.offset == c.offset
        && p.array_stride == c.array_stride
        && p.matrix_stride == c.matrix_stride
        && p.row_major == c.row_major
        && p.col_major == c.col_major
        && p.block == c.block;
    if !base {
        return false;
    }
    !interp_must_match
        || (p.flat, p.no_perspective, p.centroid, p.sample)
            == (c.flat, c.no_perspective, c.centroid, c.sample)
}

fn types_exact_eq(prod: &InterfaceType, cons: &InterfaceType, interp_must_match: bool) -> bool {
    match (prod, cons) {
        (InterfaceType::Void, InterfaceType::Void)
        | (InterfaceType::Bool, InterfaceType::Bool)
        | (InterfaceType::Sampler, InterfaceType::Sampler)
        | (InterfaceType::AccelerationStructure, InterfaceType::AccelerationStructure)
        | (InterfaceType::Opaque, InterfaceType::Opaque) => true,
        (
            InterfaceType::Int {
                width: pw,
                signed: ps,
            },
            InterfaceType::Int {
                width: cw,
                signed: cs,
            },
        ) => pw == cw && ps == cs,
        (InterfaceType::Float { width: pw }, InterfaceType::Float { width: cw }) => pw == cw,
        (
            InterfaceType::Vector {
                elem: pe,
                count: pc,
            },
            InterfaceType::Vector {
                elem: ce,
                count: cc,
            },
        ) => pc == cc && types_exact_eq(pe, ce, interp_must_match),
        (
            InterfaceType::Matrix { col: pc, cols: pn },
            InterfaceType::Matrix { col: cc, cols: cn },
        ) => pn == cn && types_exact_eq(pc, cc, interp_must_match),
        (
            InterfaceType::Array {
                elem: pe,
                len: pl,
                stride: ps,
            },
            InterfaceType::Array {
                elem: ce,
                len: cl,
                stride: cs,
            },
        ) => pl == cl && ps == cs && types_exact_eq(pe, ce, interp_must_match),
        (InterfaceType::Struct { members: pm }, InterfaceType::Struct { members: cm }) => {
            pm.len() == cm.len()
                && pm.iter().zip(cm.iter()).all(|(a, b)| {
                    a.index == b.index
                        && types_exact_eq(&a.ty, &b.ty, interp_must_match)
                        && member_decorations_match(
                            &a.decorations,
                            &b.decorations,
                            interp_must_match,
                        )
                })
        }
        _ => prod == cons,
    }
}

fn types_compatible(
    prod: &InterfaceType,
    cons: &InterfaceType,
    caps: LinkCaps,
    interp_must_match: bool,
) -> bool {
    if types_exact_eq(prod, cons, interp_must_match) {
        return true;
    }
    // Vulkan maintenance4 permits a wider producer vector only when both sides are vectors with identical element type.
    if caps.maintenance4
        && let (
            InterfaceType::Vector {
                elem: pe,
                count: pc,
            },
            InterfaceType::Vector {
                elem: ce,
                count: cc,
            },
        ) = (prod, cons)
    {
        return pc > cc && types_exact_eq(pe, ce, interp_must_match);
    }
    false
}

fn interp_eq(p: &StageSlot<'_>, c: &StageSlot<'_>) -> bool {
    (p.flat, p.no_perspective, p.centroid, p.sample)
        == (c.flat, c.no_perspective, c.centroid, c.sample)
}

fn consumer_reads_primitive_id(consumer: &ProgramInterface) -> bool {
    consumer
        .inputs()
        .filter(|v| v.in_entry_interface)
        .any(|v| {
            if v.decorations.builtin == Some(spv::builtin::PRIMITIVE_ID) {
                return true;
            }
            let mut cur = &v.ty;
            while let InterfaceType::Array { elem, .. } = cur {
                cur = elem.as_ref();
            }
            matches!(
                cur,
                InterfaceType::Struct { members }
                    if members.iter().any(|m| m.decorations.builtin == Some(spv::builtin::PRIMITIVE_ID))
            )
        })
}

fn check_primitive_id_linkage(
    producer: &ProgramInterface,
    producer_exec_model: u32,
    consumer: &ProgramInterface,
    sink: &dyn ParitySink,
) {
    let needs_prim_id = matches!(
        producer_exec_model,
        spv::exec_model::GEOMETRY | spv::exec_model::MESH_EXT | spv::exec_model::MESH_NV
    );
    if !needs_prim_id || !consumer_reads_primitive_id(consumer) {
        return;
    }
    match producer.primitive_id_write {
        PrimitiveIdWriteStatus::ProvenWritten => {}
        PrimitiveIdWriteStatus::Unprovable => sink.record_incomplete(
            Validator::Linkage,
            IncompleteReason::UnprovableWrite,
            &format!("producer model={producer_exec_model} PrimitiveId write unprovable"),
        ),
        PrimitiveIdWriteStatus::NotWritten | PrimitiveIdWriteStatus::NotRequired => {
            sink.record_fault(
                Validator::Linkage,
                "primitive_id_not_written",
                &format!("producer model={producer_exec_model} does not write PrimitiveId"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_consumer_slot(
    c: &StageSlot<'_>,
    c_fp: &[(u32, u8)],
    prod_slots: &[StageSlot<'_>],
    prod_fps: &[Result<Vec<(u32, u8)>, &'static str>],
    path: CreationPath,
    caps: LinkCaps,
    interp_must_match: bool,
    sink: &dyn ParitySink,
) {
    let exact: Vec<usize> = prod_slots
        .iter()
        .enumerate()
        .filter(|(_, p)| p.location == c.location && p.component == c.component)
        .map(|(i, _)| i)
        .collect();
    if exact.len() > 1 {
        sink.record_fault(Validator::Linkage, "component_overlap", &format!("duplicate producer loc={} comp={}", c.location, c.component));
        return;
    }
    if let Some(&idx) = exact.first() {
        let p = &prod_slots[idx];
        let overlap = match &prod_fps[idx] {
            Err(_) => true,
            Ok(p_fp) => prod_fps.iter().enumerate().any(|(j, fp)| {
                j != idx && fp.as_ref().is_ok_and(|o| footprints_overlap(p_fp, o) || footprints_overlap(c_fp, o))
            }),
        };
        if overlap {
            sink.record_fault(Validator::Linkage, "component_overlap", &format!("overlapping producer at loc={} comp={}", c.location, c.component));
        }
        if p.per_primitive != c.per_primitive {
            sink.record_fault(Validator::Linkage, "per_primitive_mismatch", &format!("loc={} comp={}", c.location, c.component));
        }
        if interp_must_match && !interp_eq(p, c) {
            sink.record_fault(Validator::Linkage, "interpolation_mismatch", &format!("loc={} comp={} path={path:?}", c.location, c.component));
        }
        if !types_compatible(p.ty, c.ty, caps, interp_must_match) {
            sink.record_fault(Validator::Linkage, "type_mismatch", &format!("loc={} comp={}", c.location, c.component));
        }
    } else if prod_fps.iter().any(|fp| fp.as_ref().is_ok_and(|p_fp| footprints_overlap(p_fp, c_fp))) {
        sink.record_fault(Validator::Linkage, "component_overlap", &format!("partial overlap at loc={} comp={}", c.location, c.component));
    } else if prod_slots.iter().any(|p| p.location == c.location) {
        sink.record_fault(Validator::Linkage, "component_mismatch", &format!("loc={} comp={}", c.location, c.component));
    } else {
        sink.record_fault(Validator::Linkage, "missing_location", &format!("loc={} comp={}", c.location, c.component));
    }
}

pub(crate) fn validate_stage_linkage(
    producer: &ProgramInterface,
    producer_exec_model: u32,
    consumer: &ProgramInterface,
    path: CreationPath,
    caps: LinkCaps,
    sink: &dyn ParitySink,
) {
    sink.record_witness(Validator::Linkage);
    let is_mesh = matches!(
        producer_exec_model,
        spv::exec_model::MESH_EXT | spv::exec_model::MESH_NV
    );
    let interp_must_match =
        path == CreationPath::GraphicsLibraries && !caps.independent_interpolation;
    let (prod_slots, _) = extract_slots(producer, spv::storage::OUTPUT, is_mesh, false);
    let (cons_slots, unlocated) = extract_slots(consumer, spv::storage::INPUT, false, true);
    for id in unlocated {
        sink.record_fault(Validator::Linkage, "unlocated_input", &format!("fragment input %{id} lacks Location"));
    }
    let prod_fps: Vec<Result<Vec<(u32, u8)>, &'static str>> = prod_slots
        .iter()
        .map(|s| slot_footprint(s.location, s.component, s.ty))
        .collect();
    let mut cons_occ: HashMap<u32, u8> = HashMap::new();
    for c in &cons_slots {
        if c.per_vertex_bad {
            sink.record_fault(Validator::Linkage, "invalid_per_vertex_array", &format!("loc={} comp={}", c.location, c.component));
            continue;
        }
        let c_fp = match slot_footprint(c.location, c.component, c.ty) {
            Ok(fp) => fp,
            Err(why) => {
                sink.record_fault(Validator::Linkage, "component_overlap", &format!("loc={} comp={}: {why}", c.location, c.component));
                continue;
            }
        };
        for &(l, mask) in &c_fp {
            let prev = cons_occ.entry(l).or_insert(0);
            if (*prev & mask) != 0 {
                sink.record_fault(Validator::Linkage, "component_overlap", &format!("duplicate consumer loc={l} mask={mask:#x}"));
            }
            *prev |= mask;
        }
        match_consumer_slot(c, &c_fp, &prod_slots, &prod_fps, path, caps, interp_must_match, sink);
    }
    check_primitive_id_linkage(producer, producer_exec_model, consumer, sink);
}
