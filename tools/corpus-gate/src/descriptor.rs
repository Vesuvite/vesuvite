use crate::parity::{
    AccessKind, BorrowedModule, DescriptorInspectResult, DescriptorUse, GateId, Issue,
    NumericClass, OriginClass, ViewMap, ViewTuple,
};
use crate::spirv::{extra_op, Inst, ModuleIndex, SpvType};
use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::types::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL, SET_BINDLESS, SET_SAMPLERS_PS,
    SET_SAMPLERS_STAGE0, dec, dim, img_fmt, op, storage,
};
use std::collections::{BTreeSet, HashMap, HashSet};

const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u16 = 305;
const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 307;
const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 308;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD: u16 = 309;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD: u16 = 310;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u16 = 311;
const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u16 = 312;
const OP_IMAGE_SPARSE_FETCH: u16 = 313;
const OP_IMAGE_SPARSE_GATHER: u16 = 314;
const OP_IMAGE_SPARSE_DREF_GATHER: u16 = 315;
const OP_IMAGE_SPARSE_READ: u16 = 320;
const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u16 = 231;

pub(crate) const fn is_view_heap_binding(binding: u32) -> bool {
    matches!(
        binding,
        BIND_SAMPLED_IMAGE | BIND_STORAGE_IMAGE | BIND_UNIFORM_TEXEL | BIND_STORAGE_TEXEL
    )
}

pub(crate) const fn expected_sampler_set(stage: HwStage) -> u32 {
    match stage {
        HwStage::Ps => SET_SAMPLERS_PS,
        _ => SET_SAMPLERS_STAGE0,
    }
}

pub(crate) const fn format_matches_scalar(
    format: u32,
    numeric_class: NumericClass,
    width: u32,
) -> bool {
    match format {
        img_fmt::UNKNOWN => true,
        img_fmt::RGBA32F..=img_fmt::R8_SNORM => {
            matches!(numeric_class, NumericClass::Float) && width <= 32
        }
        img_fmt::RGBA32I..=img_fmt::R8I => {
            matches!(numeric_class, NumericClass::Sint) && width <= 32
        }
        img_fmt::RGBA32UI..=img_fmt::R8UI => {
            matches!(numeric_class, NumericClass::Uint) && width <= 32
        }
        img_fmt::R64UI => matches!(numeric_class, NumericClass::Uint) && width == 64,
        img_fmt::R64I => matches!(numeric_class, NumericClass::Sint) && width == 64,
        _ => false,
    }
}

fn view_matches_binding(view: &ViewTuple, binding: u32) -> bool {
    if view.depth > 2 || !format_matches_scalar(view.format, view.numeric_class, view.width) {
        return false;
    }
    match binding {
        BIND_SAMPLED_IMAGE => {
            view.dim <= dim::CUBE
                && view.sampled_role == 1
                && (view.depth != 1 || view.numeric_class == NumericClass::Float)
        }
        BIND_STORAGE_IMAGE => {
            view.dim <= dim::CUBE && view.sampled_role == 2 && view.depth != 1
        }
        BIND_UNIFORM_TEXEL => {
            view.dim == dim::BUFFER
                && !view.arrayed
                && !view.multisampled
                && view.sampled_role == 1
                && view.depth != 1
        }
        BIND_STORAGE_TEXEL => {
            view.dim == dim::BUFFER
                && !view.arrayed
                && !view.multisampled
                && view.sampled_role == 2
                && view.depth != 1
        }
        _ => false,
    }
}

pub fn views_compatible(a: &ViewTuple, b: &ViewTuple, a_binding: u32, b_binding: u32) -> bool {
    if !view_matches_binding(a, a_binding) || !view_matches_binding(b, b_binding) {
        return false;
    }
    let a_is_texel = matches!(a_binding, BIND_UNIFORM_TEXEL | BIND_STORAGE_TEXEL);
    let b_is_texel = matches!(b_binding, BIND_UNIFORM_TEXEL | BIND_STORAGE_TEXEL);
    if a_is_texel != b_is_texel {
        return false;
    }
    if a.numeric_class != b.numeric_class || a.width != b.width {
        return false;
    }
    if a.dim != b.dim || a.arrayed != b.arrayed || a.multisampled != b.multisampled {
        return false;
    }
    if a.depth == 1 || b.depth == 1 {
        if a_binding != BIND_SAMPLED_IMAGE
            || b_binding != BIND_SAMPLED_IMAGE
            || a.numeric_class != NumericClass::Float
        {
            return false;
        }
    }
    a.format == img_fmt::UNKNOWN || b.format == img_fmt::UNKNOWN || a.format == b.format
}

pub(crate) fn descriptor_uses_compatible(a: &DescriptorUse, b: &DescriptorUse) -> bool {
    let (Some(va), Some(vb)) = (a.view, b.view) else {
        return false;
    };
    let eff_a = if a.is_depth_compare { ViewTuple { depth: 1, ..va } } else { va };
    let eff_b = if b.is_depth_compare { ViewTuple { depth: 1, ..vb } } else { vb };
    views_compatible(&eff_a, &eff_b, a.binding, b.binding)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum DescLeafKind {
    Image(ViewTuple),
    Sampler,
    StorageBuffer,
    AccelerationStructure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DescRef {
    set: u32,
    binding: u32,
    kind: DescLeafKind,
    is_array: bool,
    index_id: Option<u32>,
    is_texel_ptr: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ValueDescRefs {
    primary: BTreeSet<DescRef>,
    sampler: BTreeSet<DescRef>,
}

impl ValueDescRefs {
    fn extend_from(&mut self, other: &Self) -> bool {
        let before = self.primary.len() + self.sampler.len();
        self.primary.extend(other.primary.iter().copied());
        self.sampler.extend(other.sampler.iter().copied());
        self.primary.len() + self.sampler.len() != before
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct MatrixLayout {
    stride: Option<u32>,
    row_major: bool,
}

fn member_matrix_layout(
    index: &ModuleIndex<'_>,
    struct_ty: u32,
    member: u32,
) -> Result<MatrixLayout, String> {
    let mut stride: Option<u32> = None;
    let mut has_row_major = false;
    let mut has_col_major = false;
    if let Some(decs) = index.member_decorations.get(&(struct_ty, member)) {
        for d in decs {
            match d.decoration {
                dec::ROW_MAJOR => has_row_major = true,
                dec::COL_MAJOR => has_col_major = true,
                dec::MATRIX_STRIDE => {
                    let Some(&val) = d.literals.first() else {
                        return Err(format!(
                            "struct %{struct_ty} member {member} MatrixStride missing literal operand"
                        ));
                    };
                    if let Some(prev) = stride
                        && prev != val
                    {
                        return Err(format!(
                            "struct %{struct_ty} member {member} has conflicting MatrixStride {prev} vs {val}"
                        ));
                    }
                    stride = Some(val);
                }
                _ => {}
            }
        }
    }
    if has_row_major && has_col_major {
        return Err(format!(
            "struct %{struct_ty} member {member} declares both RowMajor and ColMajor"
        ));
    }
    Ok(MatrixLayout { stride, row_major: has_row_major })
}

fn type_byte_size(
    index: &ModuleIndex<'_>,
    type_id: u32,
    matrix_layout: Option<MatrixLayout>,
    visited: &mut HashSet<u32>,
) -> Result<u32, String> {
    if !visited.insert(type_id) {
        return Err(format!("cyclic type %{type_id} in push constant block"));
    }
    let res = match index.type_of(type_id) {
        Some(SpvType::Int { width, .. } | SpvType::Float { width }) => {
            if *width == 0 {
                Err(format!("zero-width scalar type %{type_id}"))
            } else {
                Ok(width.div_ceil(8))
            }
        }
        Some(SpvType::Vector { elem, count }) => {
            if *count == 0 {
                Err(format!("zero-component vector type %{type_id}"))
            } else {
                let elem_sz = type_byte_size(index, *elem, None, visited)?;
                elem_sz
                    .checked_mul(*count)
                    .ok_or_else(|| format!("vector type %{type_id} byte size overflows u32"))
            }
        }
        Some(SpvType::Matrix { col_ty, cols }) => {
            if *cols == 0 {
                Err(format!("zero-column matrix type %{type_id}"))
            } else if let Some(SpvType::Vector { elem, count: rows }) = index.type_of(*col_ty) {
                if *rows == 0 {
                    Err(format!("zero-row matrix column %{col_ty} in %{type_id}"))
                } else {
                    let elem_sz = type_byte_size(index, *elem, None, visited)?;
                    let col_sz = elem_sz
                        .checked_mul(*rows)
                        .ok_or_else(|| format!("matrix %{type_id} column size overflows u32"))?;
                    let row_sz = elem_sz
                        .checked_mul(*cols)
                        .ok_or_else(|| format!("matrix %{type_id} row size overflows u32"))?;
                    let row_major = matrix_layout.is_some_and(|m| m.row_major);
                    match matrix_layout.and_then(|m| m.stride) {
                        Some(stride) => {
                            let min_stride = if row_major { row_sz } else { col_sz };
                            if stride < min_stride {
                                Err(format!(
                                    "matrix %{type_id} MatrixStride {stride} smaller than required vector size {min_stride}"
                                ))
                            } else {
                                let major = if row_major { *rows } else { *cols };
                                major
                                    .checked_sub(1)
                                    .and_then(|n| n.checked_mul(stride))
                                    .and_then(|span| span.checked_add(min_stride))
                                    .ok_or_else(|| {
                                        format!("matrix %{type_id} strided size overflows u32")
                                    })
                            }
                        }
                        None => cols
                            .checked_mul(col_sz)
                            .ok_or_else(|| format!("matrix %{type_id} size overflows u32")),
                    }
                }
            } else {
                Err(format!("matrix %{type_id} column type %{col_ty} is not a vector"))
            }
        }
        Some(SpvType::Array { elem, len_const }) => {
            let len = index.const_u32(*len_const).ok_or_else(|| {
                format!("array %{type_id} length %{len_const} is not a u32 constant")
            })?;
            if len == 0 {
                Err(format!("array %{type_id} has zero length"))
            } else {
                let elem_sz = type_byte_size(index, *elem, matrix_layout, visited)?;
                match index.decoration_literal(type_id, dec::ARRAY_STRIDE) {
                    Some(s) if s < elem_sz => Err(format!(
                        "array %{type_id} ArrayStride {s} smaller than element size {elem_sz}"
                    )),
                    Some(s) => len
                        .checked_sub(1)
                        .and_then(|n| n.checked_mul(s))
                        .and_then(|span| span.checked_add(elem_sz))
                        .ok_or_else(|| format!("array %{type_id} byte size overflows u32")),
                    None => elem_sz
                        .checked_mul(len)
                        .ok_or_else(|| format!("array %{type_id} byte size overflows u32")),
                }
            }
        }
        Some(SpvType::Struct { fields }) => {
            let mut end = 0u32;
            for (idx, &fty) in fields.iter().enumerate() {
                let member = idx as u32;
                let off = index.member_offset(type_id, member).ok_or_else(|| {
                    format!("struct %{type_id} member {member} missing Offset decoration")
                })?;
                let mlayout = member_matrix_layout(index, type_id, member)?;
                let sz = type_byte_size(index, fty, Some(mlayout), visited)?;
                let member_end = off.checked_add(sz).ok_or_else(|| {
                    format!("struct %{type_id} member {member} byte range overflows u32")
                })?;
                end = end.max(member_end);
            }
            Ok(end)
        }
        Some(other) => Err(format!("unhandled push constant type %{type_id}: {other:?}")),
        None => Err(format!("unresolved push constant type %{type_id}")),
    };
    visited.remove(&type_id);
    res
}

fn build_view_tuple(
    index: &ModuleIndex<'_>,
    var_id: u32,
    img: &crate::spirv::SpvImageType,
    issues: &mut Vec<Issue>,
) -> Option<ViewTuple> {
    let Some(scalar) = index.scalar_type(img.sampled_type) else {
        issues.push(Issue::error(
            GateId::G1Descriptors,
            "unresolved_scalar_type",
            format!("variable %{var_id} OpTypeImage has unresolved sampled scalar type %{}", img.sampled_type),
        ));
        return None;
    };
    let (numeric_class, width) = NumericClass::from_spv_scalar(scalar);
    Some(ViewTuple {
        dim: img.dim,
        depth: img.depth,
        arrayed: img.arrayed,
        multisampled: img.multisampled,
        sampled_role: img.sampled,
        numeric_class,
        width,
        format: img.format,
    })
}

fn classify_descriptor_global(
    index: &ModuleIndex<'_>,
    stage: HwStage,
    var: &crate::spirv::SpvVariable,
    set: u32,
    binding: u32,
    issues: &mut Vec<Issue>,
) -> Option<DescRef> {
    let unwrapped = match index.unwrap_descriptor_type(var.result_type) {
        Ok(u) => u,
        Err(err) => {
            issues.push(Issue::error(
                GateId::G1Descriptors,
                "malformed_descriptor_type",
                format!("variable %{}: {err}", var.id),
            ));
            return None;
        }
    };
    let sc = unwrapped.storage_class.unwrap_or(var.storage_class);
    let leaf = index.type_of(unwrapped.leaf_type_id);
    if set == SET_BINDLESS {
        match binding {
            BIND_SAMPLED_IMAGE | BIND_STORAGE_IMAGE | BIND_UNIFORM_TEXEL | BIND_STORAGE_TEXEL => {
                if sc != storage::UNIFORM_CONSTANT {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "descriptor_kind_mismatch",
                        format!("set 0 binding {binding} variable %{} must use UniformConstant storage class, got {sc}", var.id),
                    ));
                    return None;
                }
                let Some(SpvType::Image(img)) = leaf else {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "descriptor_kind_mismatch",
                        format!("set 0 binding {binding} variable %{} must be OpTypeImage, got {leaf:?}", var.id),
                    ));
                    return None;
                };
                let vt = build_view_tuple(index, var.id, img, issues)?;
                if !view_matches_binding(&vt, binding) {
                    let code = if vt.depth == 1
                        && (binding != BIND_SAMPLED_IMAGE || vt.numeric_class != NumericClass::Float)
                    {
                        "depth_compare_invalid_view"
                    } else {
                        "descriptor_kind_mismatch"
                    };
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        code,
                        format!("set 0 binding {binding} variable %{} image tuple {vt:?} violates binding contract", var.id),
                    ));
                    return None;
                }
                Some(DescRef {
                    set,
                    binding,
                    kind: DescLeafKind::Image(vt),
                    is_array: unwrapped.is_array,
                    index_id: None,
                    is_texel_ptr: false,
                })
            }
            BIND_STORAGE_BUFFER => {
                let valid_sc = sc == storage::STORAGE_BUFFER
                    || (sc == storage::UNIFORM
                        && index.has_decoration(unwrapped.leaf_type_id, dec::BUFFER_BLOCK));
                let valid_ty = matches!(leaf, Some(SpvType::Struct { .. }));
                if !valid_sc || !valid_ty {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "descriptor_kind_mismatch",
                        format!("set 0 binding {binding} variable %{} must be a StorageBuffer struct, got storage {sc} type {leaf:?}", var.id),
                    ));
                    return None;
                }
                Some(DescRef {
                    set,
                    binding,
                    kind: DescLeafKind::StorageBuffer,
                    is_array: unwrapped.is_array,
                    index_id: None,
                    is_texel_ptr: false,
                })
            }
            BIND_SAMPLER_HEAP => {
                if sc != storage::UNIFORM_CONSTANT || !matches!(leaf, Some(SpvType::Sampler)) {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "descriptor_kind_mismatch",
                        format!("set 0 binding {binding} variable %{} must be UniformConstant OpTypeSampler, got storage {sc} type {leaf:?}", var.id),
                    ));
                    return None;
                }
                Some(DescRef {
                    set,
                    binding,
                    kind: DescLeafKind::Sampler,
                    is_array: unwrapped.is_array,
                    index_id: None,
                    is_texel_ptr: false,
                })
            }
            BIND_TLAS => {
                if sc != storage::UNIFORM_CONSTANT
                    || !matches!(leaf, Some(SpvType::AccelerationStructure))
                {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "descriptor_kind_mismatch",
                        format!("set 0 binding {binding} variable %{} must be UniformConstant OpTypeAccelerationStructureKHR, got storage {sc} type {leaf:?}", var.id),
                    ));
                    return None;
                }
                Some(DescRef {
                    set,
                    binding,
                    kind: DescLeafKind::AccelerationStructure,
                    is_array: unwrapped.is_array,
                    index_id: None,
                    is_texel_ptr: false,
                })
            }
            _ => {
                issues.push(Issue::error(
                    GateId::G1Descriptors,
                    "unexpected_descriptor_binding",
                    format!("set 0 variable %{} declares unsupported binding {binding}", var.id),
                ));
                None
            }
        }
    } else if set == SET_SAMPLERS_STAGE0 || set == SET_SAMPLERS_PS {
        let want_set = expected_sampler_set(stage);
        if set != want_set {
            issues.push(Issue::error(
                GateId::G1Descriptors,
                "wrong_static_sampler_set",
                format!("stage {stage:?} variable %{} uses static sampler set {set}, expected set {want_set}", var.id),
            ));
            return None;
        }
        if sc != storage::UNIFORM_CONSTANT
            || unwrapped.is_array
            || !matches!(leaf, Some(SpvType::Sampler))
        {
            issues.push(Issue::error(
                GateId::G1Descriptors,
                "descriptor_kind_mismatch",
                format!("static sampler set {set} binding {binding} variable %{} must be a non-array UniformConstant OpTypeSampler", var.id),
            ));
            return None;
        }
        Some(DescRef {
            set,
            binding,
            kind: DescLeafKind::Sampler,
            is_array: false,
            index_id: None,
            is_texel_ptr: false,
        })
    } else {
        issues.push(Issue::error(
            GateId::G1Descriptors,
            "unexpected_descriptor_set",
            format!("variable %{} declares unsupported descriptor set {set} binding {binding}", var.id),
        ));
        None
    }
}

fn is_descriptor_handle_type(index: &ModuleIndex<'_>, type_id: u32) -> bool {
    matches!(
        index.type_of(type_id),
        Some(
            SpvType::Image(_)
                | SpvType::Sampler
                | SpvType::SampledImage { .. }
                | SpvType::AccelerationStructure
                | SpvType::Pointer { .. }
        )
    )
}

fn function_param_ids(index: &ModuleIndex<'_>, func_id: u32) -> Vec<u32> {
    let Some(func) = index.function(func_id) else {
        return Vec::new();
    };
    let mut params = Vec::new();
    for inst in index.function_instructions(func).iter().skip(1) {
        if inst.opcode == op::FUNCTION_PARAMETER && inst.operands.len() >= 2 {
            params.push(inst.operands[1]);
        } else {
            break;
        }
    }
    params
}

fn propagate_descriptor_refs(
    index: &ModuleIndex<'_>,
    reachable_funcs: &[u32],
    initial: HashMap<u32, ValueDescRefs>,
) -> HashMap<u32, ValueDescRefs> {
    let mut refs = initial;
    let params_by_func: HashMap<u32, Vec<u32>> = reachable_funcs
        .iter()
        .map(|&fid| (fid, function_param_ids(index, fid)))
        .collect();
    let mut func_returns: HashMap<u32, ValueDescRefs> = HashMap::new();

    for _ in 0..64 {
        let mut changed = false;
        for &fid in reachable_funcs {
            let Some(func) = index.function(fid) else {
                continue;
            };
            for &inst in index.function_instructions(func) {
                match inst.opcode {
                    op::ACCESS_CHAIN
                    | op::IN_BOUNDS_ACCESS_CHAIN
                    | extra_op::PTR_ACCESS_CHAIN
                    | extra_op::IN_BOUNDS_PTR_ACCESS_CHAIN
                        if inst.operands.len() >= 3 =>
                    {
                        let res_id = inst.operands[1];
                        let base = inst.operands[2];
                        let first_idx_pos = if matches!(
                            inst.opcode,
                            extra_op::PTR_ACCESS_CHAIN | extra_op::IN_BOUNDS_PTR_ACCESS_CHAIN
                        ) {
                            4
                        } else {
                            3
                        };
                        let first_idx = inst.operands.get(first_idx_pos).copied();
                        if let Some(base_refs) = refs.get(&base).cloned() {
                            let base_is_desc_arr = index
                                .value_pointer_info(base)
                                .and_then(|(_, pt)| index.type_of(pt))
                                .is_some_and(|t| {
                                    matches!(t, SpvType::Array { .. } | SpvType::RuntimeArray { .. })
                                });
                            let entry = refs.entry(res_id).or_default();
                            for mut r in base_refs.primary {
                                if r.index_id.is_none() && (r.is_array || base_is_desc_arr) {
                                    r.index_id = first_idx;
                                }
                                if entry.primary.insert(r) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ if let Some(src) = inst.copied_or_broadcast_value() => {
                        let res_id = inst.operands[1];
                        if let Some(src_refs) = refs.get(&src).cloned() {
                            if refs.entry(res_id).or_default().extend_from(&src_refs) {
                                changed = true;
                            }
                        }
                    }
                    op::SELECT if inst.operands.len() >= 5 => {
                        let res_id = inst.operands[1];
                        let a = refs.get(&inst.operands[3]).cloned();
                        let b = refs.get(&inst.operands[4]).cloned();
                        if a.is_some() || b.is_some() {
                            let entry = refs.entry(res_id).or_default();
                            if let Some(ar) = a
                                && entry.extend_from(&ar)
                            {
                                changed = true;
                            }
                            if let Some(br) = b
                                && entry.extend_from(&br)
                            {
                                changed = true;
                            }
                        }
                    }
                    op::PHI if inst.operands.len() >= 4 => {
                        let res_id = inst.operands[1];
                        let mut merged = ValueDescRefs::default();
                        for pair in inst.operands[2..].chunks_exact(2) {
                            if let Some(in_refs) = refs.get(&pair[0]) {
                                merged.extend_from(in_refs);
                            }
                        }
                        if (!merged.primary.is_empty() || !merged.sampler.is_empty())
                            && refs.entry(res_id).or_default().extend_from(&merged)
                        {
                            changed = true;
                        }
                    }
                    op::LOAD if inst.operands.len() >= 3 => {
                        let res_ty = inst.operands[0];
                        let res_id = inst.operands[1];
                        let ptr = inst.operands[2];
                        if is_descriptor_handle_type(index, res_ty)
                            && let Some(ptr_refs) = refs.get(&ptr).cloned()
                            && refs.entry(res_id).or_default().extend_from(&ptr_refs)
                        {
                            changed = true;
                        }
                    }
                    op::SAMPLED_IMAGE if inst.operands.len() >= 4 => {
                        let res_id = inst.operands[1];
                        let img = refs.get(&inst.operands[2]).cloned();
                        let samp = refs.get(&inst.operands[3]).cloned();
                        if img.is_some() || samp.is_some() {
                            let entry = refs.entry(res_id).or_default();
                            let before = entry.primary.len() + entry.sampler.len();
                            if let Some(ir) = img {
                                entry.primary.extend(ir.primary);
                            }
                            if let Some(sr) = samp {
                                entry.sampler.extend(sr.primary);
                            }
                            if entry.primary.len() + entry.sampler.len() != before {
                                changed = true;
                            }
                        }
                    }
                    op::IMAGE if inst.operands.len() >= 3 => {
                        let res_id = inst.operands[1];
                        let si = inst.operands[2];
                        if let Some(si_refs) = refs.get(&si).cloned() {
                            let entry = refs.entry(res_id).or_default();
                            let before = entry.primary.len();
                            entry.primary.extend(si_refs.primary);
                            if entry.primary.len() != before {
                                changed = true;
                            }
                        }
                    }
                    op::IMAGE_TEXEL_POINTER if inst.operands.len() >= 5 => {
                        let res_id = inst.operands[1];
                        let img_ptr = inst.operands[2];
                        if let Some(ptr_refs) = refs.get(&img_ptr).cloned() {
                            let entry = refs.entry(res_id).or_default();
                            for mut r in ptr_refs.primary {
                                r.is_texel_ptr = true;
                                if entry.primary.insert(r) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    op::FUNCTION_CALL if inst.operands.len() >= 3 => {
                        let res_id = inst.operands[1];
                        let callee = inst.operands[2];
                        if let Some(params) = params_by_func.get(&callee) {
                            for (&param_id, &arg_id) in params.iter().zip(&inst.operands[3..]) {
                                if let Some(arg_refs) = refs.get(&arg_id).cloned()
                                    && refs.entry(param_id).or_default().extend_from(&arg_refs)
                                {
                                    changed = true;
                                }
                            }
                        }
                        if let Some(ret_refs) = func_returns.get(&callee).cloned()
                            && refs.entry(res_id).or_default().extend_from(&ret_refs)
                        {
                            changed = true;
                        }
                    }
                    op::RETURN_VALUE if !inst.operands.is_empty() => {
                        let val = inst.operands[0];
                        if let Some(val_refs) = refs.get(&val).cloned()
                            && func_returns.entry(fid).or_default().extend_from(&val_refs)
                        {
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    refs
}

enum UseKind {
    SampledImageOp { operand: u32, access_kind: AccessKind, is_depth_compare: bool },
    ImageFetch { operand: u32 },
    ImageStorage { operand: u32, access_kind: AccessKind },
    ImageQuery { operand: u32 },
    Atomic { ptr_operand: u32 },
    BufferLoad { ptr_operand: u32 },
    BufferStore { ptr_operand: u32 },
    BufferCopy { dst_operand: u32, src_operand: u32 },
    BufferArrayLen { ptr_operand: u32 },
    RayAccel { operand: u32 },
}

fn classify_use_inst(inst: Inst<'_>) -> Option<UseKind> {
    match inst.opcode {
        op::IMAGE_SAMPLE_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
        | op::IMAGE_GATHER
        | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_GATHER
            if inst.operands.len() >= 3 =>
        {
            Some(UseKind::SampledImageOp {
                operand: inst.operands[2],
                access_kind: AccessKind::Sampled,
                is_depth_compare: false,
            })
        }
        op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | op::IMAGE_DREF_GATHER
        | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
        | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
        | OP_IMAGE_SPARSE_DREF_GATHER
            if inst.operands.len() >= 3 =>
        {
            Some(UseKind::SampledImageOp {
                operand: inst.operands[2],
                access_kind: AccessKind::Sampled,
                is_depth_compare: true,
            })
        }
        op::IMAGE_QUERY_LOD if inst.operands.len() >= 3 => Some(UseKind::SampledImageOp {
            operand: inst.operands[2],
            access_kind: AccessKind::Query,
            is_depth_compare: false,
        }),
        op::IMAGE_FETCH | OP_IMAGE_SPARSE_FETCH if inst.operands.len() >= 3 => {
            Some(UseKind::ImageFetch { operand: inst.operands[2] })
        }
        op::IMAGE_READ | OP_IMAGE_SPARSE_READ if inst.operands.len() >= 3 => {
            Some(UseKind::ImageStorage {
                operand: inst.operands[2],
                access_kind: AccessKind::StorageRead,
            })
        }
        op::IMAGE_WRITE if !inst.operands.is_empty() => Some(UseKind::ImageStorage {
            operand: inst.operands[0],
            access_kind: AccessKind::StorageWrite,
        }),
        op::IMAGE_QUERY_FORMAT
        | op::IMAGE_QUERY_ORDER
        | op::IMAGE_QUERY_SIZE_LOD
        | op::IMAGE_QUERY_SIZE
        | op::IMAGE_QUERY_LEVELS
        | op::IMAGE_QUERY_SAMPLES
            if inst.operands.len() >= 3 =>
        {
            Some(UseKind::ImageQuery { operand: inst.operands[2] })
        }
        op::ATOMIC_STORE | op::ATOMIC_FLAG_CLEAR if !inst.operands.is_empty() => {
            Some(UseKind::Atomic { ptr_operand: inst.operands[0] })
        }
        opc if (op::is_atomic(opc) || opc == OP_ATOMIC_COMPARE_EXCHANGE_WEAK)
            && inst.operands.len() >= 3 =>
        {
            Some(UseKind::Atomic { ptr_operand: inst.operands[2] })
        }
        op::LOAD if inst.operands.len() >= 3 => Some(UseKind::BufferLoad { ptr_operand: inst.operands[2] }),
        op::STORE if !inst.operands.is_empty() => Some(UseKind::BufferStore { ptr_operand: inst.operands[0] }),
        op::COPY_MEMORY | op::COPY_MEMORY_SIZED if inst.operands.len() >= 2 => Some(UseKind::BufferCopy {
            dst_operand: inst.operands[0],
            src_operand: inst.operands[1],
        }),
        op::ARRAY_LENGTH if inst.operands.len() >= 3 => {
            Some(UseKind::BufferArrayLen { ptr_operand: inst.operands[2] })
        }
        op::RAY_QUERY_INITIALIZE_KHR if inst.operands.len() >= 2 => {
            Some(UseKind::RayAccel { operand: inst.operands[1] })
        }
        extra_op::TRACE_RAY_KHR if !inst.operands.is_empty() => {
            Some(UseKind::RayAccel { operand: inst.operands[0] })
        }
        _ => None,
    }
}

fn push_use(
    view_map: &mut ViewMap,
    inst: Inst<'_>,
    r: DescRef,
    access_kind: AccessKind,
    is_depth_compare: bool,
) {
    let view = match r.kind {
        DescLeafKind::Image(vt) => Some(vt),
        _ => None,
    };
    if r.set == SET_BINDLESS
        && let Some(vt) = view
    {
        view_map.image_views_by_binding.entry(r.binding).or_default().insert(vt);
    }
    view_map.uses.push(DescriptorUse {
        inst_offset: inst.word_offset,
        opcode: inst.opcode,
        set: r.set,
        binding: r.binding,
        access_kind,
        is_depth_compare,
        view,
        index_id: r.index_id,
        origin: OriginClass::DynamicOrUnknown,
    });
}

pub fn reflect_view_map(index: &ModuleIndex<'_>, stage: HwStage) -> Result<ViewMap, Vec<Issue>> {
    let mut view_map = ViewMap::default();
    let mut issues = Vec::new();
    let mut initial_refs: HashMap<u32, ValueDescRefs> = HashMap::new();

    for var in index.global_variables() {
        if var.storage_class == storage::PUSH_CONSTANT {
            match index.pointer_type(var.result_type) {
                Some((_, pointee)) => {
                    let mut visited = HashSet::new();
                    match type_byte_size(index, pointee, None, &mut visited) {
                        Ok(sz) => {
                            view_map.push_constant_size =
                                Some(view_map.push_constant_size.map_or(sz, |prev| prev.max(sz)));
                        }
                        Err(err) => {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "push_constant_layout_error",
                                format!("push constant variable %{}: {err}", var.id),
                            ));
                        }
                    }
                }
                None => {
                    issues.push(Issue::error(
                        GateId::G1Descriptors,
                        "push_constant_layout_error",
                        format!(
                            "push constant variable %{} has non-pointer type %{}",
                            var.id, var.result_type
                        ),
                    ));
                }
            }
            continue;
        }
        let set = index.descriptor_set(var.id);
        let binding = index.binding(var.id);
        let is_desc_storage = matches!(
            var.storage_class,
            storage::UNIFORM_CONSTANT | storage::UNIFORM | storage::STORAGE_BUFFER
        );
        if set.is_none() && binding.is_none() && !is_desc_storage {
            continue;
        }
        let (Some(set), Some(binding)) = (set, binding) else {
            issues.push(Issue::error(
                GateId::G1Descriptors,
                "incomplete_descriptor_decoration",
                format!("global variable %{} missing DescriptorSet ({set:?}) or Binding ({binding:?})", var.id),
            ));
            continue;
        };
        if let Some(desc_ref) = classify_descriptor_global(index, stage, var, set, binding, &mut issues) {
            if set == SET_BINDLESS {
                view_map.set0_bindings.insert(binding);
            } else {
                view_map.static_sampler_sets.entry(set).or_default().insert(binding);
            }
            initial_refs.entry(var.id).or_default().primary.insert(desc_ref);
        }
    }

    let reachable_set = index.reachable_functions();
    let reachable_funcs: Vec<u32> = index
        .functions
        .iter()
        .map(|f| f.id)
        .filter(|id| reachable_set.contains(id))
        .collect();
    let refs = propagate_descriptor_refs(index, &reachable_funcs, initial_refs);
    let want_sampler_set = expected_sampler_set(stage);

    for &fid in &reachable_funcs {
        let Some(func) = index.function(fid) else {
            continue;
        };
        for &inst in index.function_instructions(func) {
            let Some(use_kind) = classify_use_inst(inst) else {
                continue;
            };
            match use_kind {
                UseKind::SampledImageOp { operand, access_kind, is_depth_compare } => {
                    let Some(vrefs) = refs.get(&operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set != SET_BINDLESS || r.binding != BIND_SAMPLED_IMAGE {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: sampled op {} used set {} binding {}, expected set 0 binding 0", inst.word_offset, inst.opcode, r.set, r.binding),
                            ));
                            continue;
                        }
                        if is_depth_compare
                            && !matches!(r.kind, DescLeafKind::Image(vt) if vt.numeric_class == NumericClass::Float)
                        {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "depth_compare_invalid_view",
                                format!("word {}: depth-compare op {} requires Float sampled image, got {:?}", inst.word_offset, inst.opcode, r.kind),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, access_kind, is_depth_compare);
                    }
                    for &sr in &vrefs.sampler {
                        let valid_sampler = (sr.set == SET_BINDLESS && sr.binding == BIND_SAMPLER_HEAP)
                            || sr.set == want_sampler_set;
                        if !valid_sampler || sr.kind != DescLeafKind::Sampler {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: sampled op {} used invalid sampler set {} binding {}", inst.word_offset, inst.opcode, sr.set, sr.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, sr, access_kind, false);
                    }
                }
                UseKind::ImageFetch { operand } => {
                    let Some(vrefs) = refs.get(&operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set != SET_BINDLESS
                            || !matches!(r.binding, BIND_SAMPLED_IMAGE | BIND_UNIFORM_TEXEL)
                        {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: OpImageFetch used set {} binding {}, expected set 0 binding 0 or 3", inst.word_offset, r.set, r.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, AccessKind::Sampled, false);
                    }
                }
                UseKind::ImageStorage { operand, access_kind } => {
                    let Some(vrefs) = refs.get(&operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set != SET_BINDLESS
                            || !matches!(r.binding, BIND_STORAGE_IMAGE | BIND_STORAGE_TEXEL)
                        {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: storage image op {} used set {} binding {}, expected set 0 binding 1 or 6", inst.word_offset, inst.opcode, r.set, r.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, access_kind, false);
                    }
                }
                UseKind::ImageQuery { operand } => {
                    let Some(vrefs) = refs.get(&operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set != SET_BINDLESS || !is_view_heap_binding(r.binding) {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: image query op {} used set {} binding {}", inst.word_offset, inst.opcode, r.set, r.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, AccessKind::Query, false);
                    }
                }
                UseKind::Atomic { ptr_operand } => {
                    let Some(vrefs) = refs.get(&ptr_operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        let valid_image_atomic = r.is_texel_ptr
                            && r.set == SET_BINDLESS
                            && matches!(r.binding, BIND_STORAGE_IMAGE | BIND_STORAGE_TEXEL);
                        let valid_buf_atomic = r.set == SET_BINDLESS
                            && r.binding == BIND_STORAGE_BUFFER
                            && r.kind == DescLeafKind::StorageBuffer;
                        if !valid_image_atomic && !valid_buf_atomic {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: atomic op {} used invalid descriptor set {} binding {}", inst.word_offset, inst.opcode, r.set, r.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, AccessKind::StorageAtomic, false);
                    }
                }
                UseKind::BufferLoad { ptr_operand } => {
                    let Some(vrefs) = refs.get(&ptr_operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set == SET_BINDLESS && r.binding == BIND_STORAGE_BUFFER {
                            push_use(&mut view_map, inst, r, AccessKind::StorageRead, false);
                        }
                    }
                }
                UseKind::BufferStore { ptr_operand } => {
                    let Some(vrefs) = refs.get(&ptr_operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set == SET_BINDLESS && r.binding == BIND_STORAGE_BUFFER {
                            push_use(&mut view_map, inst, r, AccessKind::StorageWrite, false);
                        }
                    }
                }
                UseKind::BufferCopy { dst_operand, src_operand } => {
                    if let Some(vrefs) = refs.get(&dst_operand) {
                        for &r in &vrefs.primary {
                            if r.set == SET_BINDLESS && r.binding == BIND_STORAGE_BUFFER {
                                push_use(&mut view_map, inst, r, AccessKind::StorageWrite, false);
                            }
                        }
                    }
                    if let Some(vrefs) = refs.get(&src_operand) {
                        for &r in &vrefs.primary {
                            if r.set == SET_BINDLESS && r.binding == BIND_STORAGE_BUFFER {
                                push_use(&mut view_map, inst, r, AccessKind::StorageRead, false);
                            }
                        }
                    }
                }
                UseKind::BufferArrayLen { ptr_operand } => {
                    let Some(vrefs) = refs.get(&ptr_operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set == SET_BINDLESS && r.binding == BIND_STORAGE_BUFFER {
                            push_use(&mut view_map, inst, r, AccessKind::Query, false);
                        }
                    }
                }
                UseKind::RayAccel { operand } => {
                    let Some(vrefs) = refs.get(&operand) else {
                        continue;
                    };
                    for &r in &vrefs.primary {
                        if r.set != SET_BINDLESS || r.binding != BIND_TLAS {
                            issues.push(Issue::error(
                                GateId::G1Descriptors,
                                "descriptor_kind_mismatch",
                                format!("word {}: ray op {} used set {} binding {}, expected set 0 binding 5", inst.word_offset, inst.opcode, r.set, r.binding),
                            ));
                            continue;
                        }
                        push_use(&mut view_map, inst, r, AccessKind::Query, false);
                    }
                }
            }
        }
    }

    if !issues.is_empty() {
        return Err(issues);
    }
    Ok(view_map)
}

fn stamp_module_issues(m: &BorrowedModule<'_>, issues: &mut [Issue]) {
    let canonical = m.key.canonical_key();
    for issue in issues {
        if issue.key.is_none() {
            issue.key = Some(canonical.clone());
        }
        if issue.title_be.is_none() {
            issue.title_be = Some(m.key.id.title_be);
        }
        if issue.digest_le.is_none() {
            issue.digest_le = Some(m.key.id.digest_le);
        }
        if issue.wave.is_none() {
            issue.wave = Some(m.key.wave);
        }
        if issue.stage.is_none() {
            issue.stage = Some(m.stage);
        }
    }
}

pub fn inspect_module(m: &BorrowedModule<'_>) -> DescriptorInspectResult {
    let mut view_map = match reflect_view_map(m.index, m.stage) {
        Ok(vm) => vm,
        Err(mut issues) => {
            stamp_module_issues(m, &mut issues);
            return DescriptorInspectResult {
                view_map: ViewMap::default(),
                issues,
                distinct_table_cross_type_pairs: 0,
            };
        }
    };
    let (mut issues, distinct_table_cross_type_pairs) =
        crate::provenance::analyze_aliasing(m, &mut view_map);
    view_map.record_size_queries = crate::provenance::record_size_queries(m, &view_map);
    stamp_module_issues(m, &mut issues);
    DescriptorInspectResult { view_map, issues, distinct_table_cross_type_pairs }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::{MAGIC, MAX_VERSION};
    use vesuvite_shader::emit_spirv::types::{cap, exec_mode, exec_model};

    fn inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
        out
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut words = vec![0u32; (bytes.len() + 1).div_ceil(4)];
        for (i, &b) in bytes.iter().enumerate() {
            words[i / 4] |= u32::from(b) << ((i % 4) * 8);
        }
        words
    }

    fn module_with(bound: u32, insts: &[Vec<u32>]) -> Vec<u32> {
        let mut w = vec![MAGIC, MAX_VERSION, 0, bound, 0];
        for i in insts {
            w.extend_from_slice(i);
        }
        w
    }

    fn view_2d(numeric_class: NumericClass, width: u32, sampled_role: u32, depth: u32, format: u32) -> ViewTuple {
        ViewTuple {
            dim: dim::DIM_2D,
            depth,
            arrayed: false,
            multisampled: false,
            sampled_role,
            numeric_class,
            width,
            format,
        }
    }

    #[test]
    fn compatibility_matrix_enforces_numeric_width_geometry_depth_and_format() {
        let f32_s = view_2d(NumericClass::Float, 32, 1, 0, img_fmt::UNKNOWN);
        let f32_st_unk = view_2d(NumericClass::Float, 32, 2, 0, img_fmt::UNKNOWN);
        let f32_st_r32f = view_2d(NumericClass::Float, 32, 2, 0, img_fmt::R32F);
        let f32_st_rgba32f = view_2d(NumericClass::Float, 32, 2, 0, img_fmt::RGBA32F);
        let u32_s = view_2d(NumericClass::Uint, 32, 1, 0, img_fmt::UNKNOWN);
        let i32_s = view_2d(NumericClass::Sint, 32, 1, 0, img_fmt::UNKNOWN);
        let u64_st = view_2d(NumericClass::Uint, 64, 2, 0, img_fmt::R64UI);
        let u32_st = view_2d(NumericClass::Uint, 32, 2, 0, img_fmt::R32UI);

        assert!(views_compatible(&f32_s, &f32_s, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(views_compatible(&f32_s, &f32_st_unk, BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE));
        assert!(views_compatible(&f32_s, &f32_st_r32f, BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE));
        assert!(views_compatible(&f32_st_unk, &f32_st_r32f, BIND_STORAGE_IMAGE, BIND_STORAGE_IMAGE));
        assert!(views_compatible(&f32_st_r32f, &f32_st_r32f, BIND_STORAGE_IMAGE, BIND_STORAGE_IMAGE));
        assert!(!views_compatible(&f32_st_r32f, &f32_st_rgba32f, BIND_STORAGE_IMAGE, BIND_STORAGE_IMAGE));

        assert!(!views_compatible(&f32_s, &u32_s, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(!views_compatible(&u32_s, &i32_s, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(!views_compatible(&u32_st, &u64_st, BIND_STORAGE_IMAGE, BIND_STORAGE_IMAGE));

        let f32_3d = ViewTuple { dim: dim::DIM_3D, ..f32_s };
        let f32_arr = ViewTuple { arrayed: true, ..f32_s };
        let f32_ms = ViewTuple { multisampled: true, ..f32_s };
        assert!(!views_compatible(&f32_s, &f32_3d, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(!views_compatible(&f32_s, &f32_arr, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(!views_compatible(&f32_s, &f32_ms, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));

        let texel_u = ViewTuple { dim: dim::BUFFER, sampled_role: 1, ..f32_s };
        let texel_st = ViewTuple { dim: dim::BUFFER, sampled_role: 2, format: img_fmt::R32F, ..f32_s };
        assert!(views_compatible(&texel_u, &texel_st, BIND_UNIFORM_TEXEL, BIND_STORAGE_TEXEL));
        assert!(!views_compatible(&f32_s, &texel_u, BIND_SAMPLED_IMAGE, BIND_UNIFORM_TEXEL));

        let depth_1 = view_2d(NumericClass::Float, 32, 1, 1, img_fmt::UNKNOWN);
        let depth_2 = view_2d(NumericClass::Float, 32, 1, 2, img_fmt::UNKNOWN);
        assert!(views_compatible(&depth_1, &f32_s, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(views_compatible(&depth_1, &depth_2, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(views_compatible(&depth_1, &depth_1, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        assert!(!views_compatible(&depth_1, &f32_st_unk, BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE));
        assert!(!views_compatible(&depth_1, &u32_s, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        let bad_depth_u32 = view_2d(NumericClass::Uint, 32, 1, 1, img_fmt::UNKNOWN);
        assert!(!views_compatible(&bad_depth_u32, &bad_depth_u32, BIND_SAMPLED_IMAGE, BIND_SAMPLED_IMAGE));
        let bad_depth_st = view_2d(NumericClass::Float, 32, 2, 1, img_fmt::UNKNOWN);
        assert!(!views_compatible(&bad_depth_st, &f32_s, BIND_STORAGE_IMAGE, BIND_SAMPLED_IMAGE));

        assert!(!views_compatible(&f32_s, &f32_s, BIND_STORAGE_IMAGE, BIND_STORAGE_IMAGE));
        assert!(!views_compatible(&f32_s, &f32_s, BIND_STORAGE_BUFFER, BIND_STORAGE_BUFFER));
    }

    #[test]
    fn reflect_tracks_reachable_uses_and_ignores_unreachable_functions() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            70,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::EXECUTION_MODE, &[10, exec_mode::LOCAL_SIZE, 64, 1, 1]),
                inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[20, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[21, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[21, dec::BINDING, BIND_STORAGE_IMAGE]),
                inst(op::DECORATE, &[22, dec::DESCRIPTOR_SET, SET_SAMPLERS_STAGE0]),
                inst(op::DECORATE, &[22, dec::BINDING, 0]),
                inst(op::DECORATE, &[40, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[40, 0, dec::OFFSET, 0]),
                inst(op::DECORATE, &[41, dec::ARRAY_STRIDE, 4]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_INT, &[4, 32, 0]),
                inst(op::TYPE_VECTOR, &[5, 3, 4]),
                inst(op::TYPE_VECTOR, &[6, 3, 2]),
                inst(op::TYPE_IMAGE, &[7, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[8, 7]),
                inst(op::TYPE_POINTER, &[9, storage::UNIFORM_CONSTANT, 8]),
                inst(op::TYPE_POINTER, &[11, storage::UNIFORM_CONSTANT, 7]),
                inst(op::TYPE_SAMPLER, &[12]),
                inst(op::TYPE_POINTER, &[13, storage::UNIFORM_CONSTANT, 12]),
                inst(op::TYPE_SAMPLED_IMAGE, &[14, 7]),
                inst(op::TYPE_IMAGE, &[15, 4, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32UI]),
                inst(op::TYPE_RUNTIME_ARRAY, &[16, 15]),
                inst(op::TYPE_POINTER, &[17, storage::UNIFORM_CONSTANT, 16]),
                inst(op::TYPE_POINTER, &[18, storage::UNIFORM_CONSTANT, 15]),
                inst(op::CONSTANT, &[4, 30, 5]),
                inst(op::CONSTANT, &[4, 31, 32]),
                inst(op::TYPE_ARRAY, &[41, 4, 31]),
                inst(op::TYPE_STRUCT, &[40, 41]),
                inst(op::TYPE_POINTER, &[42, storage::PUSH_CONSTANT, 40]),
                inst(op::VARIABLE, &[9, 20, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[17, 21, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[13, 22, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[42, 43, storage::PUSH_CONSTANT]),
                inst(op::CONSTANT_NULL, &[6, 32]),
                inst(op::CONSTANT_NULL, &[3, 33]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[50]),
                inst(op::ACCESS_CHAIN, &[11, 51, 20, 30]),
                inst(op::COPY_OBJECT, &[11, 52, 51]),
                inst(op::LOAD, &[7, 53, 52]),
                inst(op::LOAD, &[12, 54, 22]),
                inst(op::SAMPLED_IMAGE, &[14, 55, 53, 54]),
                inst(op::IMAGE_SAMPLE_EXPLICIT_LOD, &[5, 56, 55, 32, 2, 33]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
                inst(op::FUNCTION, &[1, 60, 0, 2]),
                inst(op::LABEL, &[61]),
                inst(op::ACCESS_CHAIN, &[18, 62, 21, 30]),
                inst(op::LOAD, &[15, 63, 62]),
                inst(op::IMAGE_READ, &[5, 64, 63, 32]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        let vm = reflect_view_map(&idx, HwStage::Cs).expect("reflect");
        assert_eq!(vm.push_constant_size, Some(128));
        assert_eq!(vm.set0_bindings, BTreeSet::from([BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE]));
        assert_eq!(vm.static_sampler_sets.get(&SET_SAMPLERS_STAGE0), Some(&BTreeSet::from([0])));
        assert_eq!(vm.uses.len(), 2);
        assert_eq!(vm.uses[0].binding, BIND_SAMPLED_IMAGE);
        assert_eq!(vm.uses[0].index_id, Some(30));
        assert_eq!(vm.uses[0].access_kind, AccessKind::Sampled);
        assert_eq!(vm.uses[1].set, SET_SAMPLERS_STAGE0);
        assert_eq!(vm.uses[1].binding, 0);
        assert!(!vm.image_views_by_binding.contains_key(&BIND_STORAGE_IMAGE));
    }

    #[test]
    fn reflect_rejects_wrong_binding_kind_and_wrong_sampler_set() {
        let mut ep = vec![exec_model::FRAGMENT, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[20, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[21, dec::DESCRIPTOR_SET, SET_SAMPLERS_STAGE0]),
                inst(op::DECORATE, &[21, dec::BINDING, 0]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_IMAGE, &[4, 3, dim::BUFFER, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[5, 4]),
                inst(op::TYPE_POINTER, &[6, storage::UNIFORM_CONSTANT, 5]),
                inst(op::TYPE_SAMPLER, &[7]),
                inst(op::TYPE_POINTER, &[8, storage::UNIFORM_CONSTANT, 7]),
                inst(op::VARIABLE, &[6, 20, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[8, 21, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        let issues = reflect_view_map(&idx, HwStage::Ps).expect_err("must reject");
        assert!(issues.iter().any(|i| i.code == "descriptor_kind_mismatch"));
        assert!(issues.iter().any(|i| i.code == "wrong_static_sampler_set"));
    }

    #[test]
    fn reflect_traces_image_texel_pointer_atomic_and_dref_failure() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            64,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[20, dec::BINDING, BIND_STORAGE_IMAGE]),
                inst(op::DECORATE, &[21, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[21, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[22, dec::DESCRIPTOR_SET, SET_SAMPLERS_STAGE0]),
                inst(op::DECORATE, &[22, dec::BINDING, 0]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_INT, &[3, 32, 0]),
                inst(op::TYPE_FLOAT, &[4, 32]),
                inst(op::TYPE_VECTOR, &[5, 3, 2]),
                inst(op::TYPE_IMAGE, &[6, 3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::R32UI]),
                inst(op::TYPE_RUNTIME_ARRAY, &[7, 6]),
                inst(op::TYPE_POINTER, &[8, storage::UNIFORM_CONSTANT, 7]),
                inst(op::TYPE_POINTER, &[9, storage::UNIFORM_CONSTANT, 6]),
                inst(op::TYPE_POINTER, &[11, storage::IMAGE, 3]),
                inst(op::TYPE_IMAGE, &[12, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[13, 12]),
                inst(op::TYPE_POINTER, &[14, storage::UNIFORM_CONSTANT, 13]),
                inst(op::TYPE_POINTER, &[15, storage::UNIFORM_CONSTANT, 12]),
                inst(op::TYPE_SAMPLER, &[16]),
                inst(op::TYPE_POINTER, &[17, storage::UNIFORM_CONSTANT, 16]),
                inst(op::TYPE_SAMPLED_IMAGE, &[18, 12]),
                inst(op::CONSTANT, &[3, 30, 2]),
                inst(op::CONSTANT, &[3, 31, 1]),
                inst(op::CONSTANT, &[3, 32, 0]),
                inst(op::CONSTANT_NULL, &[5, 33]),
                inst(op::CONSTANT_NULL, &[4, 34]),
                inst(op::VARIABLE, &[8, 20, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[14, 21, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[17, 22, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[40]),
                inst(op::ACCESS_CHAIN, &[9, 41, 20, 30]),
                inst(op::IMAGE_TEXEL_POINTER, &[11, 42, 41, 33, 32]),
                inst(op::ATOMIC_I_ADD, &[3, 43, 42, 31, 32, 31]),
                inst(op::ACCESS_CHAIN, &[15, 44, 21, 30]),
                inst(op::LOAD, &[12, 45, 44]),
                inst(op::LOAD, &[16, 46, 22]),
                inst(op::SAMPLED_IMAGE, &[18, 47, 45, 46]),
                inst(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, &[4, 48, 47, 33, 34, 2, 34]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        let issues = reflect_view_map(&idx, HwStage::Cs).expect_err("dref on Uint must fail");
        assert!(issues.iter().any(|i| i.code == "depth_compare_invalid_view"));
    }

    #[test]
    fn reflect_rejects_swapped_sampled_and_storage_roles() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));
        let words = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[20, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[20, dec::BINDING, BIND_SAMPLED_IMAGE]),
                inst(op::DECORATE, &[21, dec::DESCRIPTOR_SET, 0]),
                inst(op::DECORATE, &[21, dec::BINDING, BIND_STORAGE_IMAGE]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_IMAGE, &[4, 3, dim::DIM_2D, 0, 0, 0, 2, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[5, 4]),
                inst(op::TYPE_POINTER, &[6, storage::UNIFORM_CONSTANT, 5]),
                inst(op::TYPE_IMAGE, &[7, 3, dim::DIM_2D, 0, 0, 0, 1, img_fmt::UNKNOWN]),
                inst(op::TYPE_RUNTIME_ARRAY, &[8, 7]),
                inst(op::TYPE_POINTER, &[9, storage::UNIFORM_CONSTANT, 8]),
                inst(op::VARIABLE, &[6, 20, storage::UNIFORM_CONSTANT]),
                inst(op::VARIABLE, &[9, 21, storage::UNIFORM_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[11]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let idx = ModuleIndex::build(&words).expect("index");
        let issues = reflect_view_map(&idx, HwStage::Cs).expect_err("swapped roles must fail");
        assert_eq!(
            issues.iter().filter(|i| i.code == "descriptor_kind_mismatch").count(),
            2
        );
    }

    #[test]
    fn push_constant_sizing_accounts_for_strided_matrices_and_fails_closed_on_invalid_layouts() {
        let mut ep = vec![exec_model::GL_COMPUTE, 10];
        ep.extend(encode_str("main"));

        let w_row_major = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::OFFSET, 16]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::ROW_MAJOR]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::MATRIX_STRIDE, 32]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_VECTOR, &[4, 3, 4]),
                inst(op::TYPE_MATRIX, &[5, 4, 3]),
                inst(op::TYPE_STRUCT, &[12, 5]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let vm_row = reflect_view_map(&ModuleIndex::build(&w_row_major).unwrap(), HwStage::Cs)
            .expect("valid row-major strided matrix");
        assert_eq!(vm_row.push_constant_size, Some(16 + (4 - 1) * 32 + 12));

        let w_col_major = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::OFFSET, 0]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::COL_MAJOR]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::MATRIX_STRIDE, 48]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_VECTOR, &[4, 3, 4]),
                inst(op::TYPE_MATRIX, &[5, 4, 3]),
                inst(op::TYPE_STRUCT, &[12, 5]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let vm_col = reflect_view_map(&ModuleIndex::build(&w_col_major).unwrap(), HwStage::Cs)
            .expect("valid col-major strided matrix");
        assert_eq!(vm_col.push_constant_size, Some((3 - 1) * 48 + 16));

        let w_fits_128 = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::OFFSET, 80]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::COL_MAJOR]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::MATRIX_STRIDE, 32]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_VECTOR, &[4, 3, 3]),
                inst(op::TYPE_MATRIX, &[5, 4, 2]),
                inst(op::TYPE_STRUCT, &[12, 5]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let vm_fits = reflect_view_map(&ModuleIndex::build(&w_fits_128).unwrap(), HwStage::Cs)
            .expect("2x vec3<f32> at offset 80 with stride 32 fits within 128 bytes");
        assert_eq!(vm_fits.push_constant_size, Some(124));

        let w_too_small_stride = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::OFFSET, 0]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::COL_MAJOR]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::MATRIX_STRIDE, 8]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_FLOAT, &[3, 32]),
                inst(op::TYPE_VECTOR, &[4, 3, 4]),
                inst(op::TYPE_MATRIX, &[5, 4, 3]),
                inst(op::TYPE_STRUCT, &[12, 5]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let err_small = reflect_view_map(&ModuleIndex::build(&w_too_small_stride).unwrap(), HwStage::Cs)
            .expect_err("MatrixStride < vector size must fail closed");
        assert!(err_small.iter().any(|i| i.code == "push_constant_layout_error"));

        let w_unhandled = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::MEMBER_DECORATE, &[12, 0, dec::OFFSET, 0]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_BOOL, &[3]),
                inst(op::TYPE_STRUCT, &[12, 3]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let err_unhandled = reflect_view_map(&ModuleIndex::build(&w_unhandled).unwrap(), HwStage::Cs)
            .expect_err("unhandled type in push constant block must fail closed");
        assert!(err_unhandled.iter().any(|i| i.code == "push_constant_layout_error"));

        let w_missing_off = module_with(
            32,
            &[
                inst(op::CAPABILITY, &[cap::SHADER]),
                inst(op::MEMORY_MODEL, &[0, 1]),
                inst(op::ENTRY_POINT, &ep),
                inst(op::DECORATE, &[12, dec::BLOCK]),
                inst(op::TYPE_VOID, &[1]),
                inst(op::TYPE_FUNCTION, &[2, 1]),
                inst(op::TYPE_INT, &[3, 32, 0]),
                inst(op::TYPE_STRUCT, &[12, 3]),
                inst(op::TYPE_POINTER, &[13, storage::PUSH_CONSTANT, 12]),
                inst(op::VARIABLE, &[13, 14, storage::PUSH_CONSTANT]),
                inst(op::FUNCTION, &[1, 10, 0, 2]),
                inst(op::LABEL, &[15]),
                inst(op::RETURN, &[]),
                inst(op::FUNCTION_END, &[]),
            ],
        );
        let err_off = reflect_view_map(&ModuleIndex::build(&w_missing_off).unwrap(), HwStage::Cs)
            .expect_err("missing Offset in push constant struct must fail closed");
        assert!(err_off.iter().any(|i| i.code == "push_constant_layout_error"));
    }
}
