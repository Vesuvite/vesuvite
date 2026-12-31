use std::collections::{HashMap, HashSet};

use crate::ShaderError;

use super::super::IoSemantic;
use super::super::spv_emit::encode_str;
use super::super::types::{SPIRV_MAGIC, ScalarTy, cap, dec, op, storage};

const fn unsupported(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

/// Where a location-decorated interface variable sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slot {
    pub location: u32,
    pub component: u8,
    pub per_primitive: bool,
}

impl Slot {
    fn of(s: &IoSemantic) -> Self {
        Self { location: s.location, component: s.component, per_primitive: s.per_primitive }
    }
}

/// The value type an interface variable's module declares for it: a scalar or a vector of `cols` lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpvVarShape {
    pub scalar: ScalarTy,
    pub cols: u8,
}

impl SpvVarShape {
    fn is_dword_carrier(self) -> bool {
        matches!(self.scalar, ScalarTy::F32 | ScalarTy::I32 | ScalarTy::U32)
    }

    /// Location channels the value occupies (64-bit lanes take two).
    fn channels(self) -> u8 {
        let lane = if matches!(self.scalar, ScalarTy::F64 | ScalarTy::I64 | ScalarTy::U64) { 2 } else { 1 };
        self.cols.saturating_mul(lane).min(4)
    }
}

/// One `Input`/`Output` variable of a SPIR-V module with its declared shape (none for composites) and decorations.
struct SpvIoVar {
    id: u32,
    storage: u32,
    shape: Option<SpvVarShape>,
    name: Option<String>,
    slot: Option<Slot>,
    builtin: bool,
    /// `interp_bit` of every interpolation decoration on the variable.
    interp: u8,
}

const INTERP_PER_VERTEX: u8 = 1 << 4;

/// The bit an interpolation decoration takes in `SpvIoVar::interp` (none for any other decoration).
const fn interp_bit(decoration: u32) -> u8 {
    match decoration {
        dec::FLAT => 1 << 0,
        dec::NO_PERSPECTIVE => 1 << 1,
        dec::CENTROID => 1 << 2,
        dec::SAMPLE => 1 << 3,
        dec::PER_VERTEX_KHR => INTERP_PER_VERTEX,
        _ => 0,
    }
}

/// The module's interface variables, in declaration order: the one SPIR-V type reader of the linker.
fn spv_io_vars(spv: &[u32]) -> Result<Vec<SpvIoVar>, ShaderError> {
    if spv.len() < 5 || spv[0] != SPIRV_MAGIC {
        return Err(ShaderError::Malformed("invalid SPIR-V header"));
    }
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut pointees: HashMap<u32, u32> = HashMap::new();
    let mut shapes: HashMap<u32, SpvVarShape> = HashMap::new();
    let mut locs: HashMap<u32, u32> = HashMap::new();
    let mut comps: HashMap<u32, u8> = HashMap::new();
    let mut prims: HashSet<u32> = HashSet::new();
    let mut interp: HashMap<u32, u8> = HashMap::new();
    let mut array_elems: HashMap<u32, u32> = HashMap::new();
    let mut builtins: HashSet<u32> = HashSet::new();

    let mut pc = 5usize;
    while pc < spv.len() {
        let w = spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        let inst = &spv[pc..pc + wc];
        let scalar = |scalar| SpvVarShape { scalar, cols: 1 };
        match opc {
            op::NAME if wc >= 3 => {
                names.insert(inst[1], decode_spv_str(&inst[2..]));
            }
            op::VARIABLE if wc >= 4 && matches!(inst[3], storage::INPUT | storage::OUTPUT) => {
                vars.push((inst[2], inst[1], inst[3]));
            }
            op::TYPE_POINTER if wc >= 4 => {
                pointees.insert(inst[1], inst[3]);
            }
            op::TYPE_FLOAT if wc >= 3 => {
                let ty = match inst[2] {
                    16 => ScalarTy::F16,
                    32 => ScalarTy::F32,
                    64 => ScalarTy::F64,
                    _ => ScalarTy::Void,
                };
                shapes.insert(inst[1], scalar(ty));
            }
            op::TYPE_INT if wc >= 4 => {
                let ty = match (inst[2], inst[3] != 0) {
                    (16, true) => ScalarTy::I16,
                    (16, false) => ScalarTy::U16,
                    (32, true) => ScalarTy::I32,
                    (32, false) => ScalarTy::U32,
                    (64, true) => ScalarTy::I64,
                    (64, false) => ScalarTy::U64,
                    _ => ScalarTy::Void,
                };
                shapes.insert(inst[1], scalar(ty));
            }
            op::TYPE_BOOL => {
                shapes.insert(inst[1], scalar(ScalarTy::Bool));
            }
            op::TYPE_VECTOR if wc >= 4 => {
                if let (Some(&SpvVarShape { scalar, cols: 1 }), Ok(cols @ 2..=4)) =
                    (shapes.get(&inst[2]), u8::try_from(inst[3]))
                {
                    shapes.insert(inst[1], SpvVarShape { scalar, cols });
                }
            }
            op::TYPE_ARRAY if wc >= 4 => {
                array_elems.insert(inst[1], inst[2]);
            }
            op::DECORATE if wc >= 3 => match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    locs.insert(inst[1], inst[3]);
                }
                dec::COMPONENT if wc >= 4 => {
                    comps.insert(inst[1], inst[3] as u8);
                }
                dec::PER_PRIMITIVE_EXT => {
                    prims.insert(inst[1]);
                }
                dec::FLAT | dec::NO_PERSPECTIVE | dec::CENTROID | dec::SAMPLE | dec::PER_VERTEX_KHR => {
                    *interp.entry(inst[1]).or_default() |= interp_bit(inst[2]);
                }
                dec::BUILTIN => {
                    builtins.insert(inst[1]);
                }
                _ => {}
            },
            _ => {}
        }
        pc += wc;
    }

    // A `PerVertexKHR` input is `array<T, 3>` of its per-vertex value; its location shape is `T`.
    let interp_of = |id: u32| interp.get(&id).copied().unwrap_or(0);
    let value_ty = |id: u32, storage: u32, ty: u32| match array_elems.get(&ty) {
        Some(&elem) if storage == storage::INPUT && interp_of(id) & INTERP_PER_VERTEX != 0 => elem,
        _ => ty,
    };
    Ok(vars
        .into_iter()
        .map(|(id, ptr_ty, storage)| SpvIoVar {
            id,
            storage,
            shape: pointees.get(&ptr_ty).and_then(|&t| shapes.get(&value_ty(id, storage, t))).copied(),
            name: names.remove(&id),
            slot: locs.get(&id).map(|&location| Slot {
                location,
                component: comps.get(&id).copied().unwrap_or(0),
                per_primitive: prims.contains(&id),
            }),
            builtin: builtins.contains(&id),
            interp: interp_of(id),
        })
        .collect())
}

/// The declared shape of every scalar or vector `storage_class` variable of `spv`, by variable id.
pub(super) fn spv_var_shapes(spv: &[u32], storage_class: u32) -> Result<HashMap<u32, SpvVarShape>, ShaderError> {
    Ok(var_shapes(&spv_io_vars(spv)?, storage_class))
}

fn var_shapes(vars: &[SpvIoVar], storage_class: u32) -> HashMap<u32, SpvVarShape> {
    vars.iter().filter(|v| v.storage == storage_class).filter_map(|v| Some((v.id, v.shape?))).collect()
}

/// One physical varying variable: every semantic it carries (16-bit packed rows share one) and its channel span.
pub(super) struct PhysicalVar<'a> {
    pub slot: Slot,
    pub cols: u8,
    /// The declared carrier when read from the variable's module.
    pub scalar: Option<ScalarTy>,
    pub members: Vec<&'a IoSemantic>,
}

/// Groups location varyings into physical variables (by `var_id` when emitted, else `Slot`); `decls` gives their declared width and carrier.
pub(super) fn physical_vars<'a>(
    sems: impl IntoIterator<Item = &'a IoSemantic>,
    decls: Option<&HashMap<u32, SpvVarShape>>,
) -> Result<Vec<PhysicalVar<'a>>, ShaderError> {
    let mut vars: Vec<PhysicalVar<'a>> = Vec::new();
    for s in sems {
        let slot = Slot::of(s);
        let same = |v: &PhysicalVar<'_>| {
            let head = v.members[0];
            if s.var_id != 0 { head.var_id == s.var_id } else { head.var_id == 0 && v.slot == slot }
        };
        match vars.iter_mut().find(|v| same(v)) {
            Some(v) if v.slot != slot => return Err(unsupported("inconsistent packed varying variable")),
            Some(v) => v.members.push(s),
            None => vars.push(PhysicalVar { slot, cols: 0, scalar: None, members: vec![s] }),
        }
    }
    for v in &mut vars {
        let base = v.slot.component;
        let mut end = base.saturating_add(1);
        for s in &v.members {
            if s.col < base {
                return Err(unsupported("varying channel below its variable's component"));
            }
            end = end.max(s.col.saturating_add(s.cols.max(1)));
        }
        if end > 4 {
            return Err(unsupported("varying variable wider than one location"));
        }
        v.cols = end - base;
        let var_id = v.members[0].var_id;
        let Some(decls) = decls.filter(|_| var_id != 0) else {
            continue;
        };
        let decl = *decls
            .get(&var_id)
            .ok_or(ShaderError::Malformed("reflected varying variable missing from its module"))?;
        if !decl.is_dword_carrier() {
            return Err(unsupported("varying variable not declared as a 32-bit scalar or vector"));
        }
        if decl.cols < v.cols || base + decl.cols > 4 {
            return Err(unsupported("varying declaration does not cover its channels within one location"));
        }
        v.cols = decl.cols;
        v.scalar = Some(decl.scalar);
    }
    Ok(vars)
}

/// Whether two of `vars` claim a common channel of one location.
pub(super) fn any_overlap(vars: &[(Slot, u8)]) -> bool {
    vars.iter().enumerate().any(|(i, (a, an))| {
        vars[i + 1..].iter().any(|(b, bn)| {
            a.location == b.location
                && a.per_primitive == b.per_primitive
                && a.component < b.component + bn
                && b.component < a.component + an
        })
    })
}

/// The first producer output (`ProducerInterfaceId` keys on first-match) carrying `name`/`index`.
fn producer<'a>(vs_outputs: &'a [IoSemantic], name: &str, index: u32) -> Option<&'a IoSemantic> {
    vs_outputs.iter().find(|o| o.kind == 0 && o.index == index && o.name.eq_ignore_ascii_case(name))
}

/// The slot that puts consumer channel `offset` of a `cols`-wide variable on `vs_out`'s first channel.
fn relocated(vs_out: &IoSemantic, offset: u8, cols: u8) -> Result<Slot, ShaderError> {
    let component = vs_out
        .col
        .checked_sub(offset)
        .filter(|c| c + cols <= 4)
        .ok_or(unsupported("incompatible packed varying component offset"))?;
    Ok(Slot { location: vs_out.location, component, per_primitive: vs_out.per_primitive })
}

/// A consumer variable's current slot (none when undecorated), its width, interpolation bits, and where the producer needs it.
struct Placement {
    var_id: u32,
    from: Option<Slot>,
    cols: u8,
    interp: u8,
    to: Option<Slot>,
}

/// Whether two of `vars` share a location with different interpolation decorations (VUID-StandaloneSpirv-Input-10604).
fn any_interp_conflict(vars: &[(Slot, u8)]) -> bool {
    vars.iter().enumerate().any(|(i, (a, ai))| {
        vars[i + 1..]
            .iter()
            .any(|(b, bi)| a.location == b.location && a.per_primitive == b.per_primitive && ai != bi)
    })
}

/// One target per variable, no two final variables sharing a channel or mixing interpolation on a location: the decoration patches.
fn settle(placed: &[Placement]) -> Result<(HashMap<u32, (u32, u8, bool)>, bool), ShaderError> {
    let finals: Vec<(Slot, u8, u8)> =
        placed.iter().filter_map(|p| Some((p.to.or(p.from)?, p.cols, p.interp))).collect();
    let spans: Vec<(Slot, u8)> = finals.iter().map(|&(slot, cols, _)| (slot, cols)).collect();
    if any_overlap(&spans) {
        return Err(unsupported("overlapping linked pixel input locations"));
    }
    let mut patches = HashMap::new();
    let mut needs_mesh_ext = false;
    for p in placed {
        let Some(to) = p.to.filter(|&to| Some(to) != p.from) else {
            continue;
        };
        needs_mesh_ext |= to.per_primitive && !p.from.is_some_and(|f| f.per_primitive);
        patches.insert(p.var_id, (to.location, to.component, to.per_primitive));
    }
    let interps: Vec<(Slot, u8)> = finals.iter().map(|&(slot, _, interp)| (slot, interp)).collect();
    if !patches.is_empty() && any_interp_conflict(&interps) {
        return Err(unsupported("incompatible interpolation decorations sharing a location"));
    }
    Ok((patches, needs_mesh_ext))
}

fn place_ps_inputs(
    vs_outputs: &[IoSemantic],
    ps_inputs: &[IoSemantic],
    ps_vars: &[SpvIoVar],
) -> Result<Vec<Placement>, ShaderError> {
    let ps_decls = var_shapes(ps_vars, storage::INPUT);
    let vars = physical_vars(ps_inputs.iter().filter(|s| s.kind == 0 && s.var_id != 0), Some(&ps_decls))?;
    let mut placed = Vec::with_capacity(vars.len());
    for v in vars {
        let mut to: Option<Slot> = None;
        for ps_in in &v.members {
            let Some(vs_out) = producer(vs_outputs, &ps_in.name, ps_in.index) else {
                continue;
            };
            let target = relocated(vs_out, ps_in.col - v.slot.component, v.cols)?;
            if to.is_some_and(|t| t != target) {
                return Err(unsupported("split packed varying across locations"));
            }
            to = Some(target);
        }
        let var_id = v.members[0].var_id;
        let interp = ps_vars
            .iter()
            .find(|d| d.id == var_id && d.storage == storage::INPUT)
            .ok_or(ShaderError::Malformed("reflected varying variable missing from its module"))?
            .interp;
        placed.push(Placement { var_id, from: Some(v.slot), cols: v.cols, interp, to });
    }
    Ok(placed)
}

pub fn link_stage_io(
    vs_or_ms_spv: &[u32],
    vs_outputs: &[IoSemantic],
    ps_spv: &[u32],
    ps_inputs: &[IoSemantic],
) -> Result<Option<Vec<u32>>, ShaderError> {
    let _ = vs_or_ms_spv;
    if ps_spv.len() < 5 || ps_spv[0] != SPIRV_MAGIC {
        return Err(ShaderError::Malformed("invalid SPIR-V header"));
    }

    let ps_vars = spv_io_vars(ps_spv)?;
    let placed = if ps_inputs.is_empty() {
        place_replaced_ps_inputs(vs_outputs, &ps_vars)?
    } else {
        place_ps_inputs(vs_outputs, ps_inputs, &ps_vars)?
    };
    let (patches, needs_mesh_ext) = settle(&placed)?;
    if patches.is_empty() {
        return Ok(None);
    }

    let mesh_ext_words = encode_str("SPV_EXT_mesh_shader");
    let mut has_mesh_cap = false;
    let mut has_mesh_ext = false;
    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        if wc == 0 || pc + wc > ps_spv.len() {
            return Err(ShaderError::Malformed("truncated SPIR-V instruction"));
        }
        if opc == op::CAPABILITY && wc >= 2 && ps_spv[pc + 1] == cap::MESH_SHADING_EXT {
            has_mesh_cap = true;
        } else if opc == op::EXTENSION && ps_spv[pc + 1..pc + wc] == mesh_ext_words[..] {
            has_mesh_ext = true;
        }
        pc += wc;
    }

    let mut out = Vec::with_capacity(ps_spv.len() + patches.len() * 8 + 8);
    out.extend_from_slice(&ps_spv[..5]);

    let mut inserted_mesh_cap = !needs_mesh_ext || has_mesh_cap;
    let mut inserted_mesh_ext = !needs_mesh_ext || has_mesh_ext;
    let mut inserted_missing_decs = false;

    let mut loc_seen: HashMap<u32, bool> = HashMap::new();
    let mut comp_seen: HashMap<u32, bool> = HashMap::new();
    let mut prim_seen: HashMap<u32, bool> = HashMap::new();

    let mut pc = 5usize;
    while pc < ps_spv.len() {
        let w = ps_spv[pc];
        let wc = (w >> 16) as usize;
        let opc = (w & 0xFFFF) as u16;
        let inst = &ps_spv[pc..pc + wc];

        if !inserted_mesh_cap && opc != op::CAPABILITY {
            out.push((2u32 << 16) | u32::from(op::CAPABILITY));
            out.push(cap::MESH_SHADING_EXT);
            inserted_mesh_cap = true;
        }
        if !inserted_mesh_ext && opc != op::CAPABILITY && opc != op::EXTENSION {
            let len = (1 + mesh_ext_words.len()) as u32;
            out.push((len << 16) | u32::from(op::EXTENSION));
            out.extend_from_slice(&mesh_ext_words);
            inserted_mesh_ext = true;
        }
        if !inserted_missing_decs && !is_pre_global_opcode(opc) {
            emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
            inserted_missing_decs = true;
        }

        if opc == op::DECORATE
            && wc >= 3
            && let Some(&(new_loc, new_comp, new_prim)) = patches.get(&inst[1])
        {
            match inst[2] {
                dec::LOCATION if wc >= 4 => {
                    out.push(inst[0]);
                    out.push(inst[1]);
                    out.push(dec::LOCATION);
                    out.push(new_loc);
                    out.extend_from_slice(&inst[4..]);
                    loc_seen.insert(inst[1], true);
                    pc += wc;
                    continue;
                }
                dec::COMPONENT if wc >= 4 => {
                    comp_seen.insert(inst[1], true);
                    if new_comp != 0 {
                        out.push(inst[0]);
                        out.push(inst[1]);
                        out.push(dec::COMPONENT);
                        out.push(u32::from(new_comp));
                        out.extend_from_slice(&inst[4..]);
                    }
                    pc += wc;
                    continue;
                }
                dec::PER_PRIMITIVE_EXT => {
                    prim_seen.insert(inst[1], true);
                    if new_prim {
                        out.extend_from_slice(inst);
                    }
                    pc += wc;
                    continue;
                }
                _ => {}
            }
        }

        out.extend_from_slice(inst);
        pc += wc;
    }

    if !inserted_missing_decs {
        emit_missing_link_decs(&mut out, &patches, &loc_seen, &comp_seen, &prim_seen);
    }
    Ok(Some(out))
}

fn place_replaced_ps_inputs(vs_outputs: &[IoSemantic], ps_vars: &[SpvIoVar]) -> Result<Vec<Placement>, ShaderError> {
    let mut placed = Vec::new();
    for v in ps_vars {
        if v.storage != storage::INPUT || v.builtin {
            continue;
        }
        // Composite inputs (arrays, matrices, structs) claim the rest of their location.
        let rest = 4u8.saturating_sub(v.slot.map_or(0, |f| f.component));
        let cols = v.shape.map_or(rest, |s| s.channels().min(rest));
        let to = match v.name.as_deref().and_then(parse_dxc_input_semantic) {
            Some((sem_name, sem_idx)) => producer(vs_outputs, sem_name, sem_idx).map(|o| relocated(o, 0, cols)).transpose()?,
            None => None,
        };
        placed.push(Placement { var_id: v.id, from: v.slot, cols, interp: v.interp, to });
    }
    Ok(placed)
}

fn parse_dxc_input_semantic(name: &str) -> Option<(&str, u32)> {
    let rest = name.strip_prefix("in.var.")?;
    let split = rest.rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    let (sem_name, idx_str) = rest.split_at(split);
    if sem_name.is_empty() {
        return None;
    }
    let sem_idx = if idx_str.is_empty() {
        0
    } else {
        idx_str.parse::<u32>().ok()?
    };
    Some((sem_name, sem_idx))
}

fn decode_spv_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn emit_missing_link_decs(
    out: &mut Vec<u32>,
    patches: &HashMap<u32, (u32, u8, bool)>,
    loc_seen: &HashMap<u32, bool>,
    comp_seen: &HashMap<u32, bool>,
    prim_seen: &HashMap<u32, bool>,
) {
    let mut keys: Vec<u32> = patches.keys().copied().collect();
    keys.sort_unstable();
    for var_id in keys {
        let (new_loc, new_comp, new_prim) = patches[&var_id];
        if !loc_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::LOCATION);
            out.push(new_loc);
        }
        if new_comp != 0 && !comp_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((4u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::COMPONENT);
            out.push(u32::from(new_comp));
        }
        if new_prim && !prim_seen.get(&var_id).copied().unwrap_or(false) {
            out.push((3u32 << 16) | u32::from(op::DECORATE));
            out.push(var_id);
            out.push(dec::PER_PRIMITIVE_EXT);
        }
    }
}

fn is_pre_global_opcode(opc: u16) -> bool {
    matches!(
        opc,
        op::CAPABILITY
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | op::STRING
            | op::SOURCE_EXTENSION
            | op::SOURCE
            | op::SOURCE_CONTINUED
            | op::NAME
            | op::MEMBER_NAME
            | op::DECORATE
            | op::MEMBER_DECORATE
            | op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | 330
            | 331
            | 332
            | 5632
            | 5633
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::spv_emit::{Section, SpvModule};
    use super::super::super::types::{
        ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450, SPIRV_GENERATOR_MAGIC, SPIRV_VERSION_1_6, exec_mode, exec_model,
    };
    use super::super::super::validate::validate_spirv;
    use super::*;

    fn io(name: &str, index: u32, col: u8, cols: u8, location: u32, component: u8, var_id: u32) -> IoSemantic {
        IoSemantic {
            name: name.to_string(),
            index,
            kind: 0,
            comp: 9,
            row: location,
            col,
            cols,
            location,
            component,
            per_primitive: false,
            var_id,
        }
    }

    /// A pixel shader loading one float input per `(location, component, width)`; returns its words and variable ids.
    fn ps_module(inputs: &[(u32, u8, u32)]) -> (Vec<u32>, Vec<u32>) {
        ps_module_with(inputs, false)
    }

    /// `ps_module` whose inputs, when `per_vertex`, are V2's `PerVertexKHR` `array<T, 3>` pixel inputs.
    fn ps_module_with(inputs: &[(u32, u8, u32)], per_vertex: bool) -> (Vec<u32>, Vec<u32>) {
        let interp = if per_vertex { Some(dec::PER_VERTEX_KHR) } else { None };
        let decorated: Vec<_> = inputs.iter().map(|&(l, c, n)| (l, c, n, interp)).collect();
        ps_module_decorated(&decorated)
    }

    /// `ps_module` with one optional interpolation decoration per input; `PerVertexKHR` inputs are `array<T, 3>`.
    fn ps_module_decorated(inputs: &[(u32, u8, u32, Option<u32>)]) -> (Vec<u32>, Vec<u32>) {
        let mut m = SpvModule::new();
        m.capability(cap::SHADER);
        if inputs.iter().any(|i| i.3 == Some(dec::PER_VERTEX_KHR)) {
            m.capability(cap::FRAGMENT_BARYCENTRIC_KHR);
            m.inst(Section::Capabilities, op::EXTENSION, &encode_str("SPV_KHR_fragment_shader_barycentric"));
        }
        m.inst(Section::MemoryModel, op::MEMORY_MODEL, &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450]);
        let f32_ty = m.ty(op::TYPE_FLOAT, &[32]);
        let mut vars = Vec::new();
        for &(location, component, n, interp) in inputs {
            let per_vertex = interp == Some(dec::PER_VERTEX_KHR);
            let elem = if n == 1 { f32_ty } else { m.ty(op::TYPE_VECTOR, &[f32_ty, n]) };
            let ty = if per_vertex {
                let three = m.const_u32(3);
                m.ty(op::TYPE_ARRAY, &[elem, three])
            } else {
                elem
            };
            let ptr = m.ty(op::TYPE_POINTER, &[storage::INPUT, ty]);
            let var = m.global_var(ptr, storage::INPUT);
            m.decorate(var, dec::LOCATION, &[location]);
            if component != 0 {
                m.decorate(var, dec::COMPONENT, &[u32::from(component)]);
            }
            if let Some(interp) = interp {
                m.decorate(var, interp, &[]);
            }
            vars.push((var, ty));
        }
        let main = m.begin_void_function();
        m.exec_mode(main, exec_mode::ORIGIN_UPPER_LEFT, &[]);
        let label = m.next_id();
        m.inst(Section::FunctionBody, op::LABEL, &[label]);
        for &(var, ty) in &vars {
            m.op(op::LOAD, ty, &[var]);
        }
        m.inst(Section::FunctionBody, op::RETURN, &[]);
        m.end_function();
        let words = m.finish(SPIRV_VERSION_1_6, SPIRV_GENERATOR_MAGIC, (exec_model::FRAGMENT, main, "main"));
        (words, vars.into_iter().map(|(v, _)| v).collect())
    }

    fn decorations(words: &[u32], var: u32, decoration: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pc = 5;
        while pc < words.len() {
            let wc = (words[pc] >> 16) as usize;
            let inst = &words[pc..pc + wc];
            if inst[0] as u16 == op::DECORATE && inst[1] == var && inst[2] == decoration {
                out.push(inst[3]);
            }
            pc += wc;
        }
        out
    }

    fn check_valid(words: &[u32]) {
        validate_spirv(words).expect("self-validate linked pixel shader");
        if crate::spirv_val::is_available_for("vulkan1.3")
            && let Err(err) = crate::spirv_val::validate_words(words, "vulkan1.3")
        {
            panic!("spirv-val failed:\n{err}");
        }
    }

    fn unsupported(r: Result<Option<Vec<u32>>, ShaderError>) -> bool {
        matches!(r, Err(ShaderError::Unsupported { .. }))
    }

    #[test]
    fn packed_pixel_input_moves_as_one_variable() {
        let (ps, vars) = ps_module(&[(1, 0, 4)]);
        check_valid(&ps);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0]), io("TEXCOORD", 1, 2, 2, 1, 0, vars[0])];
        let producer = [io("TEXCOORD", 0, 0, 2, 5, 0, 3), io("TEXCOORD", 1, 2, 2, 5, 0, 3)];
        let linked = link_stage_io(&[], &producer, &ps, &consumer).unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[0], dec::LOCATION), vec![5]);
        assert!(decorations(&linked, vars[0], dec::COMPONENT).is_empty());
    }

    #[test]
    fn packed_pixel_input_split_across_rows_is_refused() {
        let (ps, vars) = ps_module(&[(1, 0, 4)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0]), io("TEXCOORD", 1, 2, 2, 1, 0, vars[0])];
        let producer = [io("TEXCOORD", 0, 0, 2, 5, 0, 3), io("TEXCOORD", 1, 2, 2, 6, 0, 4)];
        assert!(unsupported(link_stage_io(&[], &producer, &ps, &consumer)));
        let stays = [io("TEXCOORD", 0, 0, 2, 1, 0, 3), io("TEXCOORD", 1, 2, 2, 6, 0, 4)];
        assert!(unsupported(link_stage_io(&[], &stays, &ps, &consumer)), "one member moving drags the other");
    }

    #[test]
    fn packed_pixel_input_with_incompatible_component_offset_is_refused() {
        let (ps, vars) = ps_module(&[(1, 0, 4)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0]), io("TEXCOORD", 1, 2, 2, 1, 0, vars[0])];
        let below = [io("TEXCOORD", 1, 0, 2, 5, 0, 3)];
        assert!(unsupported(link_stage_io(&[], &below, &ps, &consumer)));
        let past_end = [io("TEXCOORD", 0, 2, 2, 5, 2, 3)];
        assert!(unsupported(link_stage_io(&[], &past_end, &ps, &consumer)));
    }

    #[test]
    fn unpacked_pixel_input_lands_on_packed_producer_channel() {
        let (ps, vars) = ps_module(&[(1, 0, 2)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0])];
        let producer = [io("TEXCOORD", 0, 2, 2, 1, 0, 3)];
        let linked = link_stage_io(&[], &producer, &ps, &consumer).unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[0], dec::LOCATION), vec![1]);
        assert_eq!(decorations(&linked, vars[0], dec::COMPONENT), vec![2]);
    }

    #[test]
    fn lone_16bit_pixel_input_relocates_as_its_declared_vec4() {
        let (ps, vars) = ps_module(&[(0, 0, 4)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 0, 0, vars[0])];
        let zw = [io("TEXCOORD", 0, 2, 2, 0, 0, 3)];
        assert!(unsupported(link_stage_io(&[], &zw, &ps, &consumer)), "Component 2 on a vec4 breaks VUID-04921");
        let other_row = [io("TEXCOORD", 0, 0, 2, 3, 0, 3)];
        let linked = link_stage_io(&[], &other_row, &ps, &consumer).unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[0], dec::LOCATION), vec![3]);
        assert!(decorations(&linked, vars[0], dec::COMPONENT).is_empty());
    }

    #[test]
    fn per_vertex_khr_pixel_input_unchanged_and_relocated() {
        let (ps, vars) = ps_module_with(&[(1, 0, 4)], true);
        check_valid(&ps);
        let shapes = spv_var_shapes(&ps, storage::INPUT).unwrap();
        assert_eq!(shapes.get(&vars[0]), Some(&SpvVarShape { scalar: ScalarTy::F32, cols: 4 }));
        let consumer = [io("TEXCOORD", 0, 0, 4, 1, 0, vars[0])];
        let same_row = [io("TEXCOORD", 0, 0, 4, 1, 0, 3)];
        assert!(link_stage_io(&[], &same_row, &ps, &consumer).unwrap().is_none(), "matching producer needs no patch");
        let moved = [io("TEXCOORD", 0, 0, 4, 6, 0, 3)];
        let linked = link_stage_io(&[], &moved, &ps, &consumer).unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[0], dec::LOCATION), vec![6]);

        let half = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0])];
        let zw = [io("TEXCOORD", 0, 2, 2, 1, 0, 3)];
        assert!(unsupported(link_stage_io(&[], &zw, &ps, &half)), "Component 2 on a per-vertex vec4 breaks VUID-04921");
        let other_row = [io("TEXCOORD", 0, 0, 2, 4, 0, 3)];
        let linked = link_stage_io(&[], &other_row, &ps, &half).unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[0], dec::LOCATION), vec![4]);
        assert!(decorations(&linked, vars[0], dec::COMPONENT).is_empty());
    }

    #[test]
    fn relocation_onto_a_lone_16bit_vec4_is_an_overlap() {
        let (ps, vars) = ps_module(&[(0, 0, 4), (1, 0, 2)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 0, 0, vars[0]), io("COLOR", 0, 0, 2, 1, 0, vars[1])];
        let producer = [io("TEXCOORD", 0, 0, 2, 0, 0, 3), io("COLOR", 0, 2, 2, 0, 0, 4)];
        assert!(unsupported(link_stage_io(&[], &producer, &ps, &consumer)));
    }

    #[test]
    fn pixel_input_missing_from_its_module_is_refused() {
        let (ps, vars) = ps_module(&[(1, 0, 2)]);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0] + 100)];
        let producer = [io("TEXCOORD", 0, 0, 2, 5, 0, 3)];
        assert!(matches!(link_stage_io(&[], &producer, &ps, &consumer), Err(ShaderError::Malformed(_))));
    }

    #[test]
    fn relocation_onto_another_pixel_input_is_refused() {
        let (ps, vars) = ps_module(&[(1, 0, 2), (1, 2, 2)]);
        check_valid(&ps);
        let consumer = [io("TEXCOORD", 0, 0, 2, 1, 0, vars[0]), io("COLOR", 0, 2, 2, 1, 2, vars[1])];
        let producer = [io("TEXCOORD", 0, 2, 2, 1, 2, 3)];
        assert!(unsupported(link_stage_io(&[], &producer, &ps, &consumer)));
    }

    #[test]
    fn per_vertex_and_smooth_cannot_share_a_linked_location() {
        let pv = Some(dec::PER_VERTEX_KHR);
        let producer = [io("TEXCOORD", 0, 0, 2, 2, 0, 3), io("COLOR", 0, 2, 2, 2, 2, 3)];
        let link = |interps: [Option<u32>; 2]| {
            let (ps, vars) = ps_module_decorated(&[(0, 0, 2, interps[0]), (1, 0, 2, interps[1])]);
            check_valid(&ps);
            let consumer = [io("TEXCOORD", 0, 0, 2, 0, 0, vars[0]), io("COLOR", 0, 0, 2, 1, 0, vars[1])];
            (link_stage_io(&[], &producer, &ps, &consumer), vars)
        };
        assert!(unsupported(link([pv, None]).0), "PerVertexKHR and smooth on one location break VUID-10604");
        assert!(unsupported(link([Some(dec::FLAT), None]).0), "Flat and smooth on one location break VUID-10604");
        let (linked, vars) = link([pv, pv]);
        let linked = linked.unwrap().expect("relocated");
        check_valid(&linked);
        assert_eq!(decorations(&linked, vars[1], dec::LOCATION), vec![2]);
        assert_eq!(decorations(&linked, vars[1], dec::COMPONENT), vec![2]);
    }
}
