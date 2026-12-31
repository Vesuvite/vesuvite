use crate::ShaderError;

use super::super::spv_emit::{Section, SpvModule};
use super::super::types::{
    ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450, SPIRV_GENERATOR_MAGIC, SPIRV_VERSION_1_6, ScalarTy,
    SpvId, builtin, cap, dec, exec_mode, exec_model, op, storage,
};
use super::super::{IoSemantic, SpirvShader};
use super::link::{Slot, any_overlap, physical_vars, spv_var_shapes};
use super::{RECT_MAX_SCALARS, RECT_VERTICES};

/// The rectangle-list GS for `vs`, its pass-through variables declared exactly as `vs.spirv` declares its outputs.
pub fn rect_list_gs_for_spirv(
    vs: &SpirvShader,
    _ps: Option<&SpirvShader>,
) -> Result<Vec<u32>, ShaderError> {
    let module = (!vs.spirv.is_empty()).then_some(&vs.spirv[..]);
    rect_list_gs_spirv_with_spv(&vs.output_semantics, module)
}

/// The rectangle-list GS for reflection `vs` whose module words `vs_words` live apart from it; empty words fail closed.
pub fn rect_list_gs_for_spirv_words(
    vs: &SpirvShader,
    vs_words: &[u32],
    _ps: Option<&SpirvShader>,
) -> Result<Vec<u32>, ShaderError> {
    if vs_words.is_empty() {
        return Err(ShaderError::Malformed("empty vertex SPIR-V"));
    }
    rect_list_gs_spirv_with_spv(&vs.output_semantics, Some(vs_words))
}

fn scalar_ty(m: &mut SpvModule, s: ScalarTy) -> SpvId {
    match s {
        ScalarTy::F32 => m.ty(op::TYPE_FLOAT, &[32]),
        ScalarTy::I32 => m.ty(op::TYPE_INT, &[32, 1]),
        _ => m.ty(op::TYPE_INT, &[32, 0]),
    }
}

fn elem_scalar(e: &IoSemantic) -> ScalarTy {
    match e.kind {
        6 | 7 => ScalarTy::F32,
        _ => match e.comp {
            9 => ScalarTy::F32,
            4 => ScalarTy::I32,
            _ => ScalarTy::U32,
        },
    }
}

fn is_dist(kind: u8) -> bool {
    matches!(kind, 6 | 7)
}

fn builtin_of(kind: u8) -> Option<u32> {
    match kind {
        3 => Some(builtin::POSITION),
        6 => Some(builtin::CLIP_DISTANCE),
        7 => Some(builtin::CULL_DISTANCE),
        10 => Some(builtin::PRIMITIVE_ID),
        _ => None,
    }
}

/// One variable the geometry shader passes through: a builtin, or a physical varying at `slot`.
struct GsVar {
    kind: u8,
    slot: Option<Slot>,
    cols: u8,
    scalar: ScalarTy,
}

/// The producer's physical output variables: builtins (distances merged), then one per varying variable.
fn gs_vars(outputs: &[IoSemantic], vs_spv: Option<&[u32]>) -> Result<Vec<GsVar>, ShaderError> {
    let decls = vs_spv.map(|spv| spv_var_shapes(spv, storage::OUTPUT)).transpose()?;
    let mut vars: Vec<GsVar> = Vec::with_capacity(outputs.len());
    for e in outputs.iter().filter(|e| builtin_of(e.kind).is_some()) {
        if is_dist(e.kind)
            && let Some(prev) = vars.iter_mut().find(|v| v.kind == e.kind)
        {
            prev.cols = prev.cols.saturating_add(e.cols);
            continue;
        }
        vars.push(GsVar { kind: e.kind, slot: None, cols: e.cols, scalar: elem_scalar(e) });
    }
    let varyings = physical_vars(outputs.iter().filter(|e| builtin_of(e.kind).is_none()), decls.as_ref())?;
    let spans: Vec<(Slot, u8)> = varyings.iter().map(|v| (v.slot, v.cols)).collect();
    if any_overlap(&spans) {
        return Err(unsupported("overlapping varying locations"));
    }
    for v in varyings {
        let scalar = match v.scalar {
            Some(declared) => declared,
            None => {
                let scalar = elem_scalar(v.members[0]);
                if v.members.iter().any(|s| elem_scalar(s) != scalar) {
                    return Err(unsupported("packed varying members of different carriers"));
                }
                scalar
            }
        };
        vars.push(GsVar { kind: 0, slot: Some(v.slot), cols: v.cols, scalar });
    }
    Ok(vars)
}

const fn unsupported(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

pub fn rect_list_gs_spirv(outputs: &[IoSemantic]) -> Result<Vec<u32>, ShaderError> {
    rect_list_gs_spirv_with_spv(outputs, None)
}

fn rect_list_gs_spirv_with_spv(outputs: &[IoSemantic], vs_spv: Option<&[u32]>) -> Result<Vec<u32>, ShaderError> {
    if outputs.iter().any(|e| matches!(e.kind, 4 | 5)) {
        return Err(unsupported(
            "a rectangle list with SV_RenderTargetArrayIndex or SV_ViewportArrayIndex",
        ));
    }
    let outputs = gs_vars(outputs, vs_spv)?;
    let Some(pos_idx) = outputs
        .iter()
        .position(|e| e.kind == 3 && e.scalar == ScalarTy::F32 && e.cols == 4)
    else {
        return Err(unsupported("a rectangle list without a four-component position"));
    };
    let scalars: u32 = outputs.iter().map(|e| u32::from(e.cols)).sum();
    if scalars * RECT_VERTICES > RECT_MAX_SCALARS {
        return Err(unsupported(
            "a rectangle list with more output components than a geometry shader emits",
        ));
    }

    let mut m = SpvModule::new();
    m.capability(cap::SHADER);
    m.capability(cap::GEOMETRY);
    m.inst(Section::MemoryModel, op::MEMORY_MODEL, &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450]);

    let f32_ty = scalar_ty(&mut m, ScalarTy::F32);
    let u32_ty = scalar_ty(&mut m, ScalarTy::U32);
    let bool_ty = m.ty(op::TYPE_BOOL, &[]);

    let mut in_vars = Vec::with_capacity(outputs.len());
    let mut out_vars = Vec::with_capacity(outputs.len());
    let mut elem_tys = Vec::with_capacity(outputs.len());
    for e in &outputs {
        match e.kind {
            6 => m.capability(cap::CLIP_DISTANCE),
            7 => m.capability(cap::CULL_DISTANCE),
            _ => {}
        }
        let scalar = scalar_ty(&mut m, e.scalar);
        let val_ty = if is_dist(e.kind) {
            let len = m.const_u32(u32::from(e.cols.max(1)));
            m.ty(op::TYPE_ARRAY, &[scalar, len])
        } else if e.cols <= 1 {
            scalar
        } else {
            m.ty(op::TYPE_VECTOR, &[scalar, u32::from(e.cols.min(4))])
        };
        let three = m.const_u32(3);
        let in_arr_ty = m.ty(op::TYPE_ARRAY, &[val_ty, three]);
        let in_ptr_ty = m.ty(op::TYPE_POINTER, &[storage::INPUT, in_arr_ty]);
        let out_ptr_ty = m.ty(op::TYPE_POINTER, &[storage::OUTPUT, val_ty]);
        let in_var = m.global_var(in_ptr_ty, storage::INPUT);
        let out_var = m.global_var(out_ptr_ty, storage::OUTPUT);

        for var in [in_var, out_var] {
            match (builtin_of(e.kind), e.slot) {
                (Some(b), _) => m.decorate(var, dec::BUILTIN, &[b]),
                (None, Some(slot)) => {
                    m.decorate(var, dec::LOCATION, &[slot.location]);
                    if slot.component != 0 {
                        m.decorate(var, dec::COMPONENT, &[u32::from(slot.component)]);
                    }
                }
                (None, None) => unreachable!("gs_vars gives every varying a slot"),
            }
        }
        in_vars.push(in_var);
        out_vars.push(out_var);
        elem_tys.push(val_ty);
    }

    let forward_prim_id = !outputs.iter().any(|e| e.kind == 10);
    let prim_vars = forward_prim_id.then(|| {
        let in_ptr = m.ty(op::TYPE_POINTER, &[storage::INPUT, u32_ty]);
        let out_ptr = m.ty(op::TYPE_POINTER, &[storage::OUTPUT, u32_ty]);
        let in_p = m.global_var(in_ptr, storage::INPUT);
        let out_p = m.global_var(out_ptr, storage::OUTPUT);
        m.decorate(in_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        m.decorate(out_p, dec::BUILTIN, &[builtin::PRIMITIVE_ID]);
        (in_p, out_p)
    });
    let vertex_ids: Vec<SpvId> = (0..3).map(|v| m.const_u32(v)).collect();
    let zero_f = m.constant(f32_ty, &[0]);

    let main = m.begin_void_function();
    for (mode, operands) in [
        (exec_mode::TRIANGLES, &[][..]),
        (exec_mode::INVOCATIONS, &[1][..]),
        (exec_mode::OUTPUT_TRIANGLE_STRIP, &[][..]),
        (exec_mode::OUTPUT_VERTICES, &[RECT_VERTICES][..]),
    ] {
        m.exec_mode(main, mode, operands);
    }
    let entry = m.next_id();
    m.inst(Section::FunctionBody, op::LABEL, &[entry]);
    let prim_pair = prim_vars.map(|(in_p, out_p)| (out_p, m.op(op::LOAD, u32_ty, &[in_p])));

    let mut corners: Vec<Vec<[SpvId; 3]>> = Vec::with_capacity(outputs.len());
    for (id, e) in outputs.iter().enumerate() {
        let scalar_id = scalar_ty(&mut m, e.scalar);
        let val_ty = elem_tys[id];
        let elem_ptr_ty = m.ty(op::TYPE_POINTER, &[storage::INPUT, val_ty]);
        let mut loaded = [0u32; 3];
        for (v, &vi) in vertex_ids.iter().enumerate() {
            let ptr = m.op(op::ACCESS_CHAIN, elem_ptr_ty, &[in_vars[id], vi]);
            loaded[v] = m.op(op::LOAD, val_ty, &[ptr]);
        }
        let mut columns = Vec::with_capacity(usize::from(e.cols));
        for col in 0..e.cols {
            columns.push(loaded.map(|vert| {
                if e.cols == 1 && !is_dist(e.kind) {
                    vert
                } else {
                    m.op(op::COMPOSITE_EXTRACT, scalar_id, &[vert, u32::from(col)])
                }
            }));
        }
        corners.push(columns);
    }

    let (x, y, w) = (
        corners[pos_idx][0],
        corners[pos_idx][1],
        corners[pos_idx][3],
    );
    let mut plain = m.op(op::F_ORD_GREATER_THAN, bool_ty, &[w[0], zero_f]);
    for &other in &w[1..] {
        let eq = m.op(op::F_ORD_EQUAL, bool_ty, &[other, w[0]]);
        plain = m.op(op::LOGICAL_AND, bool_ty, &[plain, eq]);
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let sx = m.op(op::F_ORD_EQUAL, bool_ty, &[x[i], x[j]]);
        let sy = m.op(op::F_ORD_EQUAL, bool_ty, &[y[i], y[j]]);
        let together = m.op(op::LOGICAL_AND, bool_ty, &[sx, sy]);
        let apart = m.op(op::LOGICAL_NOT, bool_ty, &[together]);
        plain = m.op(op::LOGICAL_AND, bool_ty, &[plain, apart]);
    }

    let mut corner = Vec::with_capacity(3);
    for i in 0..3 {
        let (a, c) = ((i + 1) % 3, (i + 2) % 3);
        let xa = m.op(op::F_ORD_EQUAL, bool_ty, &[x[i], x[a]]);
        let yc = m.op(op::F_ORD_EQUAL, bool_ty, &[y[i], y[c]]);
        let xc = m.op(op::F_ORD_EQUAL, bool_ty, &[x[i], x[c]]);
        let ya = m.op(op::F_ORD_EQUAL, bool_ty, &[y[i], y[a]]);
        let one = m.op(op::LOGICAL_AND, bool_ty, &[xa, yc]);
        let other = m.op(op::LOGICAL_AND, bool_ty, &[xc, ya]);
        let shares = m.op(op::LOGICAL_OR, bool_ty, &[one, other]);
        let mut here = m.op(op::LOGICAL_AND, bool_ty, &[shares, plain]);
        for &found in &corner {
            let earlier = m.op(op::LOGICAL_NOT, bool_ty, &[found]);
            here = m.op(op::LOGICAL_AND, bool_ty, &[here, earlier]);
        }
        corner.push(here);
    }

    let mut emitted: Vec<Vec<[SpvId; 6]>> = Vec::with_capacity(outputs.len());
    for (id, columns) in corners.iter().enumerate() {
        let scalar = outputs[id].scalar;
        let scalar_id = scalar_ty(&mut m, scalar);
        let mut out_cols = Vec::with_capacity(columns.len());
        for &[p0, p1, p2] in columns {
            let mut fourth = p0;
            if scalar == ScalarTy::F32 {
                for (k, (a, c, at)) in [(p1, p2, p0), (p2, p0, p1), (p0, p1, p2)]
                    .into_iter()
                    .enumerate()
                {
                    let sum = m.op(op::F_ADD, f32_ty, &[a, c]);
                    let opp = m.op(op::F_SUB, f32_ty, &[sum, at]);
                    fourth = m.op(op::SELECT, f32_ty, &[corner[k], opp, fourth]);
                }
            }
            let third = m.op(op::SELECT, scalar_id, &[corner[0], fourth, p2]);
            let fifth = m.op(op::SELECT, scalar_id, &[corner[1], p2, fourth]);
            let sixth0 = m.op(op::SELECT, scalar_id, &[corner[0], p2, p1]);
            let sixth = m.op(op::SELECT, scalar_id, &[corner[1], fourth, sixth0]);
            out_cols.push([p0, p1, third, p0, fifth, sixth]);
        }
        emitted.push(out_cols);
    }

    for vertex in 0..RECT_VERTICES as usize {
        for (id, columns) in emitted.iter().enumerate() {
            let e = &outputs[id];
            let val = if e.cols == 1 && !is_dist(e.kind) {
                columns[0][vertex]
            } else {
                let comps: Vec<SpvId> = columns.iter().map(|c| c[vertex]).collect();
                m.op(op::COMPOSITE_CONSTRUCT, elem_tys[id], &comps)
            };
            m.inst(Section::FunctionBody, op::STORE, &[out_vars[id], val]);
        }
        if let Some((out_p, pid)) = prim_pair {
            m.inst(Section::FunctionBody, op::STORE, &[out_p, pid]);
        }
        m.inst(Section::FunctionBody, op::EMIT_VERTEX, &[]);
        if vertex == 2 || vertex == 5 {
            m.inst(Section::FunctionBody, op::END_PRIMITIVE, &[]);
        }
    }
    m.inst(Section::FunctionBody, op::RETURN, &[]);
    m.end_function();
    Ok(m.finish(
        SPIRV_VERSION_1_6,
        SPIRV_GENERATOR_MAGIC,
        (exec_model::GEOMETRY, main, "main"),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::super::validate::validate_spirv;
    use super::*;

    fn sem(name: &str, index: u32, kind: u8, comp: u8, row: u32, col: u8, cols: u8) -> IoSemantic {
        IoSemantic {
            name: name.to_string(),
            index,
            kind,
            comp,
            row,
            col,
            cols,
            location: row,
            component: col,
            per_primitive: false,
            var_id: 0,
        }
    }

    fn run_spirv_val(words: &[u32]) {
        if crate::spirv_val::is_available_for("vulkan1.3") {
            if let Err(err) = crate::spirv_val::validate_words(words, "vulkan1.3") {
                panic!("spirv-val failed:\n{err}");
            }
        }
    }

    fn count_op(words: &[u32], opcode: u16) -> usize {
        let mut at = 5;
        let mut n = 0;
        while at < words.len() {
            n += usize::from(words[at] as u16 == opcode);
            at += (words[at] >> 16).max(1) as usize;
        }
        n
    }

    #[test]
    fn rect_list_gs_spirv_passes_spirv_val() {
        let outputs = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("TEXCOORD", 0, 0, 9, 1, 0, 2),
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv");
        validate_spirv(&spirv).expect("self-validate rect_list_gs_spirv");
        run_spirv_val(&spirv);
        assert_eq!(count_op(&spirv, op::EMIT_VERTEX), RECT_VERTICES as usize);
        assert_eq!(count_op(&spirv, op::END_PRIMITIVE), 2);
    }

    /// Neither push data nor a descriptor: the same stage serves the slot lists and the records.
    #[test]
    fn it_reads_nothing_but_its_vertices() {
        let spirv = rect_list_gs_spirv(&[sem("SV_Position", 0, 3, 9, 0, 0, 4), sem("TEXCOORD", 0, 0, 9, 1, 0, 2)]).unwrap();
        let classes: Vec<u32> = insts(&spirv).filter(|i| i[0] as u16 == op::VARIABLE).map(|i| i[3]).collect();
        assert!(!classes.is_empty() && classes.iter().all(|class| [storage::INPUT, storage::OUTPUT].contains(class)), "{classes:?}");
    }

    fn insts(words: &[u32]) -> impl Iterator<Item = &[u32]> {
        let mut at = 5;
        std::iter::from_fn(move || {
            let inst = words.get(at..at + (words.get(at)? >> 16).max(1) as usize)?;
            at += inst.len();
            Some(inst)
        })
    }

    /// `(storage, lanes, Component)` and the scalar type instruction of each variable decorated `Location loc`.
    fn location_decls(words: &[u32], loc: u32) -> Vec<((u32, u32, Option<u32>), Vec<u32>)> {
        let def = |id: u32| insts(words).find(|i| i.len() > 1 && matches!(i[0] as u16, op::TYPE_POINTER | op::TYPE_ARRAY | op::TYPE_VECTOR | op::TYPE_FLOAT | op::TYPE_INT | op::VARIABLE) && i[if i[0] as u16 == op::VARIABLE { 2 } else { 1 }] == id);
        let comp = |id: u32| insts(words).find(|i| i[0] as u16 == op::DECORATE && i[1] == id && i[2] == dec::COMPONENT).map(|i| i[3]);
        insts(words)
            .filter(|i| i[0] as u16 == op::DECORATE && i[2] == dec::LOCATION && i[3] == loc)
            .map(|d| {
                let var = def(d[1]).expect("variable");
                let ptr = def(var[1]).expect("pointer");
                let mut ty = def(ptr[3]).expect("value type");
                if ty[0] as u16 == op::TYPE_ARRAY {
                    ty = def(ty[2]).expect("array element");
                }
                let (n, scalar) = if ty[0] as u16 == op::TYPE_VECTOR { (ty[3], def(ty[2]).expect("lane")) } else { (1, ty) };
                ((var[3], n, comp(d[1])), scalar[2..].to_vec())
            })
            .collect()
    }

    /// `(storage, component count of the per-vertex value, Component)` of each variable decorated `Location loc`.
    fn location_vars(words: &[u32], loc: u32) -> Vec<(u32, u32, Option<u32>)> {
        location_decls(words, loc).into_iter().map(|(v, _)| v).collect()
    }

    /// A vertex shader writing nothing, declaring `Position` and one output per `(location, carrier, lanes)`.
    fn vs_module(outputs: &[(u32, ScalarTy, u32)]) -> SpirvShader {
        let mut m = SpvModule::new();
        m.capability(cap::SHADER);
        m.inst(Section::MemoryModel, op::MEMORY_MODEL, &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450]);
        let f32_ty = scalar_ty(&mut m, ScalarTy::F32);
        let vec4 = m.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
        let pos_ptr = m.ty(op::TYPE_POINTER, &[storage::OUTPUT, vec4]);
        let pos = m.global_var(pos_ptr, storage::OUTPUT);
        m.decorate(pos, dec::BUILTIN, &[builtin::POSITION]);
        let mut semantics = vec![sem("SV_Position", 0, 3, 9, 0, 0, 4)];
        for &(location, carrier, lanes) in outputs {
            let lane = scalar_ty(&mut m, carrier);
            let ty = if lanes == 1 { lane } else { m.ty(op::TYPE_VECTOR, &[lane, lanes]) };
            let ptr = m.ty(op::TYPE_POINTER, &[storage::OUTPUT, ty]);
            let var = m.global_var(ptr, storage::OUTPUT);
            m.decorate(var, dec::LOCATION, &[location]);
            semantics.push(IoSemantic { var_id: var, ..sem("", 0, 0, 0, location, 0, 0) });
        }
        let main = m.begin_void_function();
        let label = m.next_id();
        m.inst(Section::FunctionBody, op::LABEL, &[label]);
        m.inst(Section::FunctionBody, op::RETURN, &[]);
        m.end_function();
        let spirv = m.finish(SPIRV_VERSION_1_6, SPIRV_GENERATOR_MAGIC, (exec_model::VERTEX, main, "main"));
        run_spirv_val(&spirv);
        SpirvShader {
            stage: crate::HwStage::Vs,
            spirv,
            entry_point: "main",
            workgroup_size: None,
            required_subgroup_size: None,
            mesh_info: None,
            capabilities: Default::default(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_bindings: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            input_semantics: Vec::new(),
            output_semantics: semantics,
            prim_output_semantics: Vec::new(),
            push_plan: None,
        }
    }

    /// Replaces `vs`'s varyings with `(variable n, name, index, comp, col, cols)` elements carried by its `n`th declared output.
    fn varyings(vs: &mut SpirvShader, elems: &[(usize, &str, u32, u8, u8, u8)]) {
        let vars: Vec<IoSemantic> = vs.output_semantics.clone();
        vs.output_semantics.truncate(1);
        for &(n, name, index, comp, col, cols) in elems {
            let var = &vars[n + 1];
            vs.output_semantics.push(IoSemantic { name: name.into(), index, comp, col, cols, ..var.clone() });
        }
    }

    const FLOAT: [u32; 1] = [32];
    const UINT: [u32; 2] = [32, 0];

    #[test]
    fn lone_16bit_varying_gs_matches_the_declared_vec4() {
        let mut vs = vs_module(&[(0, ScalarTy::F32, 4)]);
        varyings(&mut vs, &[(0, "TEXCOORD", 0, 9, 0, 2)]);
        let gs = rect_list_gs_for_spirv(&vs, None).expect("lone F16 .xy");
        validate_spirv(&gs).expect("self-validate lone 16-bit rect_list GS");
        run_spirv_val(&gs);
        let (i, o) = (storage::INPUT, storage::OUTPUT);
        let want = vec![((i, 4, None), FLOAT.to_vec()), ((o, 4, None), FLOAT.to_vec())];
        assert_eq!(location_decls(&gs, 0), want, "the VS declares a vec4, never the semantic's vec2");
        assert_eq!(location_vars(&rect_list_gs_spirv(&vs.output_semantics).unwrap(), 0)[0].1, 2, "semantics alone guess a vec2");
    }

    #[test]
    fn split_reflection_and_words_gs_matches_the_declared_vec4() {
        let mut vs = vs_module(&[(0, ScalarTy::F32, 4)]);
        varyings(&mut vs, &[(0, "TEXCOORD", 0, 9, 0, 2)]);
        let words = std::mem::take(&mut vs.spirv);
        let gs = rect_list_gs_for_spirv_words(&vs, &words, None).expect("lone F16 .xy from separate words");
        validate_spirv(&gs).expect("self-validate split-layout rect_list GS");
        run_spirv_val(&gs);
        let (i, o) = (storage::INPUT, storage::OUTPUT);
        assert_eq!(location_decls(&gs, 0), vec![((i, 4, None), FLOAT.to_vec()), ((o, 4, None), FLOAT.to_vec())]);
        assert!(matches!(rect_list_gs_for_spirv_words(&vs, &[], None), Err(ShaderError::Malformed(_))), "no vec2 guess");
    }

    #[test]
    fn mixed_signed_16bit_row_gs_takes_the_declared_uvec4() {
        let mut vs = vs_module(&[(1, ScalarTy::U32, 4)]);
        varyings(&mut vs, &[(0, "TEXCOORD", 0, 5, 0, 2), (0, "TEXCOORD", 1, 4, 2, 2)]);
        let gs = rect_list_gs_for_spirv(&vs, None).expect("U16 + I16 row declared uvec4");
        validate_spirv(&gs).expect("self-validate mixed 16-bit rect_list GS");
        run_spirv_val(&gs);
        let (i, o) = (storage::INPUT, storage::OUTPUT);
        let want = vec![((i, 4, None), UINT.to_vec()), ((o, 4, None), UINT.to_vec())];
        assert_eq!(location_decls(&gs, 1), want);
        assert!(matches!(rect_list_gs_spirv(&vs.output_semantics), Err(ShaderError::Unsupported { .. })));
    }

    #[test]
    fn varying_missing_from_the_vs_module_is_refused() {
        let mut vs = vs_module(&[(0, ScalarTy::F32, 4)]);
        varyings(&mut vs, &[(0, "TEXCOORD", 0, 9, 0, 2)]);
        vs.output_semantics[1].var_id += 100;
        assert!(matches!(rect_list_gs_for_spirv(&vs, None), Err(ShaderError::Malformed(_))));
        let mut narrow = vs_module(&[(0, ScalarTy::F32, 2)]);
        varyings(&mut narrow, &[(0, "TEXCOORD", 0, 9, 0, 4)]);
        assert!(matches!(rect_list_gs_for_spirv(&narrow, None), Err(ShaderError::Unsupported { .. })));
    }

    fn at(s: IoSemantic, location: u32, component: u8, var_id: u32) -> IoSemantic {
        IoSemantic { location, component, var_id, ..s }
    }

    #[test]
    fn packed_16bit_row_is_one_physical_gs_variable() {
        let packed = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            at(sem("TEXCOORD", 0, 0, 9, 1, 0, 2), 1, 0, 7),
            at(sem("TEXCOORD", 1, 0, 9, 1, 2, 2), 1, 0, 7),
            at(sem("COLOR", 0, 0, 9, 2, 2, 2), 2, 0, 8),
            at(sem("COLOR", 1, 0, 9, 3, 2, 2), 3, 2, 9),
        ];
        let spirv = rect_list_gs_spirv(&packed).expect("packed rows");
        validate_spirv(&spirv).expect("self-validate packed rect_list_gs_spirv");
        run_spirv_val(&spirv);
        let (i, o) = (storage::INPUT, storage::OUTPUT);
        assert_eq!(location_vars(&spirv, 1), vec![(i, 4, None), (o, 4, None)], "xy+zw share one vec4");
        assert_eq!(location_vars(&spirv, 2), vec![(i, 4, None), (o, 4, None)], "packed .zw keeps its row");
        assert_eq!(location_vars(&spirv, 3), vec![(i, 2, Some(2)), (o, 2, Some(2))], "unpacked .zw is a vec2");

        let overlap = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            at(sem("TEXCOORD", 0, 0, 9, 1, 0, 4), 1, 0, 7),
            at(sem("TEXCOORD", 1, 0, 9, 1, 2, 2), 1, 2, 8),
        ];
        assert!(matches!(rect_list_gs_spirv(&overlap), Err(ShaderError::Unsupported { .. })));
        let split = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            at(sem("TEXCOORD", 0, 0, 9, 1, 0, 2), 1, 0, 7),
            at(sem("TEXCOORD", 1, 0, 9, 2, 2, 2), 2, 0, 7),
        ];
        assert!(matches!(rect_list_gs_spirv(&split), Err(ShaderError::Unsupported { .. })));
        let mixed = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            at(sem("TEXCOORD", 0, 0, 9, 1, 0, 2), 1, 0, 7),
            at(sem("TEXCOORD", 1, 0, 5, 1, 2, 2), 1, 0, 7),
        ];
        assert!(matches!(rect_list_gs_spirv(&mixed), Err(ShaderError::Unsupported { .. })));
    }

    #[test]
    fn rect_list_gs_spirv_multi_attrs_passes_spirv_val() {
        let outputs = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("COLOR", 0, 0, 9, 1, 0, 4),
            sem("TEXCOORD", 0, 0, 9, 2, 0, 2),
            sem("TEXCOORD", 1, 0, 5, 2, 2, 1),
            sem("TEXCOORD", 2, 0, 4, 3, 0, 2),
            sem("SV_ClipDistance", 0, 6, 9, 6, 0, 2),
            sem("SV_ClipDistance", 1, 6, 9, 7, 0, 1),
        ];
        let spirv = rect_list_gs_spirv(&outputs).expect("rect_list_gs_spirv multi-attr");
        validate_spirv(&spirv).expect("self-validate multi-attr rect_list_gs_spirv");
        run_spirv_val(&spirv);
        let with_layer = vec![
            sem("SV_Position", 0, 3, 9, 0, 0, 4),
            sem("SV_RenderTargetArrayIndex", 0, 4, 5, 1, 0, 1),
        ];
        assert!(rect_list_gs_spirv(&with_layer).is_err());
        let no_position = vec![sem("TEXCOORD", 0, 0, 9, 1, 0, 2)];
        assert!(rect_list_gs_spirv(&no_position).is_err());
    }
}
