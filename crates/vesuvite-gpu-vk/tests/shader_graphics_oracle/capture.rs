use crate::{draw::SIDE, oracle::spirv_val_strict};
use vesuvite_shader::{
    HwStage,
    emit_spirv::{
        IoSemantic, SpirvShader,
        types::{builtin, dec, glsl_op, op, storage},
    },
};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Stdio};

pub const VERTICES: u32 = 96;
pub const CLEAR: u32 = 0x4a5a1234;

fn instructions(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
    let mut tail = &words[5..];
    std::iter::from_fn(move || {
        let &w = tail.first()?;
        let (head, rest) = tail.split_at((w >> 16) as usize);
        tail = rest;
        Some((w as u16, &head[1..]))
    })
}

fn compile(stage: &str, source: &str) -> Result<Vec<u32>, String> {
    let mut child = Command::new("glslc")
        .args([
            &format!("-fshader-stage={stage}"),
            "--target-env=vulkan1.3",
            "-o",
            "-",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("glslc: {e}"))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    spirv_val_strict(&out.stdout)?;
    Ok(out
        .stdout
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

const BUILTIN_PRIMITIVE_POINT_INDICES_EXT: u32 = 5294;
#[derive(Default)]
struct Module<'a> {
    ids: BTreeMap<u32, (u16, &'a [u32])>,
    type_ids: std::collections::BTreeSet<u32>,
    value_types: BTreeMap<u32, u32>,
    builtins: BTreeMap<u32, u32>,
    var_builtins: BTreeMap<u32, u32>,
    member_builtins: BTreeMap<(u32, u32), u32>,
    structs: BTreeMap<u32, &'a [u32]>,
    input_vars: Vec<u32>,
    output_vars: Vec<u32>,
}

impl<'a> Module<'a> {
    fn parse(words: &'a [u32]) -> Self {
        let mut m = Self::default();
        for (code, a) in instructions(words) {
            match code {
                op::DECORATE if a.len() >= 3 && a[1] == dec::BUILTIN => {
                    m.builtins.insert(a[2], a[0]);
                    m.var_builtins.insert(a[0], a[2]);
                }
                op::MEMBER_DECORATE if a.len() >= 4 && a[2] == dec::BUILTIN => {
                    m.member_builtins.insert((a[0], a[1]), a[3]);
                }
                op::TYPE_STRUCT if !a.is_empty() => {
                    m.type_ids.insert(a[0]);
                    m.structs.insert(a[0], &a[1..]);
                    m.ids.insert(a[0], (code, &a[1..]));
                }
                op::TYPE_VOID
                | op::TYPE_FUNCTION
                | op::TYPE_VECTOR
                | op::TYPE_POINTER
                | op::TYPE_BOOL
                | op::TYPE_ARRAY
                | op::TYPE_FLOAT
                | op::TYPE_INT
                | op::TYPE_RUNTIME_ARRAY => {
                    if !a.is_empty() {
                        m.type_ids.insert(a[0]);
                        m.ids.insert(a[0], (code, &a[1..]));
                    }
                }
                op::ACCESS_CHAIN
                | op::IN_BOUNDS_ACCESS_CHAIN
                | op::VARIABLE
                | op::CONSTANT
                | op::CONSTANT_NULL => {
                    if a.len() >= 2 {
                        m.ids.insert(a[1], (code, a));
                        m.value_types.insert(a[1], a[0]);
                        if code == op::VARIABLE && a.get(2) == Some(&storage::OUTPUT) {
                            m.output_vars.push(a[1]);
                        }
                        if code == op::VARIABLE && a.get(2) == Some(&storage::INPUT) {
                            m.input_vars.push(a[1]);
                        }
                    }
                }
                _ => {
                    if a.len() >= 2 && m.type_ids.contains(&a[0]) {
                        m.value_types.insert(a[1], a[0]);
                    }
                }
            }
        }
        m
    }

    fn resolve_chain(&self, mut pointer: u32) -> (u32, Vec<u32>) {
        let mut segments: Vec<&[u32]> = Vec::new();
        let mut hops = 0usize;
        while let Some(&(op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, p)) = self.ids.get(&pointer)
        {
            if p.len() < 3 || hops >= 16 {
                break;
            }
            segments.push(&p[3..]);
            pointer = p[2];
            hops += 1;
        }
        let mut path = Vec::new();
        for seg in segments.into_iter().rev() {
            path.extend_from_slice(seg);
        }
        (pointer, path)
    }

    fn const_u32(&self, id: u32) -> Result<u32, &'static str> {
        match self.ids.get(&id) {
            Some(&(op::CONSTANT, [ty, _, n, ..]))
                if matches!(self.ids.get(ty), Some((op::TYPE_INT, [32, ..]))) =>
            {
                Ok(*n)
            }
            Some(&(op::CONSTANT_NULL, [ty, _]))
                if matches!(self.ids.get(ty), Some((op::TYPE_INT, [32, ..]))) =>
            {
                Ok(0)
            }
            _ => Err("dynamic interface component"),
        }
    }

    fn input_builtin_var(&self, builtin_id: u32) -> Option<u32> {
        self.input_vars
            .iter()
            .copied()
            .find(|&v| self.var_builtins.get(&v) == Some(&builtin_id))
    }

    fn output_builtin_var(&self, builtin_id: u32) -> Option<u32> {
        self.output_vars
            .iter()
            .copied()
            .find(|&v| self.var_builtins.get(&v) == Some(&builtin_id))
    }

    fn array_elem_and_len(&self, ty: u32) -> Result<(u32, u32), String> {
        let Some(&(op::TYPE_ARRAY, [elem, len_id])) = self.ids.get(&ty) else {
            return Err(format!("expected array type %{ty}"));
        };
        let len = self
            .const_u32(*len_id)
            .map_err(|_| format!("non-constant array length %{len_id}"))?;
        Ok((*elem, len))
    }

    fn is_f32(&self, ty: u32) -> bool {
        matches!(self.ids.get(&ty), Some((op::TYPE_FLOAT, [32])))
    }

    fn is_f16(&self, ty: u32) -> bool {
        matches!(self.ids.get(&ty), Some((op::TYPE_FLOAT, [16])))
    }

    fn is_supported_scalar(&self, ty: u32) -> bool {
        matches!(
            self.ids.get(&ty),
            Some((op::TYPE_FLOAT, [16 | 32]))
                | Some((op::TYPE_INT, [8 | 16 | 32, _]))
                | Some((op::TYPE_BOOL, _))
        )
    }

    fn field_shape(&self, ty: u32) -> Result<FieldShape, String> {
        match self.ids.get(&ty) {
            Some(&(op::TYPE_ARRAY, [elem, len_id])) => {
                let len = self
                    .const_u32(*len_id)
                    .map_err(|_| format!("non-constant array length %{len_id}"))?;
                if len == 0 {
                    return Err(format!("zero-length output array %{ty}"));
                }
                match self.ids.get(elem) {
                    Some(&(op::TYPE_VECTOR, [scalar, elem_cols]))
                        if self.is_supported_scalar(*scalar) =>
                    {
                        Ok(FieldShape::VectorArray {
                            scalar: *scalar,
                            elem_ty: *elem,
                            len,
                            elem_cols: *elem_cols,
                        })
                    }
                    _ if self.is_supported_scalar(*elem) => Ok(FieldShape::ScalarArray {
                        scalar: *elem,
                        len,
                    }),
                    _ => Err(format!("unsupported output array element type %{elem}")),
                }
            }
            Some(&(op::TYPE_VECTOR, [scalar, len])) if self.is_supported_scalar(*scalar) => {
                Ok(FieldShape::Vector {
                    scalar: *scalar,
                    len: *len,
                })
            }
            _ if self.is_supported_scalar(ty) => Ok(FieldShape::Scalar { scalar: ty }),
            _ => Err(format!("unsupported export field type %{ty}")),
        }
    }

    fn output_struct_builtin(&self, mesh: bool, builtin_id: u32) -> Option<(u32, u32)> {
        for &var in &self.output_vars {
            let Ok(mut ty) = self.pointee(var, storage::OUTPUT) else {
                continue;
            };
            if mesh {
                let Some(&(op::TYPE_ARRAY, [elem, _])) = self.ids.get(&ty) else {
                    continue;
                };
                ty = *elem;
            }
            let Some(members) = self.structs.get(&ty) else {
                continue;
            };
            for member in 0..members.len() as u32 {
                if self.member_builtins.get(&(ty, member)) == Some(&builtin_id) {
                    return Some((var, member));
                }
            }
        }
        None
    }

    fn stored_output_targets(&self, words: &[u32], mesh: bool) -> std::collections::BTreeSet<(u32, Option<u32>)> {
        let mut out = std::collections::BTreeSet::new();
        for (code, a) in instructions(words) {
            if code != op::STORE || a.is_empty() {
                continue;
            }
            let (var, path) = self.resolve_chain(a[0]);
            if self.pointee(var, storage::OUTPUT).is_err() {
                continue;
            }
            out.insert((var, None));
            let member_pos = usize::from(mesh);
            if let Some(&member_id) = path.get(member_pos)
                && let Ok(member) = self.const_u32(member_id)
            {
                out.insert((var, Some(member)));
            }
        }
        out
    }

    fn pointee(&self, id: u32, class: u32) -> Result<u32, String> {
        let Some(&(_, [ptr, ..])) = self.ids.get(&id) else {
            return Err(format!("missing interface pointer %{id}"));
        };
        match self.ids.get(ptr) {
            Some(&(op::TYPE_POINTER, [storage, ty])) if *storage == class => Ok(*ty),
            _ => Err(format!("wrong pointer storage for %{id}")),
        }
    }

    fn components(&self, ty: u32) -> (u32, u32) {
        match self.ids.get(&ty) {
            Some(&(op::TYPE_VECTOR, [scalar, count])) => (*scalar, *count),
            _ => (ty, 1),
        }
    }

    fn varying(&self, var: u32, pixel: bool) -> Result<(&'static str, u32), String> {
        if !matches!(self.ids.get(&var), Some((op::VARIABLE, _))) {
            return Err(format!("missing interface variable %{var}"));
        }
        let mut ty = self.pointee(
            var,
            if pixel {
                storage::INPUT
            } else {
                storage::OUTPUT
            },
        )?;
        if let Some(&(op::TYPE_ARRAY, [element, _])) = self.ids.get(&ty) {
            ty = *element;
        }
        let (scalar, cols) = self.components(ty);
        let name = match self.ids.get(&scalar) {
            Some((op::TYPE_FLOAT, [32])) => "float",
            Some((op::TYPE_INT, [32, 1])) => "int",
            Some((op::TYPE_INT, [32, 0])) => "uint",
            _ => return Err(format!("unsupported interface type %{ty}")),
        };
        Ok((name, cols))
    }
}

// v2 keeps declared-but-unemitted signature slots with var_id 0; they have no SPIR-V variable.
fn emitted_semantics(xs: &[IoSemantic]) -> impl Iterator<Item = (usize, &IoSemantic)> {
    xs.iter().enumerate().filter(|(_, x)| x.var_id != 0)
}

// Entries sharing one packed variable (16-bit halves) collapse to the first, placed at the lowest (location, component).
fn packed_variables(xs: &[IoSemantic]) -> Vec<(usize, IoSemantic)> {
    let mut vars: Vec<(usize, IoSemantic)> = Vec::new();
    for (i, x) in emitted_semantics(xs).filter(|(_, x)| x.kind == 0) {
        match vars.iter_mut().find(|(_, v)| v.var_id == x.var_id) {
            Some((_, v)) => {
                if (x.location, x.component) < (v.location, v.component) {
                    (v.location, v.component) = (x.location, x.component);
                }
            }
            None => vars.push((i, x.clone())),
        }
    }
    vars
}

fn companion_source(s: &SpirvShader) -> Result<String, String> {
    let module = Module::parse(&s.spirv);
    let pixel = s.stage == HwStage::Ps;
    let mut source = String::from("#version 460\n");
    let mut body = if pixel {
        String::from(
            "void main(){ vec2 uv=vec2((gl_VertexIndex<<1)&2,gl_VertexIndex&2);gl_Position=vec4(uv*2.-1.,.5,1.);\n",
        )
    } else {
        String::from(
            "layout(location=0)out uvec4 color; void main(){ color=uvec4(floatBitsToUint(gl_FragCoord.xy),0u,0u);\n",
        )
    };
    let semantics = if pixel {
        &s.input_semantics
    } else {
        &s.output_semantics
    };
    for (i, x) in packed_variables(semantics) {
        let (scalar, cols) = module.varying(x.var_id, pixel)?;
        let float = scalar == "float";
        let ty = if cols == 1 {
            scalar.to_string()
        } else {
            format!("{}vec{cols}", if float { "" } else { &scalar[..1] })
        };
        let dir = if pixel { "out" } else { "in" };
        let flat = if !pixel
            || !float
            || instructions(&s.spirv).any(|(o, a)| o == op::DECORATE && a == [x.var_id, dec::FLAT])
        {
            "flat"
        } else {
            ""
        };
        source += &format!(
            "layout(location={},component={}) {flat} {dir} {ty} v{i};\n",
            x.location, x.component
        );
        if pixel {
            let value = if float {
                format!("vec4(uv,0.25,1.)+float({i})/32.")
            } else {
                format!("uvec4({i},1,2,3)")
            };
            body += &format!("v{i}={ty}(({value}).{});\n", &"xyzw"[..cols as usize]);
        } else {
            let expr = if cols == 1 {
                format!("v{i}")
            } else {
                format!("v{i}.x")
            };
            let bits = if float {
                format!("floatBitsToUint({expr})")
            } else {
                format!("uint({expr})")
            };
            body += &format!("color[{}]^={bits};\n", i % 4);
        }
    }
    Ok(source + &body + "}")
}

pub fn companion(a: &SpirvShader, b: &SpirvShader) -> Result<Vec<u32>, String> {
    let source = companion_source(a)?;
    if source != companion_source(b)? {
        return Err("wave modes disagree on companion interface".into());
    }
    compile(
        if a.stage == HwStage::Ps {
            "vert"
        } else {
            "frag"
        },
        &source,
    )
}

fn put(dst: &mut Vec<u32>, code: u16, args: &[u32]) {
    dst.push(((args.len() + 1) as u32) << 16 | u32::from(code));
    dst.extend_from_slice(args);
}

struct Tap {
    bound: u32,
    globals: Vec<u32>,
    body: Vec<u32>,
    uint: u32,
    constants: BTreeMap<u32, u32>,
    created_types: BTreeMap<(u16, Vec<u32>), u32>,
    guarded_calls: usize,
}

struct CellStore {
    buffer: u32,
    word: u32,
    zero: u32,
    one: u32,
    presence_offset: u32,
    void_ty: u32,
    guard_fn: u32,
}

impl Tap {
    fn id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }
    fn constant(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.constants.get(&v) {
            return id;
        }
        let id = self.id();
        put(&mut self.globals, op::CONSTANT, &[self.uint, id, v]);
        self.constants.insert(v, id);
        id
    }
    fn emit(&mut self, code: u16, ty: u32, a: &[u32]) -> u32 {
        let id = self.id();
        put(&mut self.body, code, &[&[ty, id][..], a].concat());
        id
    }

    fn find_type(&mut self, m: &Module, code: u16, args: &[u32]) -> u32 {
        if let Some((&id, _)) = m.ids.iter().find(|(_, def)| **def == (code, args)) {
            return id;
        }
        let key = (code, args.to_vec());
        if let Some(&id) = self.created_types.get(&key) {
            return id;
        }
        let id = self.id();
        put(&mut self.globals, code, &[&[id][..], args].concat());
        self.created_types.insert(key, id);
        id
    }

    fn index_as_u32(&mut self, m: &Module, id: u32) -> Result<u32, String> {
        let Some(&ty) = m.value_types.get(&id) else {
            return Err(format!("missing type for index %{id}"));
        };
        if ty == self.uint {
            return Ok(id);
        }
        match m.ids.get(&ty) {
            Some((op::TYPE_INT, [32, _])) => Ok(self.emit(op::BITCAST, self.uint, &[id])),
            Some((op::TYPE_INT, [w, 1])) if *w != 32 => {
                Ok(self.emit(op::S_CONVERT, self.uint, &[id]))
            }
            Some((op::TYPE_INT, [w, _])) if *w != 32 => {
                Ok(self.emit(op::U_CONVERT, self.uint, &[id]))
            }
            _ => Err(format!("non-integer index %{id} (type %{ty})")),
        }
    }

    fn scalar_to_bits(
        &mut self,
        m: &Module,
        scalar: u32,
        val: u32,
        zero: u32,
        one: u32,
    ) -> Result<u32, String> {
        if scalar == self.uint {
            return Ok(val);
        }
        match m.ids.get(&scalar) {
            Some((op::TYPE_BOOL, _)) => Ok(self.emit(op::SELECT, self.uint, &[val, one, zero])),
            Some((op::TYPE_FLOAT, [16])) => {
                let f32_ty = self.find_type(m, op::TYPE_FLOAT, &[32]);
                let f32_val = self.emit(op::F_CONVERT, f32_ty, &[val]);
                Ok(self.emit(op::BITCAST, self.uint, &[f32_val]))
            }
            Some((op::TYPE_FLOAT, [32])) | Some((op::TYPE_INT, [32, 1])) => {
                Ok(self.emit(op::BITCAST, self.uint, &[val]))
            }
            Some((op::TYPE_INT, [8 | 16, _])) => Ok(self.emit(op::U_CONVERT, self.uint, &[val])),
            _ => Err(format!("unsupported export scalar type %{scalar}")),
        }
    }

    fn emit_stage_cell_store(
        &mut self,
        env: &CellStore,
        cell_ix: u32,
        in_bounds: Option<u32>,
        bits: u32,
    ) {
        if let Some(ok) = in_bounds {
            let call = self.id();
            let args = [env.void_ty, call, env.guard_fn, cell_ix, bits, ok];
            put(&mut self.body, op::FUNCTION_CALL, &args);
            self.guarded_calls += 1;
            return;
        }
        let pres_ix = self.emit(op::I_ADD, self.uint, &[cell_ix, env.presence_offset]);
        let data_ptr = self.emit(op::ACCESS_CHAIN, env.word, &[env.buffer, env.zero, cell_ix]);
        put(&mut self.body, op::STORE, &[data_ptr, bits]);
        let pres_ptr = self.emit(op::ACCESS_CHAIN, env.word, &[env.buffer, env.zero, pres_ix]);
        put(&mut self.body, op::STORE, &[pres_ptr, env.one]);
    }

    // Out-of-range cells never reach the shared buffer: both stores live in the taken arm.
    fn emit_guarded_store_fn(
        &mut self,
        env: &CellStore,
        fn_ty: u32,
        bool_ty: u32,
        out: &mut Vec<u32>,
    ) {
        let (cell, bits, ok) = (self.id(), self.id(), self.id());
        let (entry, then_blk, merge) = (self.id(), self.id(), self.id());
        put(out, op::FUNCTION, &[env.void_ty, env.guard_fn, 0, fn_ty]);
        put(out, op::FUNCTION_PARAMETER, &[self.uint, cell]);
        put(out, op::FUNCTION_PARAMETER, &[self.uint, bits]);
        put(out, op::FUNCTION_PARAMETER, &[bool_ty, ok]);
        put(out, op::LABEL, &[entry]);
        put(out, op::SELECTION_MERGE, &[merge, 0]);
        put(out, op::BRANCH_CONDITIONAL, &[ok, then_blk, merge]);
        put(out, op::LABEL, &[then_blk]);
        let data_ptr = self.id();
        put(out, op::ACCESS_CHAIN, &[env.word, data_ptr, env.buffer, env.zero, cell]);
        put(out, op::STORE, &[data_ptr, bits]);
        let pres_ix = self.id();
        put(out, op::I_ADD, &[self.uint, pres_ix, cell, env.presence_offset]);
        let pres_ptr = self.id();
        put(out, op::ACCESS_CHAIN, &[env.word, pres_ptr, env.buffer, env.zero, pres_ix]);
        put(out, op::STORE, &[pres_ptr, env.one]);
        put(out, op::BRANCH, &[merge]);
        put(out, op::LABEL, &[merge]);
        put(out, op::RETURN, &[]);
        put(out, op::FUNCTION_END, &[]);
    }

    fn pixel_row(&mut self, coord: u32, vec4: u32, float: u32) -> u32 {
        let pos = self.emit(op::LOAD, vec4, &[coord]);
        let [x, y] = [0, 1].map(|i| {
            let channel = self.emit(op::COMPOSITE_EXTRACT, float, &[pos, i]);
            self.emit(op::CONVERT_F_TO_U, self.uint, &[channel])
        });
        let width = self.constant(SIDE);
        let start = self.emit(op::I_MUL, self.uint, &[y, width]);
        self.emit(op::I_ADD, self.uint, &[start, x])
    }
}

fn entry_point_iface_start(a: &[u32]) -> usize {
    let mut i = 2;
    while let Some(&w) = a.get(i) {
        i += 1;
        if w.to_le_bytes().contains(&0) {
            break;
        }
    }
    i
}

fn is_preamble_or_annotation(code: u16) -> bool {
    matches!(
        code,
        op::SOURCE_CONTINUED
            | op::SOURCE
            | op::SOURCE_EXTENSION
            | op::NAME
            | op::MEMBER_NAME
            | op::STRING
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | op::CAPABILITY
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldShape {
    Scalar {
        scalar: u32,
    },
    Vector {
        scalar: u32,
        len: u32,
    },
    ScalarArray {
        scalar: u32,
        len: u32,
    },
    VectorArray {
        scalar: u32,
        elem_ty: u32,
        len: u32,
        elem_cols: u32,
    },
}

impl FieldShape {
    fn cols(self) -> u32 {
        match self {
            Self::Scalar { .. } => 1,
            Self::Vector { len, .. } | Self::ScalarArray { len, .. } => len,
            Self::VectorArray { len, elem_cols, .. } => len * elem_cols,
        }
    }

    fn scalar(self) -> u32 {
        match self {
            Self::Scalar { scalar }
            | Self::Vector { scalar, .. }
            | Self::ScalarArray { scalar, .. }
            | Self::VectorArray { scalar, .. } => scalar,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreAccess {
    WholeScalar,
    WholeVector {
        len: u32,
    },
    WholeScalarArray {
        len: u32,
    },
    WholeVectorArray {
        elem_ty: u32,
        len: u32,
        elem_cols: u32,
    },
    ConstCol {
        col: u32,
        count: u32,
    },
    DynCol {
        idx_id: u32,
        bound: u32,
        elem_stride: u32,
        sub_col: u32,
        count: u32,
    },
    ConstElemDynComp {
        elem_base: u32,
        idx_id: u32,
        bound: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedStore {
    slot: u32,
    row_id: Option<u32>,
    access: StoreAccess,
}

fn resolve_output_store(
    m: &Module<'_>,
    field_map: &BTreeMap<(u32, Option<u32>), u32>,
    shapes: &[FieldShape],
    mesh: bool,
    pointer: u32,
) -> Result<Option<ResolvedStore>, String> {
    if !m.ids.contains_key(&pointer) {
        return Ok(None);
    }
    let (var, path) = m.resolve_chain(pointer);
    let (slot, row_id, col_path): (u32, Option<u32>, &[u32]) =
        if let Some(&slot) = field_map.get(&(var, None)) {
            if mesh {
                let (&row, rest) = path.split_first().ok_or("mesh output lacking index")?;
                (slot, Some(row), rest)
            } else {
                (slot, None, &path)
            }
        } else if mesh {
            if path.len() < 2 {
                return Ok(None);
            }
            let Ok(member) = m.const_u32(path[1]) else {
                return Ok(None);
            };
            let Some(&slot) = field_map.get(&(var, Some(member))) else {
                return Ok(None);
            };
            (slot, Some(path[0]), &path[2..])
        } else {
            let Some(&member_id) = path.first() else {
                return Ok(None);
            };
            let Ok(member) = m.const_u32(member_id) else {
                return Ok(None);
            };
            let Some(&slot) = field_map.get(&(var, Some(member))) else {
                return Ok(None);
            };
            (slot, None, &path[1..])
        };
    let shape = shapes[slot as usize];
    let access = match (shape, col_path) {
        (FieldShape::Scalar { .. }, []) => StoreAccess::WholeScalar,
        (FieldShape::Vector { len, .. }, []) => StoreAccess::WholeVector { len },
        (FieldShape::Vector { len, .. }, [idx]) => match m.const_u32(*idx) {
            Ok(c) if c < len => StoreAccess::ConstCol { col: c, count: 1 },
            Ok(c) => return Err(format!("output vector column {c} out of range 0..{len}")),
            Err(_) => StoreAccess::DynCol {
                idx_id: *idx,
                bound: len,
                elem_stride: 1,
                sub_col: 0,
                count: 1,
            },
        },
        (FieldShape::ScalarArray { len, .. }, []) => StoreAccess::WholeScalarArray { len },
        (FieldShape::ScalarArray { len, .. }, [idx]) => match m.const_u32(*idx) {
            Ok(c) if c < len => StoreAccess::ConstCol { col: c, count: 1 },
            Ok(c) => return Err(format!("output array index {c} out of range 0..{len}")),
            Err(_) => StoreAccess::DynCol {
                idx_id: *idx,
                bound: len,
                elem_stride: 1,
                sub_col: 0,
                count: 1,
            },
        },
        (
            FieldShape::VectorArray {
                elem_ty,
                len,
                elem_cols,
                ..
            },
            [],
        ) => StoreAccess::WholeVectorArray {
            elem_ty,
            len,
            elem_cols,
        },
        (FieldShape::VectorArray { len, elem_cols, .. }, [idx]) => match m.const_u32(*idx) {
            Ok(e) if e < len => StoreAccess::ConstCol {
                col: e * elem_cols,
                count: elem_cols,
            },
            Ok(e) => return Err(format!("output array index {e} out of range 0..{len}")),
            Err(_) => StoreAccess::DynCol {
                idx_id: *idx,
                bound: len,
                elem_stride: elem_cols,
                sub_col: 0,
                count: elem_cols,
            },
        },
        (FieldShape::VectorArray { len, elem_cols, .. }, [idx, c_idx]) => {
            match (m.const_u32(*idx), m.const_u32(*c_idx)) {
                (Ok(e), Ok(c)) if e < len && c < elem_cols => StoreAccess::ConstCol {
                    col: e * elem_cols + c,
                    count: 1,
                },
                (Ok(e), Ok(c)) => {
                    return Err(format!(
                        "output array element ({e},{c}) out of range ({len},{elem_cols})"
                    ));
                }
                (Err(_), Ok(c)) if c < elem_cols => StoreAccess::DynCol {
                    idx_id: *idx,
                    bound: len,
                    elem_stride: elem_cols,
                    sub_col: c,
                    count: 1,
                },
                (Err(_), Ok(c)) => {
                    return Err(format!("output vector component {c} out of range 0..{elem_cols}"));
                }
                (Ok(e), Err(_)) if e < len => StoreAccess::ConstElemDynComp {
                    elem_base: e * elem_cols,
                    idx_id: *c_idx,
                    bound: elem_cols,
                },
                (Ok(e), Err(_)) => {
                    return Err(format!("output array index {e} out of range 0..{len}"));
                }
                (Err(_), Err(_)) => return Err("double-dynamic nested output array store".into()),
            }
        }
        _ => return Err("nested output array".into()),
    };
    Ok(Some(ResolvedStore {
        slot,
        row_id,
        access,
    }))
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RasterSource {
    FragCoord,
    BuiltIn(u32),
    Location(u32, u8),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Input {
    field: RasterSource,
    path: Vec<u32>,
    interpolation: u32,
    components: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportField {
    pub slot: u32,
    pub name: String,
    pub builtin: Option<u32>,
    pub location: Option<u32>,
    pub component: u8,
    pub per_primitive: bool,
    pub is_varying: bool,
    pub rows: u32,
    pub cols: u32,
    pub base_cell: u32,
    pub is_float: bool,
    pub is_pack2_f16: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshMetaLayout {
    pub word_offset: usize,
    pub max_vertices: u32,
    pub max_primitives: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageTapSummary {
    pub varying_words_written: usize,
    pub varying_rows_written: usize,
    pub position_rows_written: usize,
    pub prim_indices_rows_written: usize,
    pub prim_indices_nonzero_rows: usize,
    pub cull_rows_written: usize,
    pub cull_false_rows: usize,
    pub cull_true_rows: usize,
    pub mesh_outputs: Option<(u32, u32)>,
    pub total_words_written: usize,
}

impl StageTapSummary {
    pub fn has_varying_exports(&self) -> bool {
        self.varying_words_written > 0
    }

    pub fn format_short(&self) -> String {
        let counts = match self.mesh_outputs {
            Some((v, p)) => format!("mesh_outputs=({v}v,{p}p)"),
            None => "mesh_outputs=none".into(),
        };
        format!(
            "varying_words={} varying_rows={} pos_rows={} prim_idx={}(nz={}) cull={}(keep={},culled={}) {}",
            self.varying_words_written,
            self.varying_rows_written,
            self.position_rows_written,
            self.prim_indices_rows_written,
            self.prim_indices_nonzero_rows,
            self.cull_rows_written,
            self.cull_false_rows,
            self.cull_true_rows,
            counts
        )
    }
}

pub fn builtin_name(id: u32) -> &'static str {
    match id {
        builtin::POSITION => "Position",
        builtin::CLIP_DISTANCE => "ClipDistance",
        builtin::CULL_DISTANCE => "CullDistance",
        builtin::PRIMITIVE_ID => "PrimitiveId",
        builtin::LAYER => "Layer",
        builtin::VIEWPORT_INDEX => "ViewportIndex",
        BUILTIN_PRIMITIVE_POINT_INDICES_EXT => "PrimitivePointIndicesEXT",
        builtin::PRIMITIVE_LINE_INDICES_EXT => "PrimitiveLineIndicesEXT",
        builtin::PRIMITIVE_TRIANGLE_INDICES_EXT => "PrimitiveTriangleIndicesEXT",
        builtin::CULL_PRIMITIVE_EXT => "CullPrimitiveEXT",
        _ => "BuiltIn",
    }
}

fn is_prim_indices_builtin(id: u32) -> bool {
    matches!(
        id,
        BUILTIN_PRIMITIVE_POINT_INDICES_EXT
            | builtin::PRIMITIVE_LINE_INDICES_EXT
            | builtin::PRIMITIVE_TRIANGLE_INDICES_EXT
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub bytes: usize,
    pub active_bytes: usize,
    pub rows: u32,
    pub total_cells: usize,
    pub presence_word_offset: usize,
    pub mesh_meta: Option<MeshMetaLayout>,
    pub fields: Vec<ExportField>,
    pub cell_float_mask: Vec<bool>,
    pub cell_pack2_f16_mask: Vec<bool>,
    inputs: BTreeMap<Input, u32>,
}

impl Layout {
    pub fn is_stage_tap(&self) -> bool {
        !self.fields.is_empty()
    }

    pub fn has_varying_fields(&self) -> bool {
        self.fields
            .iter()
            .any(|f| f.is_varying && f.rows > 0 && f.cols > 0)
    }

    pub fn active_words(&self) -> usize {
        self.active_bytes / 4
    }

    pub fn cell_index(&self, field: &ExportField, row: u32, col: u32) -> Option<usize> {
        (row < field.rows && col < field.cols)
            .then(|| field.base_cell as usize + row as usize * field.cols as usize + col as usize)
    }

    pub fn data_byte_offset(&self, field: &ExportField, row: u32, col: u32) -> Option<usize> {
        self.cell_index(field, row, col).map(|c| c * 4)
    }

    pub fn presence_byte_offset(&self, field: &ExportField, row: u32, col: u32) -> Option<usize> {
        self.cell_index(field, row, col)
            .map(|c| (self.presence_word_offset + c) * 4)
    }

    pub fn mesh_counts_byte_offset(&self) -> Option<usize> {
        self.mesh_meta.map(|m| m.word_offset * 4)
    }

    pub fn baseline(&self) -> Vec<u8> {
        if self.bytes == 0 {
            return Vec::new();
        }
        if self.is_stage_tap() {
            let mut buf = vec![0u8; self.bytes];
            let clear = CLEAR.to_le_bytes();
            for c in 0..self.total_cells {
                buf[c * 4..c * 4 + 4].copy_from_slice(&clear);
            }
            buf
        } else {
            CLEAR.to_le_bytes().repeat(self.bytes / 4)
        }
    }

    pub fn float_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.bytes / 4];
        if self.is_stage_tap() {
            mask[..self.cell_float_mask.len()].copy_from_slice(&self.cell_float_mask);
        }
        mask
    }

    #[cfg(test)]
    pub fn stage_tap_for_test(
        rows: u32,
        fields: Vec<ExportField>,
        cell_float_mask: Vec<bool>,
        mesh_counts: Option<(u32, u32)>,
    ) -> Self {
        let total_cells = cell_float_mask.len();
        let mesh_meta = mesh_counts.map(|(max_vertices, max_primitives)| MeshMetaLayout {
            word_offset: 2 * total_cells,
            max_vertices,
            max_primitives,
        });
        let active_words = 2 * total_cells + if mesh_meta.is_some() { 3 } else { 0 };
        let active_bytes = active_words * 4;
        let bytes = active_bytes.next_multiple_of(32);
        Self {
            bytes,
            active_bytes,
            rows,
            total_cells,
            presence_word_offset: total_cells,
            mesh_meta,
            fields,
            cell_float_mask,
            cell_pack2_f16_mask: vec![false; total_cells],
            inputs: BTreeMap::new(),
        }
    }

    pub fn mark_pack2_f16_from_stage_io(
        &mut self,
        s: &SpirvShader,
        io: &vesuvite_shader::native::StageIo,
    ) {
        if !self.is_stage_tap() {
            return;
        }
        let outputs = match io {
            vesuvite_shader::native::StageIo::Vs { outputs, .. } => outputs.as_slice(),
            vesuvite_shader::native::StageIo::Ms(ms) => ms.outputs.as_slice(),
            _ => return,
        };
        let primitive_base = s
            .output_semantics
            .iter()
            .filter(|x| x.kind == 0)
            .map(|x| x.row + 1)
            .max()
            .unwrap_or(0);
        let mut pack2_locs = std::collections::BTreeSet::new();
        for o in outputs {
            if !(o.fp16 && o.pack2) {
                continue;
            }
            let per_prim = o.param & 0x80 != 0;
            let row = u32::from(o.row);
            let sems = if per_prim {
                &s.prim_output_semantics
            } else {
                &s.output_semantics
            };
            let mut matched = false;
            for x in sems {
                if x.kind == 0 && x.var_id != 0 && x.row == row {
                    pack2_locs.insert((x.location, per_prim));
                    matched = true;
                }
            }
            if !matched {
                let loc = if per_prim { primitive_base + row } else { row };
                pack2_locs.insert((loc, per_prim));
            }
        }
        if pack2_locs.is_empty() {
            return;
        }
        if self.cell_pack2_f16_mask.len() < self.total_cells {
            self.cell_pack2_f16_mask.resize(self.total_cells, false);
        }
        for field in &mut self.fields {
            if field.is_varying
                && field
                    .location
                    .is_some_and(|loc| pack2_locs.contains(&(loc, field.per_primitive)))
            {
                field.is_pack2_f16 = true;
                let start = field.base_cell as usize;
                let end = start
                    .saturating_add(field.rows as usize * field.cols as usize)
                    .min(self.cell_pack2_f16_mask.len());
                for c in start..end {
                    if self.cell_float_mask.get(c).copied().unwrap_or(false) {
                        self.cell_pack2_f16_mask[c] = true;
                    }
                }
            }
        }
    }

    pub fn all_vertex_rows_written(&self, observed: &[u8]) -> bool {
        if !self.is_stage_tap() || self.rows == 0 || observed.len() < self.active_bytes {
            return false;
        }
        (0..self.rows).all(|row| {
            self.fields.iter().any(|f| {
                f.is_varying
                    && row < f.rows
                    && (0..f.cols).any(|col| {
                        self.presence_byte_offset(f, row, col).is_some_and(|off| {
                            u32::from_le_bytes(observed[off..off + 4].try_into().unwrap()) == 1
                        })
                    })
            })
        })
    }
}

struct StageTapPlan {
    layout: Layout,
    field_map: BTreeMap<(u32, Option<u32>), u32>,
    shapes: Vec<FieldShape>,
}

fn field_type_and_rows(
    m: &Module<'_>,
    key: (u32, Option<u32>),
    mesh: bool,
) -> Result<(u32, u32), String> {
    let raw_ty = m.pointee(key.0, storage::OUTPUT)?;
    let (inner_ty, rows) = if mesh {
        m.array_elem_and_len(raw_ty)?
    } else {
        (raw_ty, VERTICES)
    };
    let field_ty = match key.1 {
        None => inner_ty,
        Some(member) => {
            let members = m
                .structs
                .get(&inner_ty)
                .ok_or_else(|| format!("expected struct type %{inner_ty}"))?;
            *members
                .get(member as usize)
                .ok_or_else(|| format!("struct %{inner_ty} missing member {member}"))?
        }
    };
    Ok((field_ty, rows))
}

fn plan_stage_tap(s: &SpirvShader) -> Result<StageTapPlan, String> {
    plan_stage_tap_with(s, false)?.ok_or_else(|| "no vertex exports".into())
}

fn plan_stage_tap_with(s: &SpirvShader, playtest: bool) -> Result<Option<StageTapPlan>, String> {
    let mesh = s.stage == HwStage::Ms;
    if s.stage == HwStage::Ps {
        return Err("plan_stage_tap called on pixel stage".into());
    }
    let m = Module::parse(&s.spirv);
    let rows = s
        .mesh_info
        .map_or(VERTICES, |mi| mi.max_vertices.max(mi.max_primitives));
    let stored_targets = m.stored_output_targets(&s.spirv, mesh);
    let mut field_map: BTreeMap<(u32, Option<u32>), u32> = BTreeMap::new();
    let mut fields: Vec<ExportField> = Vec::new();
    let mut shapes: Vec<FieldShape> = Vec::new();
    let mut next_cell = 0u32;

    let mut push_field = |key: (u32, Option<u32>),
                          name: String,
                          bi: Option<u32>,
                          location: Option<u32>,
                          component: u8,
                          per_primitive: bool,
                          is_varying: bool|
     -> Result<(), String> {
        if field_map.contains_key(&key) {
            return Ok(());
        }
        let (field_ty, field_rows) = match field_type_and_rows(&m, key, mesh) {
            Ok(v) => v,
            Err(_) if playtest => return Ok(()),
            Err(e) => return Err(e),
        };
        let shape = match m.field_shape(field_ty) {
            Ok(sh) => sh,
            Err(_) if playtest => return Ok(()),
            Err(e) => return Err(e),
        };
        let cols = shape.cols();
        let slot = fields.len() as u32;
        field_map.insert(key, slot);
        shapes.push(shape);
        fields.push(ExportField {
            slot,
            name,
            builtin: bi,
            location,
            component,
            per_primitive,
            is_varying,
            rows: field_rows,
            cols,
            base_cell: next_cell,
            is_float: is_varying && (m.is_f32(shape.scalar()) || m.is_f16(shape.scalar())),
            is_pack2_f16: false,
        });
        next_cell = next_cell
            .checked_add(
                field_rows
                    .checked_mul(cols)
                    .ok_or("stage tap cell count overflow")?,
            )
            .ok_or("stage tap cell offset overflow")?;
        Ok(())
    };

    for (_, x) in emitted_semantics(&s.output_semantics).chain(emitted_semantics(&s.prim_output_semantics)) {
        let bi = m.var_builtins.get(&x.var_id).copied();
        if mesh
            && (x.kind == 30
                || bi == Some(builtin::CULL_PRIMITIVE_EXT)
                || bi.is_some_and(is_prim_indices_builtin))
        {
            continue;
        }
        let name = bi.map_or_else(
            || format!("{}{}", x.name, x.index),
            |b| builtin_name(b).to_string(),
        );
        push_field(
            (x.var_id, None),
            name,
            bi,
            (x.kind == 0).then_some(x.location),
            x.component,
            x.per_primitive,
            true,
        )?;
    }

    for (bi, per_prim) in [
        (builtin::POSITION, false),
        (builtin::CLIP_DISTANCE, false),
        (builtin::CULL_DISTANCE, false),
        (builtin::LAYER, mesh),
        (builtin::VIEWPORT_INDEX, mesh),
        (builtin::PRIMITIVE_ID, mesh),
    ] {
        let candidate = m
            .output_builtin_var(bi)
            .map(|v| (v, None))
            .or_else(|| m.output_struct_builtin(mesh, bi).map(|(v, mem)| (v, Some(mem))));
        if let Some(key) = candidate
            && stored_targets.contains(&key)
        {
            push_field(
                key,
                builtin_name(bi).to_string(),
                Some(bi),
                None,
                0,
                per_prim,
                true,
            )?;
        }
    }

    if mesh {
        for bi in [
            BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
            builtin::PRIMITIVE_LINE_INDICES_EXT,
            builtin::PRIMITIVE_TRIANGLE_INDICES_EXT,
            builtin::CULL_PRIMITIVE_EXT,
        ] {
            let candidate = m
                .output_builtin_var(bi)
                .map(|v| (v, None))
                .or_else(|| m.output_struct_builtin(true, bi).map(|(v, mem)| (v, Some(mem))));
            if let Some(key) = candidate {
                push_field(
                    key,
                    builtin_name(bi).to_string(),
                    Some(bi),
                    None,
                    0,
                    true,
                    false,
                )?;
            }
        }
    }

    if fields.is_empty() {
        if playtest {
            return Ok(None);
        }
        return Err("no vertex exports".into());
    }

    let total_cells = next_cell as usize;
    let mut cell_touched: BTreeMap<usize, bool> = BTreeMap::new();
    let mut varying_stores = 0usize;
    for (code, a) in instructions(&s.spirv) {
        if code != op::STORE || a.len() < 2 {
            continue;
        }
        let resolved = match resolve_output_store(&m, &field_map, &shapes, mesh, a[0]) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(_) if playtest => continue,
            Err(e) => return Err(e),
        };
        let field = &fields[resolved.slot as usize];
        let shape = shapes[resolved.slot as usize];
        let is_f32 = field.is_varying && (m.is_f32(shape.scalar()) || m.is_f16(shape.scalar()));
        if field.is_varying {
            varying_stores += 1;
        }
        let row_range = match resolved.row_id {
            Some(row_id) => match m.const_u32(row_id) {
                Ok(r) if r < field.rows => r..r + 1,
                Ok(_) => 0..0,
                Err(_) => 0..field.rows,
            },
            None => 0..field.rows,
        };
        let mark_cell = |touched: &mut BTreeMap<usize, bool>, row: u32, col: u32| {
            let idx = field.base_cell as usize + row as usize * field.cols as usize + col as usize;
            *touched.entry(idx).or_insert(true) &= is_f32;
        };
        for row in row_range {
            match resolved.access {
                StoreAccess::WholeScalar => mark_cell(&mut cell_touched, row, 0),
                StoreAccess::WholeVector { len } | StoreAccess::WholeScalarArray { len } => {
                    for col in 0..len {
                        mark_cell(&mut cell_touched, row, col);
                    }
                }
                StoreAccess::WholeVectorArray { len, elem_cols, .. } => {
                    for col in 0..len * elem_cols {
                        mark_cell(&mut cell_touched, row, col);
                    }
                }
                StoreAccess::ConstCol { col, count } => {
                    for c in col..col + count {
                        mark_cell(&mut cell_touched, row, c);
                    }
                }
                StoreAccess::DynCol {
                    bound,
                    elem_stride,
                    sub_col,
                    count,
                    ..
                } => {
                    for e in 0..bound {
                        let base = e * elem_stride + sub_col;
                        for c in base..base + count {
                            mark_cell(&mut cell_touched, row, c);
                        }
                    }
                }
                StoreAccess::ConstElemDynComp {
                    elem_base, bound, ..
                } => {
                    for c in elem_base..elem_base + bound {
                        mark_cell(&mut cell_touched, row, c);
                    }
                }
            }
        }
    }

    if varying_stores == 0 && !playtest {
        return Err("no captured varying stores".into());
    }
    if varying_stores == 0 && total_cells == 0 && !mesh {
        return Ok(None);
    }

    let mut cell_float_mask = vec![false; total_cells];
    for (idx, is_float) in cell_touched {
        cell_float_mask[idx] = is_float;
    }

    let presence_word_offset = total_cells;
    let mesh_meta = if mesh {
        let mi = s.mesh_info.ok_or("mesh shader missing mesh_info")?;
        Some(MeshMetaLayout {
            word_offset: 2 * total_cells,
            max_vertices: mi.max_vertices,
            max_primitives: mi.max_primitives,
        })
    } else {
        None
    };
    let active_words = 2 * total_cells + if mesh { 3 } else { 0 };
    let active_bytes = active_words * 4;
    let bytes = active_bytes.next_multiple_of(32);

    Ok(Some(StageTapPlan {
        layout: Layout {
            bytes,
            active_bytes,
            rows,
            total_cells,
            presence_word_offset,
            mesh_meta,
            fields,
            cell_float_mask,
            cell_pack2_f16_mask: vec![false; total_cells],
            inputs: BTreeMap::new(),
        },
        field_map,
        shapes,
    }))
}

pub fn plan(s: &SpirvShader) -> Result<Layout, String> {
    Ok(plan_stage_tap(s)?.layout)
}

fn comp_name(c: u32) -> &'static str {
    match c {
        0 => "x",
        1 => "y",
        2 => "z",
        3 => "w",
        _ => "c",
    }
}

fn format_field_loc(field: &ExportField) -> String {
    field
        .location
        .map_or(String::new(), |l| format!("(loc={l},comp={})", field.component))
}

pub fn parse_stage_tap(
    layout: &Layout,
    baseline: &[u8],
    observed: &[u8],
) -> Result<StageTapSummary, String> {
    if baseline.len() != layout.bytes
        || observed.len() != layout.bytes
        || layout.bytes % 4 != 0
        || layout.active_bytes % 4 != 0
        || layout.active_bytes > layout.bytes
        || layout.presence_word_offset + layout.total_cells > layout.active_words()
    {
        return Err(format!(
            "stage tap size mismatch: base={} obs={} layout={} active={}",
            baseline.len(),
            observed.len(),
            layout.bytes,
            layout.active_bytes
        ));
    }
    let word = |buf: &[u8], at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
    let mut sum = StageTapSummary::default();
    for field in &layout.fields {
        for row in 0..field.rows {
            let mut row_written = 0usize;
            let mut nonzero = false;
            for col in 0..field.cols {
                let data_off = layout
                    .data_byte_offset(field, row, col)
                    .ok_or_else(|| format!("field {} row {row} col {col} out of range", field.name))?;
                let pres_off = layout
                    .presence_byte_offset(field, row, col)
                    .ok_or_else(|| format!("field {} row {row} col {col} missing presence", field.name))?;
                if data_off + 4 > layout.active_bytes || pres_off + 4 > layout.active_bytes {
                    return Err(format!(
                        "field {} row {row} col {col} exceeds active tap bytes",
                        field.name
                    ));
                }
                let pres = word(observed, pres_off);
                let obs = word(observed, data_off);
                let base_val = word(baseline, data_off);
                match pres {
                    0 => {
                        if obs != base_val {
                            return Err(format!(
                                "corrupt unwritten cell {}{}[row={row}].{}{col}: presence=0 but data={obs:#010x} (baseline={base_val:#010x})",
                                field.name,
                                format_field_loc(field),
                                comp_name(col)
                            ));
                        }
                    }
                    1 => {
                        sum.total_words_written += 1;
                        row_written += 1;
                        if obs != 0 {
                            nonzero = true;
                        }
                    }
                    other => {
                        return Err(format!(
                            "corrupt write-presence flag {other:#010x} at {}{}[row={row}].{}{col}",
                            field.name,
                            format_field_loc(field),
                            comp_name(col)
                        ));
                    }
                }
            }
            if row_written == 0 {
                continue;
            }
            if field.is_varying {
                sum.varying_words_written += row_written;
                sum.varying_rows_written += 1;
            }
            match field.builtin {
                Some(builtin::POSITION) => sum.position_rows_written += 1,
                Some(bi) if is_prim_indices_builtin(bi) => {
                    sum.prim_indices_rows_written += 1;
                    if nonzero {
                        sum.prim_indices_nonzero_rows += 1;
                    }
                }
                Some(builtin::CULL_PRIMITIVE_EXT) => {
                    sum.cull_rows_written += 1;
                    let off = layout.data_byte_offset(field, row, 0).unwrap();
                    match word(observed, off) {
                        0 => sum.cull_false_rows += 1,
                        1 => sum.cull_true_rows += 1,
                        v => {
                            return Err(format!(
                                "invalid CullPrimitiveEXT tap value {v:#010x} at row {row}"
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(meta) = layout.mesh_meta {
        let off = meta.word_offset * 4;
        if off + 12 > layout.active_bytes {
            return Err("mesh_meta exceeds active tap bytes".into());
        }
        let vc = word(observed, off);
        let pc = word(observed, off + 4);
        let called = word(observed, off + 8);
        match called {
            0 => {
                if vc != 0 || pc != 0 {
                    return Err(format!(
                        "corrupt SetMeshOutputsEXT metadata: called=0 with counts=({vc},{pc})"
                    ));
                }
                if sum.total_words_written > 0 {
                    return Err(format!(
                        "mesh shader wrote {} export word(s) without calling SetMeshOutputsEXT",
                        sum.total_words_written
                    ));
                }
            }
            1 => {
                if vc > meta.max_vertices {
                    return Err(format!(
                        "SetMeshOutputsEXT vertex_count {vc} exceeds max_vertices {}",
                        meta.max_vertices
                    ));
                }
                if pc > meta.max_primitives {
                    return Err(format!(
                        "SetMeshOutputsEXT primitive_count {pc} exceeds max_primitives {}",
                        meta.max_primitives
                    ));
                }
                sum.mesh_outputs = Some((vc, pc));
            }
            other => {
                return Err(format!("corrupt SetMeshOutputsEXT called_marker {other:#010x}"));
            }
        }
    }
    Ok(sum)
}

pub fn describe_stage_tap_diff(
    layout: &Layout,
    rtx: &[u8],
    radv64: &[u8],
    radv32: &[u8],
) -> String {
    if rtx.len() != layout.bytes || radv64.len() != layout.bytes || radv32.len() != layout.bytes {
        return format!(
            "tap length mismatch rtx={} radv64={} radv32={} layout={}",
            rtx.len(),
            radv64.len(),
            radv32.len(),
            layout.bytes
        );
    }
    let word = |buf: &[u8], at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
    let mut out = Vec::new();
    for field in &layout.fields {
        let loc = format_field_loc(field);
        for row in 0..field.rows {
            for col in 0..field.cols {
                let pres_off = layout.presence_byte_offset(field, row, col).unwrap();
                let pa = word(rtx, pres_off);
                let pb = word(radv64, pres_off);
                let pc = word(radv32, pres_off);
                if pa != pb || pa != pc {
                    out.push(format!(
                        "{}{loc}[row={row}].{}{col}.written={pa}/{pb}/{pc}",
                        field.name,
                        comp_name(col)
                    ));
                    if out.len() == 8 {
                        return out.join(" ");
                    }
                }
            }
        }
    }
    if let Some(meta) = layout.mesh_meta {
        let off = meta.word_offset * 4;
        for (i, label) in [(0, "vertex_count"), (1, "primitive_count"), (2, "called_marker")] {
            let at = off + i * 4;
            let a = word(rtx, at);
            let b = word(radv64, at);
            let c = word(radv32, at);
            if a != b || a != c {
                out.push(format!("SetMeshOutputsEXT.{label}={a:08x}/{b:08x}/{c:08x}"));
                if out.len() == 8 {
                    return out.join(" ");
                }
            }
        }
    }
    for field in &layout.fields {
        let loc = format_field_loc(field);
        for row in 0..field.rows {
            for col in 0..field.cols {
                let off = layout.data_byte_offset(field, row, col).unwrap();
                let a = word(rtx, off);
                let b = word(radv64, off);
                let c = word(radv32, off);
                if a != b || a != c {
                    out.push(format!(
                        "{}{loc}[row={row}].{}{col}={a:08x}/{b:08x}/{c:08x}",
                        field.name,
                        comp_name(col)
                    ));
                    if out.len() == 8 {
                        return out.join(" ");
                    }
                }
            }
        }
    }
    out.join(" ")
}

pub fn describe_stage_tap_pair_diff(layout: &Layout, first: &[u8], repeat: &[u8]) -> String {
    if first.len() != layout.bytes || repeat.len() != layout.bytes {
        return format!(
            "tap length mismatch first={} repeat={} layout={}",
            first.len(),
            repeat.len(),
            layout.bytes
        );
    }
    let word = |buf: &[u8], at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
    let mut out = Vec::new();
    for field in &layout.fields {
        let loc = format_field_loc(field);
        for row in 0..field.rows {
            for col in 0..field.cols {
                let pres_off = layout.presence_byte_offset(field, row, col).unwrap();
                let pa = word(first, pres_off);
                let pb = word(repeat, pres_off);
                if pa != pb {
                    out.push(format!(
                        "{}{loc}[row={row}].{}{col}.written={pa}->{pb}",
                        field.name,
                        comp_name(col)
                    ));
                    if out.len() == 8 {
                        return out.join(" ");
                    }
                }
            }
        }
    }
    if let Some(meta) = layout.mesh_meta {
        let off = meta.word_offset * 4;
        for (i, label) in [(0, "vertex_count"), (1, "primitive_count"), (2, "called_marker")] {
            let at = off + i * 4;
            let a = word(first, at);
            let b = word(repeat, at);
            if a != b {
                out.push(format!("SetMeshOutputsEXT.{label}={a:08x}->{b:08x}"));
                if out.len() == 8 {
                    return out.join(" ");
                }
            }
        }
    }
    for field in &layout.fields {
        let loc = format_field_loc(field);
        for row in 0..field.rows {
            for col in 0..field.cols {
                let off = layout.data_byte_offset(field, row, col).unwrap();
                let a = word(first, off);
                let b = word(repeat, off);
                if a != b {
                    out.push(format!(
                        "{}{loc}[row={row}].{}{col}={a:08x}->{b:08x}",
                        field.name,
                        comp_name(col)
                    ));
                    if out.len() == 8 {
                        return out.join(" ");
                    }
                }
            }
        }
    }
    out.join(" ")
}

fn mirror_pixel(s: &mut SpirvShader) -> Result<Layout, String> {
    let m = Module::parse(&s.spirv);
    let (ids, builtins) = (&m.ids, &m.builtins);
    let mut fields: BTreeMap<(u32, Option<u32>), u32> = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    for (i, x) in emitted_semantics(&s.input_semantics) {
        fields.insert((x.var_id, None), i as u32);
    }
    // Subgroup lane IDs and masks describe execution, not rasterizer inputs.
    for bi in [
        builtin::FRAG_COORD,
        builtin::BARY_COORD_KHR,
        builtin::BARY_COORD_NO_PERSP_KHR,
        builtin::FRONT_FACING,
        builtin::SAMPLE_ID,
        builtin::SAMPLE_POSITION,
        builtin::SAMPLE_MASK,
        builtin::PRIMITIVE_ID,
        builtin::LAYER,
        builtin::VIEWPORT_INDEX,
    ] {
        if let Some(&var) = builtins.get(&bi)
            && m.pointee(var, storage::INPUT).is_ok()
        {
            fields.insert((var, None), s.input_semantics.len() as u32 + bi);
        }
    }
    let rows = SIDE * SIDE;
    let mut t = Tap {
        bound: s.spirv[3],
        globals: vec![],
        body: vec![],
        uint: 0,
        constants: BTreeMap::new(),
        created_types: BTreeMap::new(),
        guarded_calls: 0,
    };
    let uint = t.find_type(&m, op::TYPE_INT, &[32, 0]);
    t.uint = uint;
    let (array, block, ptr, word, buffer) = (t.id(), t.id(), t.id(), t.id(), t.id());
    let mut decorations = Vec::new();
    for args in [
        &[array, dec::ARRAY_STRIDE, 4][..],
        &[block, dec::BLOCK],
        &[buffer, dec::DESCRIPTOR_SET, 3],
        &[buffer, dec::BINDING, 0],
    ] {
        put(&mut decorations, op::DECORATE, args);
    }
    put(&mut decorations, op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
    put(&mut t.globals, op::TYPE_RUNTIME_ARRAY, &[array, uint]);
    put(&mut t.globals, op::TYPE_STRUCT, &[block, array]);
    put(&mut t.globals, op::TYPE_POINTER, &[ptr, storage::STORAGE_BUFFER, block]);
    put(&mut t.globals, op::TYPE_POINTER, &[word, storage::STORAGE_BUFFER, uint]);
    put(&mut t.globals, op::VARIABLE, &[ptr, buffer, storage::STORAGE_BUFFER]);
    let mut extra = vec![buffer];
    let float = t.find_type(&m, op::TYPE_FLOAT, &[32]);
    let (coord, vec4) = if let Some(&var) = builtins.get(&builtin::FRAG_COORD) {
        extra.push(var);
        (var, m.pointee(var, storage::INPUT)?)
    } else {
        let ty = t.find_type(&m, op::TYPE_VECTOR, &[float, 4]);
        let (p, var) = (t.id(), t.id());
        put(&mut decorations, op::DECORATE, &[var, dec::BUILTIN, builtin::FRAG_COORD]);
        put(&mut t.globals, op::TYPE_POINTER, &[p, storage::INPUT, ty]);
        put(&mut t.globals, op::VARIABLE, &[p, var, storage::INPUT]);
        extra.push(var);
        (var, ty)
    };
    let zero = t.constant(0);
    let one = t.constant(1);
    let stride = t.constant(8);
    let mut preamble = s.spirv[..5].to_vec();
    let mut inside = false;
    for (code, a) in instructions(&s.spirv) {
        if code == op::FUNCTION {
            if !decorations.is_empty() {
                preamble.append(&mut decorations);
            }
            inside = true;
        }
        if !inside {
            if !decorations.is_empty() && !is_preamble_or_annotation(code) {
                preamble.append(&mut decorations);
            }
            if code == op::ENTRY_POINT {
                let iface = &a[entry_point_iface_start(a)..];
                let mut merged = a.to_vec();
                for &id in &extra {
                    if !iface.contains(&id) {
                        merged.push(id);
                    }
                }
                put(&mut preamble, code, &merged);
            } else {
                put(&mut preamble, code, a);
            }
            continue;
        }
        put(&mut t.body, code, a);
        let (pointer, interpolation) = match code {
            op::LOAD => (a[2], 0),
            op::EXT_INST
                if matches!(
                    a[3],
                    glsl_op::INTERPOLATE_AT_CENTROID | glsl_op::INTERPOLATE_AT_SAMPLE
                ) =>
            {
                (a[4], a[3])
            }
            _ => continue,
        };
        if !ids.contains_key(&pointer) {
            continue;
        }
        let (var, path) = m.resolve_chain(pointer);
        let Some(&field) = fields.get(&(var, None)) else {
            continue;
        };
        let raster = match field.checked_sub(s.input_semantics.len() as u32) {
            Some(builtin::FRAG_COORD) => RasterSource::FragCoord,
            Some(id) => RasterSource::BuiltIn(id),
            None => {
                let x = &s.input_semantics[field as usize];
                RasterSource::Location(x.location, x.component)
            }
        };
        let path: Vec<u32> = path
            .iter()
            .map(|&id| m.const_u32(id))
            .collect::<Result<_, _>>()?;
        let ty = m.pointee(pointer, storage::INPUT)?;
        // A whole-array load (v2 PerVertexKHR) taps each element exactly like a per-element access chain.
        let elements: Vec<(Vec<u32>, Vec<u32>, u32)> = match ids.get(&ty) {
            Some((op::TYPE_ARRAY, _)) => {
                let (elem, len) = m.array_elem_and_len(ty)?;
                (0..len)
                    .map(|k| ([&path[..], &[k]].concat(), vec![k], elem))
                    .collect()
            }
            _ => vec![(path, vec![], ty)],
        };
        let row = t.pixel_row(coord, vec4, float);
        let base = t.emit(op::I_MUL, uint, &[row, stride]);
        for (path, prefix, ty) in elements {
            let (scalar, count) = m.components(ty);
            if count > 4 {
                return Err("capture column overflow".into());
            }
            let input = Input {
                field: raster.clone(),
                path,
                interpolation,
                components: count,
            };
            let next = inputs.len() as u32;
            let slot = *inputs.entry(input).or_insert(next);
            for i in 0..count {
                let indices = if count == 1 {
                    prefix.clone()
                } else {
                    [&prefix[..], &[i]].concat()
                };
                let v = if indices.is_empty() {
                    a[1]
                } else {
                    t.emit(op::COMPOSITE_EXTRACT, scalar, &[&[a[1]][..], &indices].concat())
                };
                let bits = t.scalar_to_bits(&m, scalar, v, zero, one)?;
                let offset = t.constant(slot * rows * 8 + i);
                let ix = t.emit(op::I_ADD, uint, &[base, offset]);
                let dest = t.emit(op::ACCESS_CHAIN, word, &[buffer, zero, ix]);
                put(&mut t.body, op::STORE, &[dest, bits]);
            }
            // The fifth word records how many channels were actually read, including clear-valued ones.
            let offset = t.constant(slot * rows * 8 + 4);
            let ix = t.emit(op::I_ADD, uint, &[base, offset]);
            let dest = t.emit(op::ACCESS_CHAIN, word, &[buffer, zero, ix]);
            let width = t.constant(count);
            put(&mut t.body, op::STORE, &[dest, width]);
        }
    }
    if inputs.is_empty() {
        return Ok(Layout {
            bytes: 0,
            active_bytes: 0,
            rows,
            total_cells: 0,
            presence_word_offset: 0,
            mesh_meta: None,
            fields: Vec::new(),
            cell_float_mask: Vec::new(),
            cell_pack2_f16_mask: Vec::new(),
            inputs,
        });
    }
    preamble[3] = t.bound;
    preamble.extend(t.globals);
    preamble.extend(t.body);
    s.spirv = preamble;
    spirv_val_strict(s.spirv_bytes())?;
    let bytes = rows as usize * inputs.len() * 32;
    Ok(Layout {
        bytes,
        active_bytes: bytes,
        rows,
        total_cells: 0,
        presence_word_offset: 0,
        mesh_meta: None,
        fields: Vec::new(),
        cell_float_mask: Vec::new(),
        cell_pack2_f16_mask: Vec::new(),
        inputs,
    })
}

// Capture raster inputs at their original loads and vertex/mesh exports before clipping.
pub fn mirror(s: &mut SpirvShader) -> Result<Layout, String> {
    mirror_with(s, false)
}

#[allow(dead_code)]
pub fn mirror_playtest(s: &mut SpirvShader) -> Result<Layout, String> {
    mirror_with(s, true)
}

pub fn mirror_playtest_with_io(
    s: &mut SpirvShader,
    io: &vesuvite_shader::native::StageIo,
) -> Result<Layout, String> {
    let mut layout = mirror_with(s, true)?;
    layout.mark_pack2_f16_from_stage_io(s, io);
    Ok(layout)
}

fn mirror_with(s: &mut SpirvShader, playtest: bool) -> Result<Layout, String> {
    if s.stage == HwStage::Ps {
        return mirror_pixel(s);
    }
    let mesh = s.stage == HwStage::Ms;
    let Some(plan) = plan_stage_tap_with(s, playtest)? else {
        return Ok(Layout {
            bytes: 0,
            active_bytes: 0,
            rows: s
                .mesh_info
                .map_or(VERTICES, |mi| mi.max_vertices.max(mi.max_primitives)),
            total_cells: 0,
            presence_word_offset: 0,
            mesh_meta: None,
            fields: Vec::new(),
            cell_float_mask: Vec::new(),
            cell_pack2_f16_mask: Vec::new(),
            inputs: BTreeMap::new(),
        });
    };
    let m = Module::parse(&s.spirv);
    let mut t = Tap {
        bound: s.spirv[3],
        globals: vec![],
        body: vec![],
        uint: 0,
        constants: BTreeMap::new(),
        created_types: BTreeMap::new(),
        guarded_calls: 0,
    };
    let uint = t.find_type(&m, op::TYPE_INT, &[32, 0]);
    t.uint = uint;
    let bool_ty = t.find_type(&m, op::TYPE_BOOL, &[]);
    let (array, block, ptr, word, buffer) = (t.id(), t.id(), t.id(), t.id(), t.id());
    let mut decorations = Vec::new();
    for args in [
        &[array, dec::ARRAY_STRIDE, 4][..],
        &[block, dec::BLOCK],
        &[buffer, dec::DESCRIPTOR_SET, 3],
        &[buffer, dec::BINDING, 0],
    ] {
        put(&mut decorations, op::DECORATE, args);
    }
    put(&mut decorations, op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);
    put(&mut t.globals, op::TYPE_RUNTIME_ARRAY, &[array, uint]);
    put(&mut t.globals, op::TYPE_STRUCT, &[block, array]);
    put(&mut t.globals, op::TYPE_POINTER, &[ptr, storage::STORAGE_BUFFER, block]);
    put(&mut t.globals, op::TYPE_POINTER, &[word, storage::STORAGE_BUFFER, uint]);
    put(&mut t.globals, op::VARIABLE, &[ptr, buffer, storage::STORAGE_BUFFER]);
    let mut extra = vec![buffer];

    let vertex_index = if mesh {
        None
    } else if let Some(var) = m.input_builtin_var(builtin::VERTEX_INDEX) {
        extra.push(var);
        Some((var, m.pointee(var, storage::INPUT)?))
    } else {
        let (p, var) = (t.id(), t.id());
        put(&mut decorations, op::DECORATE, &[var, dec::BUILTIN, builtin::VERTEX_INDEX]);
        put(&mut t.globals, op::TYPE_POINTER, &[p, storage::INPUT, uint]);
        put(&mut t.globals, op::VARIABLE, &[p, var, storage::INPUT]);
        extra.push(var);
        Some((var, uint))
    };

    let has_set_mesh = mesh
        && instructions(&s.spirv).any(|(c, a)| c == op::SET_MESH_OUTPUTS_EXT && a.len() == 2);
    let local_inv_index = if !has_set_mesh {
        None
    } else if let Some(var) = m.input_builtin_var(builtin::LOCAL_INVOCATION_INDEX) {
        extra.push(var);
        Some((var, m.pointee(var, storage::INPUT)?))
    } else {
        let (p, var) = (t.id(), t.id());
        put(
            &mut decorations,
            op::DECORATE,
            &[var, dec::BUILTIN, builtin::LOCAL_INVOCATION_INDEX],
        );
        put(&mut t.globals, op::TYPE_POINTER, &[p, storage::INPUT, uint]);
        put(&mut t.globals, op::VARIABLE, &[p, var, storage::INPUT]);
        extra.push(var);
        Some((var, uint))
    };

    let zero = t.constant(0);
    let one = t.constant(1);
    let presence_off_const = t.constant(plan.layout.presence_word_offset as u32);
    let mut helper = Vec::new();
    let mesh_outputs_helper = if has_set_mesh {
        let void_ty = t.find_type(&m, op::TYPE_VOID, &[]);
        let fn_ty = t.find_type(&m, op::TYPE_FUNCTION, &[void_ty, uint, uint]);
        let (lid_var, lid_ty) = local_inv_index.unwrap();
        let meta_base = plan
            .layout
            .mesh_meta
            .map(|mm| mm.word_offset as u32)
            .ok_or("mesh_meta missing for SetMeshOutputsEXT")?;
        let meta_c = [
            t.constant(meta_base),
            t.constant(meta_base + 1),
            t.constant(meta_base + 2),
        ];
        let fn_id = t.id();
        let p_vc = t.id();
        let p_pc = t.id();
        let entry_blk = t.id();
        let then_blk = t.id();
        let cont_blk = t.id();
        put(&mut helper, op::FUNCTION, &[void_ty, fn_id, 0, fn_ty]);
        put(&mut helper, op::FUNCTION_PARAMETER, &[uint, p_vc]);
        put(&mut helper, op::FUNCTION_PARAMETER, &[uint, p_pc]);
        put(&mut helper, op::LABEL, &[entry_blk]);
        let lid_raw = t.id();
        put(&mut helper, op::LOAD, &[lid_ty, lid_raw, lid_var]);
        let lid_u32 = if lid_ty == uint {
            lid_raw
        } else {
            let cast = t.id();
            put(&mut helper, op::BITCAST, &[uint, cast, lid_raw]);
            cast
        };
        let is_zero = t.id();
        put(&mut helper, op::I_EQUAL, &[bool_ty, is_zero, lid_u32, zero]);
        put(&mut helper, op::SELECTION_MERGE, &[cont_blk, 0]);
        put(&mut helper, op::BRANCH_CONDITIONAL, &[is_zero, then_blk, cont_blk]);
        put(&mut helper, op::LABEL, &[then_blk]);
        for (ix, val) in [(meta_c[0], p_vc), (meta_c[1], p_pc), (meta_c[2], one)] {
            let dest = t.id();
            put(&mut helper, op::ACCESS_CHAIN, &[word, dest, buffer, zero, ix]);
            put(&mut helper, op::STORE, &[dest, val]);
        }
        put(&mut helper, op::BRANCH, &[cont_blk]);
        put(&mut helper, op::LABEL, &[cont_blk]);
        put(&mut helper, op::RETURN, &[]);
        put(&mut helper, op::FUNCTION_END, &[]);
        Some((void_ty, fn_id))
    } else {
        None
    };
    let guard_void = t.find_type(&m, op::TYPE_VOID, &[]);
    let guard_fn_ty = t.find_type(&m, op::TYPE_FUNCTION, &[guard_void, uint, uint, bool_ty]);
    let store_env = CellStore {
        buffer,
        word,
        zero,
        one,
        presence_offset: presence_off_const,
        void_ty: guard_void,
        guard_fn: t.id(),
    };
    let mut preamble = s.spirv[..5].to_vec();
    let mut inside = false;

    for (code, a) in instructions(&s.spirv) {
        if code == op::FUNCTION {
            if !decorations.is_empty() {
                preamble.append(&mut decorations);
            }
            inside = true;
        }
        if !inside {
            if !decorations.is_empty() && !is_preamble_or_annotation(code) {
                preamble.append(&mut decorations);
            }
            if code == op::ENTRY_POINT {
                let iface = &a[entry_point_iface_start(a)..];
                let mut merged = a.to_vec();
                for &id in &extra {
                    if !iface.contains(&id) {
                        merged.push(id);
                    }
                }
                put(&mut preamble, code, &merged);
            } else {
                put(&mut preamble, code, a);
            }
            continue;
        }
        put(&mut t.body, code, a);
        if mesh && code == op::SET_MESH_OUTPUTS_EXT && a.len() == 2 {
            // Keep caller CFG intact by calling a private invocation-0 guarded helper function.
            let (void_ty, fn_id) = mesh_outputs_helper.expect("mesh outputs helper");
            let vc = t.index_as_u32(&m, a[0])?;
            let pc = t.index_as_u32(&m, a[1])?;
            let call_res = t.id();
            put(&mut t.body, op::FUNCTION_CALL, &[void_ty, call_res, fn_id, vc, pc]);
            continue;
        }
        if code != op::STORE || a.len() < 2 {
            continue;
        }
        let resolved = match resolve_output_store(&m, &plan.field_map, &plan.shapes, mesh, a[0]) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(_) if playtest => continue,
            Err(e) => return Err(e),
        };
        let field = &plan.layout.fields[resolved.slot as usize];
        let shape = plan.shapes[resolved.slot as usize];
        let scalar = shape.scalar();
        let val_id = a[1];

        let (row_u32, row_ok) = if let Some(row_id) = resolved.row_id {
            let r = t.index_as_u32(&m, row_id)?;
            match m.const_u32(row_id) {
                Ok(c) if c < field.rows => (r, None),
                _ => {
                    let rows_c = t.constant(field.rows);
                    let ok = t.emit(op::U_LESS_THAN, bool_ty, &[r, rows_c]);
                    (r, Some(ok))
                }
            }
        } else {
            let (vi_var, vi_ty) = vertex_index.unwrap();
            let v = t.emit(op::LOAD, vi_ty, &[vi_var]);
            let v = if vi_ty == uint {
                v
            } else {
                t.emit(op::BITCAST, uint, &[v])
            };
            let rows_c = t.constant(field.rows);
            let ok = t.emit(op::U_LESS_THAN, bool_ty, &[v, rows_c]);
            (v, Some(ok))
        };

        let cols_c = t.constant(field.cols);
        let row_off = if field.cols == 1 {
            row_u32
        } else {
            t.emit(op::I_MUL, uint, &[row_u32, cols_c])
        };

        let combine_bounds = |t: &mut Tap, a: Option<u32>, b: Option<u32>| match (a, b) {
            (Some(x), Some(y)) => Some(t.emit(op::LOGICAL_AND, bool_ty, &[x, y])),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };

        match resolved.access {
            StoreAccess::WholeScalar => {
                let bits = t.scalar_to_bits(&m, scalar, val_id, zero, one)?;
                let base_c = t.constant(field.base_cell);
                let cell_ix = t.emit(op::I_ADD, uint, &[row_off, base_c]);
                t.emit_stage_cell_store(&store_env, cell_ix, row_ok, bits);
            }
            StoreAccess::WholeVector { len } | StoreAccess::WholeScalarArray { len } => {
                for i in 0..len {
                    let elem = t.emit(op::COMPOSITE_EXTRACT, scalar, &[val_id, i]);
                    let bits = t.scalar_to_bits(&m, scalar, elem, zero, one)?;
                    let base_c = t.constant(field.base_cell + i);
                    let cell_ix = t.emit(op::I_ADD, uint, &[row_off, base_c]);
                    t.emit_stage_cell_store(&store_env, cell_ix, row_ok, bits);
                }
            }
            StoreAccess::WholeVectorArray {
                elem_ty,
                len,
                elem_cols,
            } => {
                for e in 0..len {
                    let vec_val = t.emit(op::COMPOSITE_EXTRACT, elem_ty, &[val_id, e]);
                    for c in 0..elem_cols {
                        let elem = t.emit(op::COMPOSITE_EXTRACT, scalar, &[vec_val, c]);
                        let bits = t.scalar_to_bits(&m, scalar, elem, zero, one)?;
                        let base_c = t.constant(field.base_cell + e * elem_cols + c);
                        let cell_ix = t.emit(op::I_ADD, uint, &[row_off, base_c]);
                        t.emit_stage_cell_store(&store_env, cell_ix, row_ok, bits);
                    }
                }
            }
            StoreAccess::ConstCol { col, count } => {
                for i in 0..count {
                    let elem = if count == 1 {
                        val_id
                    } else {
                        t.emit(op::COMPOSITE_EXTRACT, scalar, &[val_id, i])
                    };
                    let bits = t.scalar_to_bits(&m, scalar, elem, zero, one)?;
                    let base_c = t.constant(field.base_cell + col + i);
                    let cell_ix = t.emit(op::I_ADD, uint, &[row_off, base_c]);
                    t.emit_stage_cell_store(&store_env, cell_ix, row_ok, bits);
                }
            }
            StoreAccess::DynCol {
                idx_id,
                bound,
                elem_stride,
                sub_col,
                count,
            } => {
                let idx_u32 = t.index_as_u32(&m, idx_id)?;
                let bound_c = t.constant(bound);
                let col_ok = t.emit(op::U_LESS_THAN, bool_ty, &[idx_u32, bound_c]);
                let in_bounds = combine_bounds(&mut t, row_ok, Some(col_ok));
                let scaled = if elem_stride == 1 {
                    idx_u32
                } else {
                    let stride_c = t.constant(elem_stride);
                    t.emit(op::I_MUL, uint, &[idx_u32, stride_c])
                };
                let row_plus_dyn = t.emit(op::I_ADD, uint, &[row_off, scaled]);
                for i in 0..count {
                    let elem = if count == 1 {
                        val_id
                    } else {
                        t.emit(op::COMPOSITE_EXTRACT, scalar, &[val_id, i])
                    };
                    let bits = t.scalar_to_bits(&m, scalar, elem, zero, one)?;
                    let off_c = t.constant(field.base_cell + sub_col + i);
                    let cell_ix = t.emit(op::I_ADD, uint, &[row_plus_dyn, off_c]);
                    t.emit_stage_cell_store(&store_env, cell_ix, in_bounds, bits);
                }
            }
            StoreAccess::ConstElemDynComp {
                elem_base,
                idx_id,
                bound,
            } => {
                let idx_u32 = t.index_as_u32(&m, idx_id)?;
                let bound_c = t.constant(bound);
                let col_ok = t.emit(op::U_LESS_THAN, bool_ty, &[idx_u32, bound_c]);
                let in_bounds = combine_bounds(&mut t, row_ok, Some(col_ok));
                let row_plus_dyn = t.emit(op::I_ADD, uint, &[row_off, idx_u32]);
                let off_c = t.constant(field.base_cell + elem_base);
                let cell_ix = t.emit(op::I_ADD, uint, &[row_plus_dyn, off_c]);
                let bits = t.scalar_to_bits(&m, scalar, val_id, zero, one)?;
                t.emit_stage_cell_store(&store_env, cell_ix, in_bounds, bits);
            }
        }
    }

    if t.guarded_calls > 0 {
        t.emit_guarded_store_fn(&store_env, guard_fn_ty, bool_ty, &mut helper);
    }
    preamble[3] = t.bound;
    preamble.extend(t.globals);
    preamble.extend(helper);
    preamble.extend(t.body);
    s.spirv = preamble;
    spirv_val_strict(s.spirv_bytes())?;
    Ok(plan.layout)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VsInputScalar {
    Float32,
    Uint32,
    Sint32,
    Float16,
    Uint16,
    Sint16,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsInputAttr {
    pub location: u32,
    pub component: u32,
    pub cols: u32,
    pub scalar: VsInputScalar,
}

pub fn reflect_vs_inputs(words: &[u32]) -> Result<Vec<VsInputAttr>, String> {
    if words.len() < 5 {
        return Err("truncated SPIR-V header while reflecting VS inputs".into());
    }
    let m = Module::parse(words);
    let mut locations: BTreeMap<u32, u32> = BTreeMap::new();
    let mut components: BTreeMap<u32, u32> = BTreeMap::new();
    let mut entry_iface = std::collections::BTreeSet::new();
    for (code, a) in instructions(words) {
        match code {
            op::DECORATE if a.len() >= 3 && a[1] == dec::LOCATION => {
                locations.insert(a[0], a[2]);
            }
            op::DECORATE if a.len() >= 3 && a[1] == dec::COMPONENT => {
                components.insert(a[0], a[2]);
            }
            op::ENTRY_POINT => {
                for &id in &a[entry_point_iface_start(a)..] {
                    entry_iface.insert(id);
                }
            }
            _ => {}
        }
    }
    let decode_scalar = |scalar: u32| -> Result<VsInputScalar, String> {
        match m.ids.get(&scalar) {
            Some((op::TYPE_FLOAT, [32])) => Ok(VsInputScalar::Float32),
            Some((op::TYPE_FLOAT, [16])) => Ok(VsInputScalar::Float16),
            Some((op::TYPE_INT, [32, 0])) | Some((op::TYPE_INT, [8, 0])) => {
                Ok(VsInputScalar::Uint32)
            }
            Some((op::TYPE_INT, [32, 1])) | Some((op::TYPE_INT, [8, 1])) => {
                Ok(VsInputScalar::Sint32)
            }
            Some((op::TYPE_INT, [16, 0])) => Ok(VsInputScalar::Uint16),
            Some((op::TYPE_INT, [16, 1])) => Ok(VsInputScalar::Sint16),
            _ => Err(format!("unsupported VS input scalar type %{scalar}")),
        }
    };
    let mut out = Vec::new();
    for &var in &m.input_vars {
        if m.var_builtins.contains_key(&var) {
            continue;
        }
        if !entry_iface.is_empty() && !entry_iface.contains(&var) {
            continue;
        }
        let Some(&loc) = locations.get(&var) else {
            continue;
        };
        let comp = components.get(&var).copied().unwrap_or(0);
        let ty = m.pointee(var, storage::INPUT)?;
        match m.ids.get(&ty) {
            Some((op::TYPE_ARRAY, _)) => {
                let (elem, len) = m.array_elem_and_len(ty)?;
                let (scalar_ty, cols) = m.components(elem);
                let scalar = decode_scalar(scalar_ty)?;
                for i in 0..len {
                    out.push(VsInputAttr {
                        location: loc + i,
                        component: comp,
                        cols,
                        scalar,
                    });
                }
            }
            _ => {
                let (scalar_ty, cols) = m.components(ty);
                let scalar = decode_scalar(scalar_ty)?;
                out.push(VsInputAttr {
                    location: loc,
                    component: comp,
                    cols,
                    scalar,
                });
            }
        }
    }
    out.sort_by_key(|a| (a.location, a.component));
    Ok(out)
}

pub fn reflect_ps_input_vars(words: &[u32]) -> BTreeMap<(u32, u32), u32> {
    if words.len() < 5 {
        return BTreeMap::new();
    }
    let m = Module::parse(words);
    let mut locations: BTreeMap<u32, u32> = BTreeMap::new();
    let mut components: BTreeMap<u32, u32> = BTreeMap::new();
    for (code, a) in instructions(words) {
        if code == op::DECORATE && a.len() >= 3 {
            if a[1] == dec::LOCATION {
                locations.insert(a[0], a[2]);
            } else if a[1] == dec::COMPONENT {
                components.insert(a[0], a[2]);
            }
        }
    }
    let mut out = BTreeMap::new();
    for &var in &m.input_vars {
        if m.var_builtins.contains_key(&var) {
            continue;
        }
        if let Some(&loc) = locations.get(&var) {
            let comp = components.get(&var).copied().unwrap_or(0);
            out.insert((loc, comp), var);
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerHeapUsage {
    None,
    NonCompareOnly,
    CompareOnly,
    Mixed,
}

impl SamplerHeapUsage {
    pub fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, x) | (x, Self::None) => x,
            (Self::NonCompareOnly, Self::NonCompareOnly) => Self::NonCompareOnly,
            (Self::CompareOnly, Self::CompareOnly) => Self::CompareOnly,
            _ => Self::Mixed,
        }
    }
}

const OP_PTR_ACCESS_CHAIN: u16 = 67;
const DREF_OPS: [u16; 10] = [
    op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
    op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
    op::IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD,
    op::IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD,
    op::IMAGE_DREF_GATHER,
    307,
    308,
    311,
    312,
    315,
];
const NON_DREF_SAMPLE_OPS: [u16; 11] = [
    op::IMAGE_SAMPLE_IMPLICIT_LOD,
    op::IMAGE_SAMPLE_EXPLICIT_LOD,
    op::IMAGE_SAMPLE_PROJ_IMPLICIT_LOD,
    op::IMAGE_SAMPLE_PROJ_EXPLICIT_LOD,
    op::IMAGE_GATHER,
    op::IMAGE_QUERY_LOD,
    305,
    306,
    309,
    310,
    314,
];

pub fn sampler_heap_usage(words: &[u32]) -> Result<SamplerHeapUsage, String> {
    let bind_sampler_heap = vesuvite_shader::emit_spirv::BIND_SAMPLER_HEAP;
    if words.len() < 5 {
        return Err("truncated SPIR-V header while inspecting sampler heap usage".into());
    }
    let var_bindings = crate::corpus_diff::reflect_vars(words);
    let has_heap = var_bindings
        .values()
        .any(|&(sb, _)| sb == (0, bind_sampler_heap));
    if !has_heap {
        return Ok(SamplerHeapUsage::None);
    }
    let mut defs: BTreeMap<u32, (u16, &[u32])> = BTreeMap::new();
    let mut param_of: BTreeMap<u32, (u32, usize)> = BTreeMap::new();
    let mut call_args: BTreeMap<u32, Vec<&[u32]>> = BTreeMap::new();
    let mut dref_sis: Vec<u32> = Vec::new();
    let mut non_dref_sis: Vec<u32> = Vec::new();
    let mut cur_func: Option<u32> = None;
    let mut param_idx = 0usize;
    for (opc, args) in instructions(words) {
        match opc {
            op::FUNCTION if args.len() >= 2 => {
                cur_func = Some(args[1]);
                param_idx = 0;
            }
            op::FUNCTION_END => {
                cur_func = None;
            }
            op::FUNCTION_PARAMETER if args.len() >= 2 => {
                defs.insert(args[1], (opc, args));
                if let Some(f) = cur_func {
                    param_of.insert(args[1], (f, param_idx));
                    param_idx += 1;
                }
            }
            op::FUNCTION_CALL if args.len() >= 3 => {
                call_args.entry(args[2]).or_default().push(&args[3..]);
            }
            op::SAMPLED_IMAGE
            | op::LOAD
            | op::ACCESS_CHAIN
            | op::IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | op::COPY_OBJECT
            | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | op::SELECT
            | op::PHI
            | op::VARIABLE
                if args.len() >= 2 =>
            {
                defs.insert(args[1], (opc, args));
            }
            _ => {}
        }
        if DREF_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            dref_sis.push(si);
        } else if NON_DREF_SAMPLE_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            non_dref_sis.push(si);
        }
    }
    let touches_heap = |roots: &[u32]| -> bool {
        for &si in roots {
            let mut stack = vec![si];
            let mut visited = std::collections::BTreeSet::new();
            while let Some(id) = stack.pop() {
                if !visited.insert(id) {
                    continue;
                }
                match defs.get(&id).copied() {
                    Some((op::SAMPLED_IMAGE, [_, _, _img, samp])) => stack.push(*samp),
                    Some((op::LOAD, [_, _, ptr, ..])) => stack.push(*ptr),
                    Some((
                        op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN,
                        [_, _, base, ..],
                    )) => stack.push(*base),
                    Some((op::COPY_OBJECT, [_, _, src]))
                    | Some((op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => {
                        stack.push(*src)
                    }
                    Some((op::SELECT, [_, _, _cond, a, b])) => {
                        stack.push(*a);
                        stack.push(*b);
                    }
                    Some((op::PHI, args)) => {
                        for k in (2..args.len()).step_by(2) {
                            stack.push(args[k]);
                        }
                    }
                    Some((op::FUNCTION_PARAMETER, _)) => {
                        if let Some(&(func, pidx)) = param_of.get(&id)
                            && let Some(calls) = call_args.get(&func)
                        {
                            for args in calls {
                                if let Some(&arg) = args.get(pidx) {
                                    stack.push(arg);
                                }
                            }
                        }
                    }
                    Some((op::VARIABLE, _)) => {
                        if matches!(var_bindings.get(&id), Some(&((0, b), _)) if b == bind_sampler_heap)
                        {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    };
    let dref = touches_heap(&dref_sis);
    let non_dref = touches_heap(&non_dref_sis);
    Ok(match (dref, non_dref) {
        (true, true) => SamplerHeapUsage::Mixed,
        (true, false) => SamplerHeapUsage::CompareOnly,
        (false, _) => SamplerHeapUsage::NonCompareOnly,
    })
}

/// Rewrites `OpImage*Dref*` references whose sampler comes from `(0, BIND_SAMPLER_HEAP)` to read a cloned sampler array at `(3, 1)` bound to compare-enabled samplers.
pub fn split_dref_sampler_heap(words: &[u32]) -> Result<Vec<u32>, String> {
    let bind_sampler_heap = vesuvite_shader::emit_spirv::BIND_SAMPLER_HEAP;
    if words.len() < 5 {
        return Err("truncated SPIR-V header in split_dref_sampler_heap".into());
    }
    let var_bindings = crate::corpus_diff::reflect_vars(words);
    let heap_vars: std::collections::BTreeSet<u32> = var_bindings
        .iter()
        .filter(|&(_, &(sb, _))| sb == (0, bind_sampler_heap))
        .map(|(&id, _)| id)
        .collect();
    if heap_vars.is_empty() {
        return Ok(words.to_vec());
    }
    let mut defs: BTreeMap<u32, (u16, &[u32])> = BTreeMap::new();
    let mut dref_sis: Vec<u32> = Vec::new();
    let mut non_uniform_ids: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    for (opc, args) in instructions(words) {
        if opc == op::DECORATE && args.len() >= 2 && args[1] == dec::NON_UNIFORM {
            non_uniform_ids.insert(args[0]);
        }
        match opc {
            op::SAMPLED_IMAGE
            | op::LOAD
            | op::ACCESS_CHAIN
            | op::IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | op::COPY_OBJECT
            | op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | op::SELECT
            | op::PHI
            | op::VARIABLE
            | op::FUNCTION_PARAMETER
                if args.len() >= 2 =>
            {
                defs.insert(args[1], (opc, args));
            }
            _ => {}
        }
        if DREF_OPS.contains(&opc)
            && let Some(&si) = args.get(2)
        {
            dref_sis.push(si);
        }
    }
    let mut reachable: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut stack = dref_sis.clone();
    while let Some(id) = stack.pop() {
        if !reachable.insert(id) {
            continue;
        }
        match defs.get(&id).copied() {
            Some((op::SAMPLED_IMAGE, [_, _, _img, samp])) => stack.push(*samp),
            Some((op::LOAD, [_, _, ptr, ..])) => stack.push(*ptr),
            Some((
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN,
                [_, _, base, ..],
            )) => stack.push(*base),
            Some((op::COPY_OBJECT, [_, _, src]))
            | Some((op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => stack.push(*src),
            Some((op::SELECT, [_, _, _cond, a, b])) => {
                stack.push(*a);
                stack.push(*b);
            }
            Some((op::PHI, args)) => {
                for k in (2..args.len()).step_by(2) {
                    stack.push(args[k]);
                }
            }
            Some((op::FUNCTION_PARAMETER, _)) => {
                return Err(format!(
                    "dref sampler passed via function parameter %{id} cannot be split"
                ));
            }
            _ => {}
        }
    }
    let mut reaches_heap: std::collections::BTreeSet<u32> = heap_vars
        .iter()
        .copied()
        .filter(|id| reachable.contains(id))
        .collect();
    if reaches_heap.is_empty() {
        return Ok(words.to_vec());
    }
    loop {
        let mut changed = false;
        for &id in &reachable {
            if reaches_heap.contains(&id) {
                continue;
            }
            let hit = match defs.get(&id).copied() {
                Some((op::SAMPLED_IMAGE, [_, _, _img, samp])) => reaches_heap.contains(samp),
                Some((op::LOAD, [_, _, ptr, ..])) => reaches_heap.contains(ptr),
                Some((
                    op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | OP_PTR_ACCESS_CHAIN,
                    [_, _, base, ..],
                )) => reaches_heap.contains(base),
                Some((op::COPY_OBJECT, [_, _, src]))
                | Some((op::GROUP_NON_UNIFORM_QUAD_BROADCAST, [_, _, _, src, _])) => {
                    reaches_heap.contains(src)
                }
                Some((op::SELECT, [_, _, _cond, a, b])) => {
                    reaches_heap.contains(a) || reaches_heap.contains(b)
                }
                Some((op::PHI, args)) => (2..args.len())
                    .step_by(2)
                    .any(|k| reaches_heap.contains(&args[k])),
                _ => false,
            };
            if hit {
                reaches_heap.insert(id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut next_id = words[3];
    let mut clone_id: BTreeMap<u32, u32> = BTreeMap::new();
    let mut new_decs: Vec<u32> = Vec::new();
    let mut new_globals: Vec<u32> = Vec::new();
    let mut extra_iface: Vec<u32> = Vec::new();
    let mut cloned_var_by_ptr_ty: BTreeMap<u32, u32> = BTreeMap::new();
    for &orig in &reaches_heap {
        if heap_vars.contains(&orig) {
            let Some(&(op::VARIABLE, args)) = defs.get(&orig) else {
                return Err(format!("missing OpVariable definition for %{orig}"));
            };
            let ptr_ty = args[0];
            let storage_cls = args[2];
            let new_var = *cloned_var_by_ptr_ty.entry(ptr_ty).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                put(&mut new_decs, op::DECORATE, &[id, dec::DESCRIPTOR_SET, 3]);
                put(&mut new_decs, op::DECORATE, &[id, dec::BINDING, 1]);
                put(&mut new_globals, op::VARIABLE, &[ptr_ty, id, storage_cls]);
                extra_iface.push(id);
                id
            });
            clone_id.insert(orig, new_var);
        } else {
            let id = next_id;
            next_id += 1;
            if non_uniform_ids.contains(&orig) {
                put(&mut new_decs, op::DECORATE, &[id, dec::NON_UNIFORM]);
            }
            clone_id.insert(orig, id);
        }
    }
    let mut out = words[..5].to_vec();
    out[3] = next_id;
    let mut decs_emitted = false;
    let mut globals_emitted = false;
    for (code, a) in instructions(words) {
        if !decs_emitted && !is_preamble_or_annotation(code) {
            out.extend_from_slice(&new_decs);
            decs_emitted = true;
        }
        if code == op::FUNCTION && !globals_emitted {
            if !decs_emitted {
                out.extend_from_slice(&new_decs);
                decs_emitted = true;
            }
            out.extend_from_slice(&new_globals);
            globals_emitted = true;
        }
        if code == op::ENTRY_POINT {
            let iface = &a[entry_point_iface_start(a)..];
            let mut merged = a.to_vec();
            for &id in &extra_iface {
                if !iface.contains(&id) {
                    merged.push(id);
                }
            }
            put(&mut out, code, &merged);
            continue;
        }
        if DREF_OPS.contains(&code)
            && let Some(&si) = a.get(2)
            && let Some(&new_si) = clone_id.get(&si)
        {
            let mut patched = a.to_vec();
            patched[2] = new_si;
            put(&mut out, code, &patched);
            continue;
        }
        put(&mut out, code, a);
        if a.len() >= 2
            && !heap_vars.contains(&a[1])
            && let Some(&cloned_res) = clone_id.get(&a[1])
        {
            let mut cloned = a.to_vec();
            cloned[1] = cloned_res;
            let subst = |slot: &mut u32| {
                if let Some(&c) = clone_id.get(slot) {
                    *slot = c;
                }
            };
            match code {
                op::SAMPLED_IMAGE if cloned.len() >= 4 => subst(&mut cloned[3]),
                op::LOAD
                | op::ACCESS_CHAIN
                | op::IN_BOUNDS_ACCESS_CHAIN
                | OP_PTR_ACCESS_CHAIN
                | op::COPY_OBJECT
                    if cloned.len() >= 3 =>
                {
                    subst(&mut cloned[2]);
                }
                op::GROUP_NON_UNIFORM_QUAD_BROADCAST if cloned.len() >= 4 => {
                    subst(&mut cloned[3]);
                }
                op::SELECT if cloned.len() >= 5 => {
                    subst(&mut cloned[3]);
                    subst(&mut cloned[4]);
                }
                op::PHI => {
                    for k in (2..cloned.len()).step_by(2) {
                        subst(&mut cloned[k]);
                    }
                }
                _ => {}
            }
            put(&mut out, code, &cloned);
        }
    }
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    spirv_val_strict(&bytes)?;
    Ok(out)
}

#[cfg(test)]
pub fn test_vertex() -> SpirvShader {
    use crate::asm::*;
    let mut a = Asm::new();
    a.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
    a.push2(exp(EXP_POS0, [1; 4], 15, true, false));
    a.push2(exp(EXP_PARAM0, [1; 4], 15, false, false));
    crate::oracle::translate_container(
        "test_vertex",
        &crate::container::vs_container(&a.finish(), true),
        32,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    fn location_zero(words: &[u32], class: u32) -> u32 {
        let m = Module::parse(words);
        instructions(words)
            .find_map(|(code, a)| {
                (code == op::DECORATE
                    && a[1..] == [dec::LOCATION, 0]
                    && m.pointee(a[0], class).is_ok())
                .then(|| a[0])
            })
            .unwrap()
    }

    #[test]
    fn companion_uses_vertex_and_mesh_pointees_and_only_fragment_xy() {
        let mut s = test_vertex();
        let semantic = s.output_semantics.iter_mut().find(|x| x.kind == 0).unwrap();
        semantic.comp = 9;
        let source = companion_source(&s).unwrap();
        assert!(source.contains("flat in uvec4"));
        assert_eq!(source.matches("gl_FragCoord").count(), 1);
        assert!(source.contains("floatBitsToUint(gl_FragCoord.xy)"));
        assert!(mirror(&mut s).unwrap().bytes > 0);

        s.stage = HwStage::Ms;
        s.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 3,
        });
        s.spirv = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
layout(location=0) out vec3 value[];
void main(){ SetMeshOutputsEXT(3,1); value[0]=vec3(1.); }
"#,
        )
        .unwrap();
        s.output_semantics.retain(|x| x.kind == 0);
        let x = &mut s.output_semantics[0];
        x.var_id = location_zero(&s.spirv, storage::OUTPUT);
        x.location = 0;
        x.comp = 2;
        let ps = companion(&s, &s).unwrap();
        assert_eq!(
            Module::parse(&ps)
                .varying(location_zero(&ps, storage::INPUT), true)
                .unwrap(),
            ("float", 3)
        );
        let layout = mirror(&mut s).unwrap();
        assert_eq!(layout.total_cells, 3 * 3);
        assert_eq!(layout.presence_word_offset, 9);
        assert_eq!(
            layout.mesh_meta,
            Some(MeshMetaLayout {
                word_offset: 18,
                max_vertices: 3,
                max_primitives: 1,
            })
        );
        assert_eq!(layout.active_bytes, (18 + 3) * 4);
        assert_eq!(layout.bytes, ((21 + 1) * 4usize).next_multiple_of(32));
        assert_eq!(
            crate::oracle::count_spv_op(s.spirv_bytes(), op::ATOMIC_STORE),
            0
        );
        assert!(crate::oracle::count_spv_op(s.spirv_bytes(), op::BRANCH_CONDITIONAL) >= 1);
    }

    #[test]
    fn pixel_without_raster_loads_has_no_input_region() {
        let mut s = test_vertex();
        s.stage = HwStage::Ps;
        s.spirv = compile(
            "frag",
            "#version 460\nlayout(location=0) out vec4 color; void main(){color=vec4(1.);}",
        )
        .unwrap();
        let before = s.spirv.clone();
        assert_eq!(mirror(&mut s).unwrap().bytes, 0);
        assert_eq!(s.spirv, before);
    }

    #[test]
    fn fullscreen_vertex_and_input_tap_use_actual_fragment_loads() {
        let mut s = test_vertex();
        s.stage = HwStage::Ps;
        s.spirv = compile(
            "frag",
            r#"#version 460
layout(location=0) in vec2 uv;
layout(location=1) out vec2 color;
void main(){ color=uv; }
"#,
        )
        .unwrap();
        let mut x = s
            .output_semantics
            .into_iter()
            .find(|x| x.kind == 0)
            .unwrap();
        x.var_id = location_zero(&s.spirv, storage::INPUT);
        x.location = 0;
        x.comp = 4;
        s.input_semantics = vec![x];
        s.output_semantics = vec![];
        let vs = companion(&s, &s).unwrap();
        assert_eq!(
            Module::parse(&vs)
                .varying(location_zero(&vs, storage::OUTPUT), false)
                .unwrap(),
            ("float", 2)
        );
        let layout = mirror(&mut s).unwrap();
        assert_eq!(layout.bytes, (SIDE * SIDE * 32) as usize);
        assert_eq!(layout.inputs.keys().next().unwrap().components, 2);
        assert_eq!(crate::oracle::count_spv_op(s.spirv_bytes(), op::STORE), 4);
    }

    #[test]
    fn unemitted_semantics_are_skipped_but_missing_variables_fail_closed() {
        let mut s = test_vertex();
        s.stage = HwStage::Ps;
        s.spirv = compile(
            "frag",
            "#version 460\nlayout(location=0) in vec2 uv;\nlayout(location=1) out vec2 color;\nvoid main(){ color=uv; }",
        )
        .unwrap();
        let live = s.output_semantics.iter().find(|x| x.kind == 0).unwrap().clone();
        let mut unused = live.clone();
        unused.var_id = 0;
        unused.location = 3;
        let mut used = live;
        used.var_id = location_zero(&s.spirv, storage::INPUT);
        used.location = 0;
        s.input_semantics = vec![unused.clone(), used];
        s.output_semantics = vec![];
        let source = companion_source(&s).unwrap();
        assert!(!source.contains("location=3"));
        assert!(source.contains("location=0"));
        companion(&s, &s).unwrap();
        let layout = mirror(&mut s.clone()).unwrap();
        assert_eq!(layout.inputs.len(), 1);

        let mut vertex = test_vertex();
        vertex.output_semantics.push(unused);
        companion_source(&vertex).unwrap();

        s.input_semantics[0].var_id = 9999;
        let err = companion_source(&s).unwrap_err();
        assert!(err.contains("missing interface variable %9999"), "{err}");
    }

    #[test]
    fn packed_semantics_sharing_a_variable_declare_it_once_at_its_lowest_slot() {
        let mut ps = test_vertex();
        ps.stage = HwStage::Ps;
        ps.spirv = compile(
            "frag",
            "#version 460\nlayout(location=0) in vec4 packed;\nlayout(location=1) out vec4 color;\nvoid main(){ color=packed; }",
        )
        .unwrap();
        let var = location_zero(&ps.spirv, storage::INPUT);
        let mut lo = ps.output_semantics.iter().find(|x| x.kind == 0).unwrap().clone();
        lo.var_id = var;
        lo.location = 0;
        lo.component = 0;
        let mut hi = lo.clone();
        hi.component = 2;
        ps.input_semantics = vec![hi.clone(), lo.clone()];
        ps.output_semantics = vec![];
        let source = companion_source(&ps).unwrap();
        assert_eq!(source.matches("layout(location=").count(), 1, "{source}");
        assert!(source.contains("layout(location=0,component=0) "), "{source}");
        let vs = companion(&ps, &ps).unwrap();
        assert_eq!(
            Module::parse(&vs).varying(location_zero(&vs, storage::OUTPUT), false).unwrap(),
            ("float", 4)
        );

        let mut vs_shader = test_vertex();
        let live = vs_shader.output_semantics.iter().find(|x| x.kind == 0).unwrap().clone();
        let mut hi = live.clone();
        hi.component = 2;
        vs_shader.output_semantics.push(hi);
        let source = companion_source(&vs_shader).unwrap();
        assert_eq!(source.matches("layout(location=").count(), 2, "{source}");
        companion(&vs_shader, &vs_shader).unwrap();
    }

    #[test]
    fn whole_array_per_vertex_load_taps_each_vertex_like_access_chains() {
        let per_vertex_tap = |body: &str| {
            let mut s = test_vertex();
            s.stage = HwStage::Ps;
            s.spirv = compile(
                "frag",
                &format!(
                    "#version 460\n#extension GL_EXT_fragment_shader_barycentric : require\nlayout(location=0) pervertexEXT in vec4 v[];\nlayout(location=0) out vec4 color;\nvoid main(){{ {body} }}"
                ),
            )
            .unwrap();
            let mut x = s.output_semantics.iter().find(|x| x.kind == 0).unwrap().clone();
            x.var_id = location_zero(&s.spirv, storage::INPUT);
            x.location = 0;
            s.input_semantics = vec![x];
            s.output_semantics = vec![];
            let layout = mirror(&mut s).unwrap();
            spirv_val_strict(s.spirv_bytes()).unwrap();
            layout.inputs
        };
        let whole = per_vertex_tap("vec4 a[3] = v; color = a[0] + a[1] + a[2];");
        let chained = per_vertex_tap("color = v[0] + v[1] + v[2];");
        let paths: Vec<_> = whole.keys().map(|k| (k.path.clone(), k.components)).collect();
        assert_eq!(paths, [(vec![0], 4), (vec![1], 4), (vec![2], 4)]);
        assert_eq!(
            whole.keys().collect::<Vec<_>>(),
            chained.keys().collect::<Vec<_>>()
        );
    }

    #[test]
    fn mesh_stage_export_tap_rewrites_position_varyings_prims_cull_and_counts() {
        let mut s = test_vertex();
        s.stage = HwStage::Ms;
        s.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        s.spirv = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
layout(location=0) out vec4 attr[];
void main() {
    SetMeshOutputsEXT(3, 1);
    gl_MeshVerticesEXT[0].gl_Position = vec4(10.0, 10.0, 0.5, 1.0);
    attr[0] = vec4(1.0, 2.0, 3.0, 4.0);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_MeshPrimitivesEXT[0].gl_CullPrimitiveEXT = true;
}
"#,
        )
        .unwrap();
        s.output_semantics.retain(|x| x.kind == 0);
        s.output_semantics[0].var_id = location_zero(&s.spirv, storage::OUTPUT);
        s.output_semantics[0].location = 0;
        s.output_semantics[0].comp = 9;
        let layout = mirror(&mut s).unwrap();
        assert_eq!(layout.rows, 3);
        assert_eq!(layout.fields.len(), 4);
        assert!(layout.fields.iter().enumerate().all(|(i, f)| f.slot as usize == i));
        let pos = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::POSITION))
            .expect("position");
        assert!(pos.is_varying && pos.rows == 3 && pos.cols == 4 && pos.is_float);
        let attr = layout
            .fields
            .iter()
            .find(|f| f.location == Some(0))
            .expect("attr");
        assert!(attr.is_varying && attr.rows == 3 && attr.cols == 4 && attr.is_float);
        let prim = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::PRIMITIVE_TRIANGLE_INDICES_EXT))
            .expect("prim");
        assert!(!prim.is_varying && prim.rows == 1 && prim.cols == 3 && !prim.is_float);
        let cull = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CULL_PRIMITIVE_EXT))
            .expect("cull");
        assert!(!cull.is_varying && cull.rows == 1 && cull.cols == 1 && !cull.is_float);
        assert_eq!(layout.total_cells, 3 * 4 + 3 * 4 + 3 + 1);
        assert_eq!(
            layout.mesh_meta,
            Some(MeshMetaLayout {
                word_offset: 2 * layout.total_cells,
                max_vertices: 3,
                max_primitives: 1,
            })
        );
        assert_eq!(layout.active_bytes, (2 * layout.total_cells + 3) * 4);
        assert!(layout.bytes > layout.active_bytes);
        let mask = layout.float_mask();
        for c in 0..4 {
            assert!(mask[layout.cell_index(pos, 0, c).unwrap()]);
            assert!(!mask[layout.cell_index(pos, 1, c).unwrap()]);
            assert!(mask[layout.cell_index(attr, 0, c).unwrap()]);
            assert!(!mask[layout.cell_index(attr, 1, c).unwrap()]);
        }
        assert!(!mask[layout.cell_index(prim, 0, 0).unwrap()]);
        assert!(!mask[layout.cell_index(cull, 0, 0).unwrap()]);
        assert!(mask[layout.presence_word_offset..].iter().all(|&b| !b));
        assert_eq!(
            crate::oracle::count_spv_op(s.spirv_bytes(), op::ATOMIC_STORE),
            0
        );
        let ops: Vec<(u16, Vec<u32>)> = instructions(&s.spirv)
            .map(|(c, a)| (c, a.to_vec()))
            .collect();
        let set_mesh_pos = ops
            .iter()
            .position(|(c, _)| *c == op::SET_MESH_OUTPUTS_EXT)
            .unwrap();
        let (call_op, call_args) = &ops[set_mesh_pos + 1];
        assert_eq!(
            *call_op,
            op::FUNCTION_CALL,
            "SetMeshOutputsEXT must be followed immediately by helper OpFunctionCall"
        );
        let helper_fn = call_args[2];
        let mut in_helper = false;
        let mut helper_br_cond = 0usize;
        for (c, a) in &ops {
            if *c == op::FUNCTION && a.get(1) == Some(&helper_fn) {
                in_helper = true;
            } else if *c == op::FUNCTION_END {
                in_helper = false;
            } else if in_helper && *c == op::BRANCH_CONDITIONAL {
                helper_br_cond += 1;
            }
        }
        assert_eq!(
            helper_br_cond, 1,
            "private SetMeshOutputsEXT helper must guard metadata writes with LocalInvocationIndex == 0"
        );
    }

    #[test]
    fn mesh_outputs_in_loop_header_preserves_loop_merge_and_back_edge() {
        let mut s = test_vertex();
        s.stage = HwStage::Ms;
        s.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        let compiled = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=4) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
void main() {
    uint i = 0u;
    do {
        if (gl_LocalInvocationIndex < 3u) {
            gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(1.0, 2.0, 0.5, 1.0);
        }
        i++;
    } while (i < 1u);
    SetMeshOutputsEXT(3, 1);
    if (gl_LocalInvocationIndex == 0u) {
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    }
}
"#,
        )
        .unwrap();
        let set_mesh_args: Vec<u32> = instructions(&compiled)
            .find_map(|(c, a)| (c == op::SET_MESH_OUTPUTS_EXT).then(|| a.to_vec()))
            .expect("SetMeshOutputsEXT in compiled shader");
        let mut hoisted = compiled[..5].to_vec();
        let mut inserted = false;
        for (c, a) in instructions(&compiled) {
            if c == op::SET_MESH_OUTPUTS_EXT {
                continue;
            }
            if c == op::LOOP_MERGE && !inserted {
                put(&mut hoisted, op::SET_MESH_OUTPUTS_EXT, &set_mesh_args);
                inserted = true;
            }
            put(&mut hoisted, c, a);
        }
        assert!(inserted, "loop header must contain OpLoopMerge");
        s.spirv = hoisted;
        s.output_semantics.clear();
        spirv_val_strict(s.spirv_bytes()).expect("hoisted loop-header input must be valid SPIR-V");

        let inspect_loop_header = |words: &[u32]| {
            let mut cur_blk = 0u32;
            let mut hdr_blk = None;
            let mut blk_ops: Vec<u16> = Vec::new();
            let mut hdr_ops: Vec<u16> = Vec::new();
            let mut back_edges = 0usize;
            for (c, a) in instructions(words) {
                if c == op::LABEL {
                    if let Some(h) = hdr_blk
                        && cur_blk == h
                        && hdr_ops.is_empty()
                    {
                        hdr_ops = blk_ops.clone();
                    }
                    cur_blk = a[0];
                    blk_ops.clear();
                } else {
                    blk_ops.push(c);
                    if c == op::SET_MESH_OUTPUTS_EXT {
                        hdr_blk = Some(cur_blk);
                    }
                }
            }
            if let Some(h) = hdr_blk {
                if cur_blk == h && hdr_ops.is_empty() {
                    hdr_ops = blk_ops;
                }
                for (c, a) in instructions(words) {
                    if (c == op::BRANCH && a.first() == Some(&h))
                        || (c == op::BRANCH_CONDITIONAL && a[1..].contains(&h))
                    {
                        back_edges += 1;
                    }
                }
            }
            (hdr_blk.expect("header block"), hdr_ops, back_edges)
        };

        let (hdr_before, ops_before, edges_before) = inspect_loop_header(&s.spirv);
        assert!(ops_before.contains(&op::LOOP_MERGE));
        assert!(edges_before >= 2, "entry branch plus loop back-edge must target header");

        let layout = mirror(&mut s).expect("mirroring SetMeshOutputsEXT in loop header must pass spirv-val");
        assert!(layout.mesh_meta.is_some());

        let (hdr_after, ops_after, edges_after) = inspect_loop_header(&s.spirv);
        assert_eq!(hdr_after, hdr_before);
        assert!(ops_after.contains(&op::SET_MESH_OUTPUTS_EXT));
        assert!(ops_after.contains(&op::FUNCTION_CALL));
        assert!(ops_after.contains(&op::LOOP_MERGE));
        assert!(!ops_after.contains(&op::SELECTION_MERGE));
        assert_eq!(edges_after, edges_before);
    }

    #[test]
    fn mesh_outputs_guard_reuses_local_invocation_index_and_rewrites_phi_predecessors() {
        let mut s = test_vertex();
        s.stage = HwStage::Ms;
        s.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        s.spirv = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=4) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
void main() {
    uint tid = gl_LocalInvocationIndex;
    SetMeshOutputsEXT(3, 1);
    bool keep = (tid < 3u) && (gl_WorkGroupID.x < 4u);
    if (keep) {
        gl_MeshVerticesEXT[tid].gl_Position = vec4(float(tid), 0.0, 0.5, 1.0);
    }
    if (tid == 0u) {
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    }
}
"#,
        )
        .unwrap();
        s.output_semantics.clear();
        assert!(
            crate::oracle::count_spv_op(s.spirv_bytes(), op::PHI) > 0,
            "short-circuit && must produce an OpPhi referencing the SetMeshOutputsEXT block"
        );
        let lid_before = Module::parse(&s.spirv)
            .input_builtin_var(builtin::LOCAL_INVOCATION_INDEX)
            .expect("existing LocalInvocationIndex");
        let layout = mirror(&mut s).unwrap();
        assert!(layout.has_varying_fields());
        let lid_count = instructions(&s.spirv)
            .filter(|(c, a)| *c == op::DECORATE && a.len() >= 3 && a[1] == dec::BUILTIN && a[2] == builtin::LOCAL_INVOCATION_INDEX)
            .count();
        assert_eq!(lid_count, 1, "must reuse existing BuiltIn LocalInvocationIndex");
        assert_eq!(
            Module::parse(&s.spirv).input_builtin_var(builtin::LOCAL_INVOCATION_INDEX),
            Some(lid_before)
        );
        for (c, a) in instructions(&s.spirv) {
            if c == op::ENTRY_POINT {
                let iface = &a[entry_point_iface_start(a)..];
                let set: std::collections::BTreeSet<u32> = iface.iter().copied().collect();
                assert_eq!(set.len(), iface.len(), "OpEntryPoint must not have duplicate interface IDs");
            }
        }
    }

    #[test]
    fn clip_and_cull_distance_whole_array_and_dynamic_index_stores_validate_for_vs_and_ms() {
        let mut vs = test_vertex();
        vs.stage = HwStage::Vs;
        vs.mesh_info = None;
        vs.output_semantics.clear();
        vs.spirv = compile(
            "vert",
            r#"#version 460
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[4];
    float gl_CullDistance[2];
};
void main() {
    gl_Position = vec4(float(gl_VertexIndex), 0.0, 0.5, 1.0);
    float clips[4] = float[4](1.0, 2.0, 3.0, 4.0);
    gl_ClipDistance = clips;
    int idx = gl_VertexIndex & 1;
    gl_CullDistance[idx] = float(gl_VertexIndex) * 0.25;
}
"#,
        )
        .unwrap();
        let vs_layout = mirror(&mut vs).unwrap();
        let vs_clip = vs_layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CLIP_DISTANCE))
            .expect("VS ClipDistance");
        let vs_cull = vs_layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CULL_DISTANCE))
            .expect("VS CullDistance");
        assert_eq!((vs_clip.rows, vs_clip.cols, vs_clip.is_float), (VERTICES, 4, true));
        assert_eq!((vs_cull.rows, vs_cull.cols, vs_cull.is_float), (VERTICES, 2, true));
        let vs_mask = vs_layout.float_mask();
        assert!(vs_mask[vs_layout.cell_index(vs_clip, 0, 3).unwrap()]);
        assert!(vs_mask[vs_layout.cell_index(vs_cull, 0, 1).unwrap()]);

        let mut ms = test_vertex();
        ms.stage = HwStage::Ms;
        ms.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        ms.output_semantics.clear();
        ms.spirv = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=4) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
out gl_MeshPerVertexEXT {
    vec4 gl_Position;
    float gl_ClipDistance[4];
    float gl_CullDistance[2];
} gl_MeshVerticesEXT[];
void main() {
    uint tid = gl_LocalInvocationIndex;
    SetMeshOutputsEXT(3, 1);
    if (tid < 3u) {
        gl_MeshVerticesEXT[tid].gl_Position = vec4(float(tid), 0.0, 0.5, 1.0);
        float clips[4] = float[4](1.0, 2.0, 3.0, 4.0);
        gl_MeshVerticesEXT[tid].gl_ClipDistance = clips;
        for (uint i = 0u; i < 2u; ++i) {
            gl_MeshVerticesEXT[tid].gl_CullDistance[(tid + i) & 1u] = float(tid + i);
        }
    }
    if (tid == 0u) {
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    }
}
"#,
        )
        .unwrap();
        let ms_layout = mirror(&mut ms).unwrap();
        let ms_clip = ms_layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CLIP_DISTANCE))
            .expect("MS ClipDistance");
        let ms_cull = ms_layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CULL_DISTANCE))
            .expect("MS CullDistance");
        assert_eq!((ms_clip.rows, ms_clip.cols, ms_clip.is_float), (3, 4, true));
        assert_eq!((ms_cull.rows, ms_cull.cols, ms_cull.is_float), (3, 2, true));
        let ms_mask = ms_layout.float_mask();
        assert!(ms_mask[ms_layout.cell_index(ms_clip, 2, 3).unwrap()]);
        assert!(ms_mask[ms_layout.cell_index(ms_cull, 1, 1).unwrap()]);
    }

    #[test]
    fn cull_primitive_in_prim_semantics_never_clobbers_tap_slot_or_varying_bytes() {
        use crate::asm::*;
        let mut a = Asm::new();
        a.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
        a.push2(exp(EXP_POS0, [1; 4], 15, true, false));
        a.push2(exp(EXP_PARAM0, [1; 4], 15, false, false));
        let mut s = crate::oracle::translate_container(
            "test_ms_cull_sem",
            &crate::container::ms_container(&a.finish(), 64, 3, 1, 0, 2, true, true),
            32,
        )
        .unwrap();
        let cull_var = Module::parse(&s.spirv)
            .output_builtin_var(builtin::CULL_PRIMITIVE_EXT)
            .expect("mesh shader has CullPrimitiveEXT");
        s.prim_output_semantics.push(vesuvite_shader::emit_spirv::IoSemantic {
            name: "SV_CullPrimitive".into(),
            index: 0,
            kind: 30,
            comp: 1,
            row: 0,
            col: 0,
            cols: 1,
            location: 0,
            component: 0,
            per_primitive: true,
            var_id: cull_var,
        });
        let layout = mirror(&mut s).unwrap();
        assert!(layout.fields.iter().enumerate().all(|(i, f)| f.slot as usize == i));
        let cull_field = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::CULL_PRIMITIVE_EXT))
            .expect("cull field recorded");
        assert!(!cull_field.is_varying);
        assert_eq!((cull_field.rows, cull_field.cols), (1, 1));
        assert!(layout.mesh_meta.is_some());
        assert!(layout.bytes > layout.active_bytes);
    }

    #[test]
    fn parse_stage_tap_and_describe_diff_decode_presence_cull_mesh_bounds_and_ignore_padding() {
        let fields = vec![
            ExportField {
                slot: 0,
                name: "Position".into(),
                builtin: Some(builtin::POSITION),
                location: None,
                component: 0,
                per_primitive: false,
                is_varying: true,
                rows: 3,
                cols: 4,
                base_cell: 0,
                is_float: true,
                is_pack2_f16: false,
            },
            ExportField {
                slot: 1,
                name: "PrimitiveTriangleIndicesEXT".into(),
                builtin: Some(builtin::PRIMITIVE_TRIANGLE_INDICES_EXT),
                location: None,
                component: 0,
                per_primitive: true,
                is_varying: false,
                rows: 1,
                cols: 3,
                base_cell: 12,
                is_float: false,
                is_pack2_f16: false,
            },
            ExportField {
                slot: 2,
                name: "CullPrimitiveEXT".into(),
                builtin: Some(builtin::CULL_PRIMITIVE_EXT),
                location: None,
                component: 0,
                per_primitive: true,
                is_varying: false,
                rows: 1,
                cols: 1,
                base_cell: 15,
                is_float: false,
                is_pack2_f16: false,
            },
        ];
        let total_cells = 16usize;
        let active_words = 2 * total_cells + 3;
        let active_bytes = active_words * 4;
        let bytes = active_bytes.next_multiple_of(32);
        let layout = Layout {
            bytes,
            active_bytes,
            rows: 3,
            total_cells,
            presence_word_offset: total_cells,
            mesh_meta: Some(MeshMetaLayout {
                word_offset: 2 * total_cells,
                max_vertices: 3,
                max_primitives: 1,
            }),
            fields,
            cell_float_mask: vec![true; total_cells],
            cell_pack2_f16_mask: vec![false; total_cells],
            inputs: BTreeMap::new(),
        };
        let base = layout.baseline();
        let mut obs = base.clone();
        let write_u32 = |buf: &mut [u8], byte_off: usize, v: u32| {
            buf[byte_off..byte_off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let write_cell = |buf: &mut [u8], field_idx: usize, row: u32, col: u32, val: u32| {
            let f = &layout.fields[field_idx];
            write_u32(buf, layout.data_byte_offset(f, row, col).unwrap(), val);
            write_u32(buf, layout.presence_byte_offset(f, row, col).unwrap(), 1);
        };
        for (i, f) in [10.0f32, -5.0, 0.5, 1.0].into_iter().enumerate() {
            write_cell(&mut obs, 0, 0, i as u32, f.to_bits());
        }
        write_cell(&mut obs, 1, 0, 0, 0);
        write_cell(&mut obs, 1, 0, 1, 1);
        write_cell(&mut obs, 1, 0, 2, 2);
        write_cell(&mut obs, 2, 0, 0, 1);
        let meta_off = layout.mesh_counts_byte_offset().unwrap();
        write_u32(&mut obs, meta_off, 3);
        write_u32(&mut obs, meta_off + 4, 1);
        write_u32(&mut obs, meta_off + 8, 1);
        for b in &mut obs[layout.active_bytes..] {
            *b = 0xee;
        }

        let sum = parse_stage_tap(&layout, &base, &obs).unwrap();
        assert!(sum.has_varying_exports());
        assert_eq!(sum.varying_words_written, 4);
        assert_eq!(sum.varying_rows_written, 1);
        assert_eq!(sum.position_rows_written, 1);
        assert_eq!(sum.prim_indices_rows_written, 1);
        assert_eq!(sum.prim_indices_nonzero_rows, 1);
        assert_eq!(sum.cull_rows_written, 1);
        assert_eq!(sum.cull_true_rows, 1);
        assert_eq!(sum.cull_false_rows, 0);
        assert_eq!(sum.mesh_outputs, Some((3, 1)));
        assert_eq!(sum.total_words_written, 8);

        let mut clear_written = base.clone();
        write_cell(&mut clear_written, 0, 0, 0, CLEAR);
        write_u32(&mut clear_written, meta_off, 3);
        write_u32(&mut clear_written, meta_off + 4, 1);
        write_u32(&mut clear_written, meta_off + 8, 1);
        let clear_sum = parse_stage_tap(&layout, &base, &clear_written).unwrap();
        assert_eq!(clear_sum.varying_words_written, 1);

        let mut bad_cull = obs.clone();
        write_cell(&mut bad_cull, 2, 0, 0, 2);
        assert!(parse_stage_tap(&layout, &base, &bad_cull).is_err());

        let mut bad_marker = obs.clone();
        write_u32(&mut bad_marker, meta_off + 8, 99);
        assert!(parse_stage_tap(&layout, &base, &bad_marker).is_err());

        let mut bad_vc = obs.clone();
        write_u32(&mut bad_vc, meta_off, 4);
        assert!(parse_stage_tap(&layout, &base, &bad_vc).is_err());

        let mut bad_pc = obs.clone();
        write_u32(&mut bad_pc, meta_off + 4, 2);
        assert!(parse_stage_tap(&layout, &base, &bad_pc).is_err());

        let mut uncalled_with_exports = obs.clone();
        write_u32(&mut uncalled_with_exports, meta_off, 0);
        write_u32(&mut uncalled_with_exports, meta_off + 4, 0);
        write_u32(&mut uncalled_with_exports, meta_off + 8, 0);
        assert!(parse_stage_tap(&layout, &base, &uncalled_with_exports).is_err());

        let mut bad_pres = obs.clone();
        write_u32(
            &mut bad_pres,
            layout.presence_byte_offset(&layout.fields[0], 0, 0).unwrap(),
            2,
        );
        assert!(parse_stage_tap(&layout, &base, &bad_pres).is_err());

        let mut unwritten_mut = base.clone();
        write_u32(
            &mut unwritten_mut,
            layout.data_byte_offset(&layout.fields[0], 0, 0).unwrap(),
            0xdead_beef,
        );
        assert!(parse_stage_tap(&layout, &base, &unwritten_mut).is_err());

        let mut tampered = obs.clone();
        write_u32(&mut tampered, 0, 11.0f32.to_bits());
        write_cell(&mut tampered, 2, 0, 0, 0);
        write_u32(&mut tampered, meta_off + 4, 0);
        let diff = describe_stage_tap_diff(&layout, &tampered, &obs, &obs);
        assert!(diff.contains("Position[row=0].x0="), "{diff}");
        assert!(diff.contains("CullPrimitiveEXT[row=0].x0="), "{diff}");
        assert!(diff.contains("SetMeshOutputsEXT.primitive_count="), "{diff}");
        let pair_diff = describe_stage_tap_pair_diff(&layout, &obs, &tampered);
        assert!(pair_diff.contains("Position[row=0].x0="), "{pair_diff}");
        assert!(pair_diff.contains("SetMeshOutputsEXT.primitive_count="), "{pair_diff}");
    }

    #[test]
    fn resolve_chain_and_constant_null_decode_nested_access_chains() {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 40, 0];
        put(&mut w, op::TYPE_INT, &[1, 32, 0]);
        put(&mut w, op::TYPE_FLOAT, &[2, 32]);
        put(&mut w, op::TYPE_VECTOR, &[3, 2, 4]);
        put(&mut w, op::TYPE_POINTER, &[4, storage::OUTPUT, 3]);
        put(&mut w, op::TYPE_POINTER, &[5, storage::OUTPUT, 2]);
        put(&mut w, op::CONSTANT_NULL, &[1, 6]);
        put(&mut w, op::CONSTANT, &[1, 7, 2]);
        put(&mut w, op::VARIABLE, &[4, 10, storage::OUTPUT]);
        put(&mut w, op::ACCESS_CHAIN, &[4, 11, 10, 6]);
        put(&mut w, op::IN_BOUNDS_ACCESS_CHAIN, &[5, 12, 11, 7]);
        let m = Module::parse(&w);
        assert_eq!(m.resolve_chain(12), (10, vec![6, 7]));
        assert_eq!(m.const_u32(6), Ok(0));
        assert_eq!(m.const_u32(7), Ok(2));
        assert!(m.const_u32(99).is_err());
    }

    struct Func {
        id: u32,
        params: Vec<u32>,
        blocks: Vec<(u32, Vec<(u16, Vec<u32>)>)>,
    }

    fn functions(words: &[u32]) -> Vec<Func> {
        let mut out: Vec<Func> = Vec::new();
        for (code, a) in instructions(words) {
            match code {
                op::FUNCTION => out.push(Func {
                    id: a[1],
                    params: Vec::new(),
                    blocks: Vec::new(),
                }),
                op::FUNCTION_PARAMETER => out.last_mut().unwrap().params.push(a[1]),
                op::LABEL => out.last_mut().unwrap().blocks.push((a[0], Vec::new())),
                _ => {
                    if let Some(f) = out.last_mut()
                        && let Some(b) = f.blocks.last_mut()
                    {
                        b.1.push((code, a.to_vec()));
                    }
                }
            }
        }
        out
    }

    fn tap_buffer_var(words: &[u32]) -> u32 {
        instructions(words)
            .find_map(|(c, a)| {
                (c == op::DECORATE && a[1..] == [dec::DESCRIPTOR_SET, 3]).then(|| a[0])
            })
            .expect("tap buffer variable")
    }

    fn tap_store_blocks(words: &[u32], funcs: &[Func]) -> Vec<(u32, u32)> {
        let m = Module::parse(words);
        let tap = tap_buffer_var(words);
        let mut out = Vec::new();
        for f in funcs {
            for (label, body) in &f.blocks {
                for (c, a) in body {
                    if *c == op::STORE && m.resolve_chain(a[0]).0 == tap {
                        out.push((f.id, *label));
                    }
                }
            }
        }
        out
    }

    fn guard_fn<'a>(words: &[u32], funcs: &'a [Func]) -> Option<&'a Func> {
        let m = Module::parse(words);
        let bool_params: BTreeSet<u32> = instructions(words)
            .filter(|(c, a)| {
                *c == op::FUNCTION_PARAMETER && matches!(m.ids.get(&a[0]), Some((op::TYPE_BOOL, _)))
            })
            .map(|(_, a)| a[1])
            .collect();
        funcs
            .iter()
            .find(|f| f.params.last().is_some_and(|p| bool_params.contains(p)))
    }

    fn vs_with_dynamic_cull_index() -> SpirvShader {
        let mut vs = test_vertex();
        vs.stage = HwStage::Vs;
        vs.mesh_info = None;
        vs.output_semantics.clear();
        vs.spirv = compile(
            "vert",
            r#"#version 460
out gl_PerVertex {
    vec4 gl_Position;
    float gl_CullDistance[2];
};
void main() {
    gl_Position = vec4(float(gl_VertexIndex), 0.0, 0.5, 1.0);
    int idx = gl_VertexIndex & 3;
    gl_CullDistance[idx & 1] = float(gl_VertexIndex) * 0.25;
}
"#,
        )
        .unwrap();
        vs
    }

    #[test]
    fn rejected_dynamic_index_writes_no_sink_value_or_presence() {
        let mut vs = vs_with_dynamic_cull_index();
        let layout = mirror(&mut vs).unwrap();
        assert!(
            layout.bytes - layout.active_bytes < 32,
            "no trailing sink word: only 32B alignment padding may follow the active words"
        );
        let words = &vs.spirv;
        let funcs = functions(words);
        let stores = tap_store_blocks(words, &funcs);
        let guard = guard_fn(words, &funcs).expect("guarded store helper");
        assert_eq!(stores.len(), 2, "one data and one presence store, nothing else");

        let (entry, then_blk, merge) = (guard.blocks[0].0, guard.blocks[1].0, guard.blocks[2].0);
        assert!(guard.blocks[0].1.iter().all(|(c, _)| *c != op::STORE));
        let cond = guard.blocks[0].1.last().unwrap();
        assert_eq!(cond.0, op::BRANCH_CONDITIONAL);
        assert_eq!(cond.1, [guard.params[2], then_blk, merge]);
        assert!(stores.iter().all(|&(f, b)| f == guard.id && b == then_blk));
        assert_ne!(entry, merge);

        let defs: BTreeMap<u32, (u16, Vec<u32>)> = instructions(words)
            .filter(|(c, a)| {
                matches!(*c, op::U_LESS_THAN | op::LOGICAL_AND | op::I_ADD) && a.len() >= 4
            })
            .map(|(c, a)| (a[1], (c, a[2..].to_vec())))
            .collect();
        let m = Module::parse(words);
        let mut ands = 0;
        let mut calls = 0;
        for f in funcs.iter().filter(|f| f.id != guard.id) {
            for (_, body) in &f.blocks {
                for (c, a) in body {
                    if *c != op::FUNCTION_CALL || a[2] != guard.id {
                        continue;
                    }
                    calls += 1;
                    match defs.get(&a[5]).expect("guard condition is a comparison") {
                        (op::U_LESS_THAN, _) => {}
                        (op::LOGICAL_AND, c) => {
                            ands += 1;
                            for x in c {
                                assert_eq!(defs[x].0, op::U_LESS_THAN);
                            }
                        }
                        other => panic!("unexpected guard condition {other:?}"),
                    }
                }
            }
        }
        assert!(calls >= 2, "position and cull stores both pass through the guard");
        assert!(ands >= 1, "the dynamic cull index adds its own bound to the row bound");

        let then_body = &guard.blocks[1].1;
        let tap_stores: Vec<&Vec<u32>> = then_body
            .iter()
            .filter(|(c, _)| *c == op::STORE)
            .map(|(_, a)| a)
            .collect();
        assert_eq!(tap_stores.len(), 2);
        assert_eq!(tap_stores[0][1], guard.params[1], "data store writes the value operand");
        assert_eq!(m.const_u32(tap_stores[1][1]), Ok(1), "presence store writes 1");
        let (_, data_path) = m.resolve_chain(tap_stores[0][0]);
        assert_eq!(data_path[1], guard.params[0], "data lands at the cell index");
        let (_, pres_path) = m.resolve_chain(tap_stores[1][0]);
        let pres_ix = &defs[&pres_path[1]];
        assert_eq!(pres_ix.0, op::I_ADD);
        assert_eq!(pres_ix.1[0], guard.params[0]);
        assert_eq!(m.const_u32(pres_ix.1[1]), Ok(layout.presence_word_offset as u32));
    }

    #[test]
    fn in_range_constant_row_stores_write_data_and_presence_unguarded() {
        let mut ms = test_vertex();
        ms.stage = HwStage::Ms;
        ms.mesh_info = Some(vesuvite_shader::emit_spirv::SpirvMeshInfo {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        ms.output_semantics.clear();
        ms.spirv = compile(
            "mesh",
            r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=4) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
void main() {
    SetMeshOutputsEXT(3, 1);
    gl_MeshVerticesEXT[0].gl_Position = vec4(1.0, 2.0, 0.5, 1.0);
}
"#,
        )
        .unwrap();
        let layout = mirror(&mut ms).unwrap();
        let words = &ms.spirv;
        let funcs = functions(words);
        assert!(guard_fn(words, &funcs).is_none(), "constant in-range rows need no guard");
        let entry_fn = instructions(words)
            .find_map(|(c, a)| (c == op::ENTRY_POINT).then(|| a[1]))
            .unwrap();
        let in_entry = tap_store_blocks(words, &funcs)
            .into_iter()
            .filter(|&(f, _)| f == entry_fn)
            .count();
        let position = layout
            .fields
            .iter()
            .find(|f| f.builtin == Some(builtin::POSITION))
            .unwrap();
        assert_eq!(in_entry as u32, 2 * position.cols, "each cell writes data and presence");
    }
}
