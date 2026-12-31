//! Rewrites a translated vertex or mesh module so that it also writes each position it exports to a buffer, bit for bit.

use std::collections::BTreeMap;

use vesuvite_shader::emit_spirv::types::{builtin, cap, dec, op, storage};

/// `x y z w`, then one written flag per component.
pub const ROW_WORDS: u32 = 8;
/// Word 0 counts nothing: a store past the rows lands there and sets it.
pub const HEADER_WORDS: u32 = 4;
const FLAG_BASE: u32 = 4;
const MEMORY_ALIGNED: u32 = 2;

/// Where a position goes: `row = group * rows_per_group + vertex`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapRows {
    /// A group is one mesh workgroup, counted x first, then y, z and the draw.
    Mesh { vertices: u32, groups: [u32; 3], draws: u32 },
    /// A group is one instance; `vertices` covers every vertex index the draw reads.
    Vertex { first_vertex: i32, vertices: u32, first_instance: u32, instances: u32 },
}

impl TapRows {
    pub fn rows(self) -> Option<u32> {
        match self {
            Self::Mesh { vertices, groups, draws } => {
                groups.into_iter().chain([draws]).try_fold(vertices, |n, g| n.checked_mul(g))
            }
            Self::Vertex { vertices, instances, .. } => vertices.checked_mul(instances),
        }
    }

    pub fn bytes(self) -> Option<u64> {
        Some((u64::from(self.rows()?) * u64::from(ROW_WORDS) + u64::from(HEADER_WORDS)) * 4)
    }
}

struct Inst<'w> {
    code: u16,
    args: &'w [u32],
}

fn parse(words: &[u32]) -> Result<Vec<Inst<'_>>, String> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return Err(format!("malformed SPIR-V at word {at}"));
        }
        out.push(Inst { code: words[at] as u16, args: &words[at + 1..at + len] });
        at += len;
    }
    Ok(out)
}

fn put(dst: &mut Vec<u32>, code: u16, args: &[u32]) {
    dst.push((args.len() as u32 + 1) << 16 | u32::from(code));
    dst.extend_from_slice(args);
}

#[derive(Default)]
struct Ids {
    bound: u32,
    decorations: Vec<u32>,
    globals: Vec<u32>,
    interface: Vec<u32>,
    constants: BTreeMap<u32, u32>,
    uint: u32,
}

impl Ids {
    fn new_id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    fn global(&mut self, code: u16, args: &[u32]) -> u32 {
        let id = self.new_id();
        put(&mut self.globals, code, &[&[id], args].concat());
        id
    }

    fn typed(&mut self, code: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.new_id();
        put(&mut self.globals, code, &[&[ty, id], args].concat());
        id
    }

    fn uint_const(&mut self, v: u32) -> u32 {
        if let Some(&id) = self.constants.get(&v) {
            return id;
        }
        let id = self.typed(op::CONSTANT, self.uint, &[v]);
        self.constants.insert(v, id);
        id
    }
}

struct Body {
    out: Vec<u32>,
}

impl Body {
    fn emit(&mut self, ids: &mut Ids, code: u16, ty: u32, args: &[u32]) -> u32 {
        let id = ids.new_id();
        put(&mut self.out, code, &[&[ty, id], args].concat());
        id
    }
}

/// A builtin input variable and the type a load of it has.
struct BuiltinInput {
    var: u32,
    value_ty: u32,
}

/// Every output variable of a module, named by what it holds: `position`, `corners` (the three vertices of a triangle), `cull`, `loc<n>` or `loc<n>c<first component>`.
pub fn output_variables(words: &[u32]) -> Result<Vec<(String, u32)>, String> {
    let insts = parse(words)?;
    let decorated = |id: u32, what: u32| insts.iter().find(|i| i.code == op::DECORATE && i.args.starts_with(&[id, what])).and_then(|i| i.args.get(2).copied());
    let outputs = insts.iter().filter(|i| i.code == op::VARIABLE && i.args[2] == storage::OUTPUT).map(|i| i.args[1]);
    let name = |id: u32| match (decorated(id, dec::BUILTIN), decorated(id, dec::LOCATION)) {
        (Some(builtin::POSITION), _) => Some("position".to_owned()),
        (Some(builtin::PRIMITIVE_TRIANGLE_INDICES_EXT), _) => Some("corners".to_owned()),
        (Some(builtin::CULL_PRIMITIVE_EXT), _) => Some("cull".to_owned()),
        (Some(other), _) => Some(format!("builtin{other}")),
        (None, Some(at)) => Some(decorated(id, dec::COMPONENT).map_or_else(|| format!("loc{at}"), |c| format!("loc{at}c{c}"))),
        (None, None) => None,
    };
    Ok(outputs.filter_map(|id| Some((name(id)?, id))).collect())
}

/// `words` with a store of every exported position to `va` added after the export itself; nothing else changes.
pub fn tap_positions(words: &[u32], mesh: bool, rows: TapRows, va: u64) -> Result<Vec<u32>, String> {
    tap(words, mesh, rows, va, None)
}

/// [`tap_positions`] for the output variable `of`: numbers bit for bit, a flag as 0 or 1. The rows of a triangle's outputs are triangles.
pub fn tap(words: &[u32], mesh: bool, rows: TapRows, va: u64, of: Option<u32>) -> Result<Vec<u32>, String> {
    let insts = parse(words)?;
    let total_rows = rows.rows().ok_or("position rows overflow")?;
    if mesh != matches!(rows, TapRows::Mesh { .. }) {
        return Err("position rows do not fit the stage".into());
    }
    let find_type = |code: u16, args: &[u32]| insts.iter().find(|i| i.code == code && &i.args[1..] == args).map(|i| i.args[0]);
    let mut pointee: BTreeMap<u32, u32> = BTreeMap::new();
    let mut variables: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    let mut builtins: BTreeMap<u32, u32> = BTreeMap::new();
    let mut constants: BTreeMap<u32, u32> = BTreeMap::new();
    let mut result_type: BTreeMap<u32, u32> = BTreeMap::new();
    for i in &insts {
        match (i.code, i.args) {
            (op::TYPE_POINTER, &[id, _, ty]) => {
                pointee.insert(id, ty);
            }
            (op::VARIABLE, &[ty, id, class, ..]) => {
                variables.insert(id, (ty, class));
            }
            (op::DECORATE, &[id, dec::BUILTIN, b]) => {
                builtins.insert(id, b);
            }
            (op::MEMBER_DECORATE, &[_, _, dec::BUILTIN, builtin::POSITION]) => {
                return Err("position is a block member, which this tap does not follow".into());
            }
            (op::CONSTANT, &[ty, id, v]) => {
                constants.insert(id, v);
                result_type.insert(id, ty);
            }
            (_, &[ty, id, ..]) if i.code != op::STORE => {
                result_type.insert(id, ty);
            }
            _ => {}
        }
    }
    let builtin_var = |b: u32, class: u32| {
        variables.iter().find(|&(id, &(_, c))| c == class && builtins.get(id) == Some(&b)).map(|(&id, &(ty, _))| BuiltinInput { var: id, value_ty: pointee[&ty] })
    };
    let position = match of {
        Some(var) => var,
        None => builtin_var(builtin::POSITION, storage::OUTPUT).ok_or("the module exports no position")?.var,
    };
    let vectors: BTreeMap<u32, (u32, u32)> = insts.iter().filter(|i| i.code == op::TYPE_VECTOR).map(|i| (i.args[0], (i.args[1], i.args[2]))).collect();

    // Pointer id -> (vertex index id, component constant); every use of a position pointer must be one this map explains.
    let mut pointers: BTreeMap<u32, (Option<u32>, Option<u32>)> = BTreeMap::new();
    if !mesh {
        pointers.insert(position, (None, None));
    }
    for i in &insts {
        match (i.code, i.args) {
            (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, [_, id, base, path @ ..]) if *base == position || pointers.contains_key(base) => {
                let (mut vertex, mut comp) = pointers.get(base).copied().unwrap_or_default();
                for &ix in path {
                    if mesh && vertex.is_none() {
                        vertex = Some(ix);
                    } else if comp.is_none() {
                        comp = Some(*constants.get(&ix).ok_or("a position component is indexed at run time")?);
                    } else {
                        return Err("a position pointer goes past its component".into());
                    }
                }
                pointers.insert(*id, (vertex, comp));
            }
            (op::ENTRY_POINT | op::DECORATE | op::STORE | op::VARIABLE | 5 /* OpName */, _) => {}
            (_, args) if args.contains(&position) && matches!(i.code, op::FUNCTION_CALL | 63 /* OpCopyMemory */) => {
                return Err(format!("position is reached by opcode {}", i.code));
            }
            _ => {}
        }
    }

    let mut ids = Ids { bound: words[3], ..Ids::default() };
    ids.uint = find_type(op::TYPE_INT, &[32, 0]).ok_or("the module has no 32-bit unsigned type")?;
    let uint = ids.uint;
    let ulong = find_type(op::TYPE_INT, &[64, 0]).ok_or("the module has no 64-bit unsigned type")?;
    let boolean = find_type(op::TYPE_BOOL, &[]).map_or_else(|| ids.global(op::TYPE_BOOL, &[]), |t| t);
    let array = ids.global(op::TYPE_RUNTIME_ARRAY, &[uint]);
    let block = ids.global(op::TYPE_STRUCT, &[array]);
    let block_ptr = ids.global(op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, block]);
    let word_ptr = ids.global(op::TYPE_POINTER, &[storage::PHYSICAL_STORAGE_BUFFER, uint]);
    let address = ids.typed(op::CONSTANT, ulong, &[va as u32, (va >> 32) as u32]);
    put(&mut ids.decorations, op::DECORATE, &[array, dec::ARRAY_STRIDE, 4]);
    put(&mut ids.decorations, op::DECORATE, &[block, dec::BLOCK]);
    put(&mut ids.decorations, op::MEMBER_DECORATE, &[block, 0, dec::OFFSET, 0]);

    let input = |ids: &mut Ids, b: u32, vector: bool| -> BuiltinInput {
        if let Some(v) = builtin_var(b, storage::INPUT) {
            return v;
        }
        let ty = if vector { find_type(op::TYPE_VECTOR, &[uint, 3]).unwrap_or_else(|| ids.global(op::TYPE_VECTOR, &[uint, 3])) } else { uint };
        let ptr = ids.global(op::TYPE_POINTER, &[storage::INPUT, ty]);
        let var = ids.typed(op::VARIABLE, ptr, &[storage::INPUT]);
        put(&mut ids.decorations, op::DECORATE, &[var, dec::BUILTIN, b]);
        ids.interface.push(var);
        BuiltinInput { var, value_ty: ty }
    };
    let (group_input, draw_input, vertex_input) = match rows {
        TapRows::Mesh { draws, .. } => {
            (input(&mut ids, builtin::WORKGROUP_ID, true), (draws > 1).then(|| input(&mut ids, builtin::DRAW_INDEX, false)), None)
        }
        TapRows::Vertex { .. } => {
            (input(&mut ids, builtin::INSTANCE_INDEX, false), None, Some(input(&mut ids, builtin::VERTEX_INDEX, false)))
        }
    };

    let mut body = Body { out: Vec::new() };
    let mut head = words[..5].to_vec();
    let mut in_function = false;
    let (mut stores, mut decorated) = (0usize, false);
    for i in &insts {
        in_function |= i.code == op::FUNCTION;
        if !in_function {
            // Annotations end where the first type, constant or variable begins.
            if !decorated && matches!(i.code, 19..=59) {
                head.append(&mut ids.decorations);
                decorated = true;
            }
            if i.code == op::ENTRY_POINT {
                let mut args = i.args.to_vec();
                        args.extend(ids.interface.iter().filter(|v| !i.args.contains(v)));
                put(&mut head, i.code, &args);
            } else {
                put(&mut head, i.code, i.args);
                if i.code == op::CAPABILITY && i.args == [cap::SHADER] && draw_input.is_some() && !insts.iter().any(|c| c.code == op::CAPABILITY && c.args == [cap::DRAW_PARAMETERS]) {
                    put(&mut head, op::CAPABILITY, &[cap::DRAW_PARAMETERS]);
                }
            }
            continue;
        }
        put(&mut body.out, i.code, i.args);
        if i.code != op::STORE {
            continue;
        }
        let &[ptr, value, ..] = i.args else { continue };
        let Some(&(vertex, comp)) = pointers.get(&ptr) else { continue };
        stores += 1;
        let as_uint = |body: &mut Body, ids: &mut Ids, ty: u32, id: u32| if ty == uint { id } else { body.emit(ids, op::BITCAST, uint, &[id]) };
        let mul_add = |body: &mut Body, ids: &mut Ids, a: u32, k: u32, b: u32| {
            let k = ids.uint_const(k);
            let scaled = body.emit(ids, op::I_MUL, uint, &[a, k]);
            body.emit(ids, op::I_ADD, uint, &[scaled, b])
        };
        let (group, vertex, per_group) = match rows {
            TapRows::Mesh { vertices, groups, .. } => {
                let id = body.emit(&mut ids, op::LOAD, group_input.value_ty, &[group_input.var]);
                let [x, y, z] = [0, 1, 2].map(|c| body.emit(&mut ids, op::COMPOSITE_EXTRACT, uint, &[id, c]));
                let mut upper = z;
                if let Some(d) = &draw_input {
                    let raw = body.emit(&mut ids, op::LOAD, d.value_ty, &[d.var]);
                    let draw = as_uint(&mut body, &mut ids, d.value_ty, raw);
                    upper = mul_add(&mut body, &mut ids, draw, groups[2], z);
                }
                let yz = mul_add(&mut body, &mut ids, upper, groups[1], y);
                let group = mul_add(&mut body, &mut ids, yz, groups[0], x);
                let v = vertex.ok_or("a mesh position store names no vertex")?;
                let v = as_uint(&mut body, &mut ids, result_type.get(&v).copied().unwrap_or(uint), v);
                (group, v, vertices)
            }
            TapRows::Vertex { first_vertex, vertices, first_instance, .. } => {
                let v = vertex_input.as_ref().expect("a vertex tap loads the vertex index");
                let [inst, vert] = [(&group_input, first_instance), (v, first_vertex as u32)].map(|(b, first)| {
                    let raw = body.emit(&mut ids, op::LOAD, b.value_ty, &[b.var]);
                    let at = as_uint(&mut body, &mut ids, b.value_ty, raw);
                    let first = ids.uint_const(first.wrapping_neg());
                    body.emit(&mut ids, op::I_ADD, uint, &[at, first])
                });
                (inst, vert, vertices)
            }
        };
        let row = mul_add(&mut body, &mut ids, group, per_group, vertex);
        let (row_limit, vertex_limit, zero) = (ids.uint_const(total_rows), ids.uint_const(per_group), ids.uint_const(0));
        let row_ok = body.emit(&mut ids, op::U_LESS_THAN, boolean, &[row, row_limit]);
        let vertex_ok = body.emit(&mut ids, op::U_LESS_THAN, boolean, &[vertex, vertex_limit]);
        let ok = body.emit(&mut ids, op::LOGICAL_AND, boolean, &[row_ok, vertex_ok]);
        let base = body.emit(&mut ids, op::CONVERT_U_TO_PTR, block_ptr, &[address]);
        let store = |body: &mut Body, ids: &mut Ids, offset: u32, bits: u32| {
            let (offset, width) = (ids.uint_const(HEADER_WORDS + offset), ids.uint_const(ROW_WORDS));
            let scaled = body.emit(ids, op::I_MUL, uint, &[row, width]);
            let word = body.emit(ids, op::I_ADD, uint, &[scaled, offset]);
            let word = body.emit(ids, op::SELECT, uint, &[ok, word, zero]);
            let at = body.emit(ids, op::ACCESS_CHAIN, word_ptr, &[base, zero, word]);
            put(&mut body.out, op::STORE, &[at, bits, MEMORY_ALIGNED, 4]);
        };
        let one = ids.uint_const(1);
        let ty = *result_type.get(&value).ok_or("a stored value has no known type")?;
        let vector = vectors.get(&ty).copied();
        let (element, parts) = match (comp, vector) {
            (None, Some((element, n))) => (element, 0..n),
            (at, None) => (ty, at.unwrap_or(0)..at.unwrap_or(0) + 1),
            (Some(_), Some(_)) => return Err("a vector is stored into one component".into()),
        };
        if parts.end > FLAG_BASE {
            return Err(format!("an output of {} components", parts.end));
        }
        for c in parts {
            let scalar = if vector.is_none() { value } else { body.emit(&mut ids, op::COMPOSITE_EXTRACT, element, &[value, c]) };
            let bits = if element == uint {
                scalar
            } else if element == boolean {
                body.emit(&mut ids, op::SELECT, uint, &[scalar, one, zero])
            } else {
                body.emit(&mut ids, op::BITCAST, uint, &[scalar])
            };
            store(&mut body, &mut ids, c, bits);
            store(&mut body, &mut ids, FLAG_BASE + c, one);
        }
    }
    if stores == 0 {
        return Err("no store reaches the output".into());
    }
    head[3] = ids.bound;
    head.append(&mut ids.globals);
    head.append(&mut body.out);
    Ok(head)
}

/// The rows a tapped run wrote: `None` where no vertex was exported.
pub fn read_rows(words: &[u32], rows: TapRows) -> Result<Vec<Option<[u32; 4]>>, String> {
    let n = rows.rows().ok_or("position rows overflow")? as usize;
    let body = words.get(HEADER_WORDS as usize..).filter(|b| b.len() >= n * ROW_WORDS as usize).ok_or("short position buffer")?;
    if words[0] != 0 {
        return Err("a vertex fell outside the rows the draw should have".into());
    }
    body.chunks_exact(ROW_WORDS as usize)
        .take(n)
        .enumerate()
        .map(|(i, r)| match r[FLAG_BASE as usize..] {
            [0, 0, 0, 0] => Ok(None),
            [1, 1, 1, 1] => Ok(Some([r[0], r[1], r[2], r[3]])),
            _ => Err(format!("row {i} holds part of a position: flags {:?}", &r[FLAG_BASE as usize..])),
        })
        .collect()
}
