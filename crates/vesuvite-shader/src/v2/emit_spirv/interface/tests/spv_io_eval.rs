//! Minimal behavioral SPIR-V evaluator for graphics output masks and multi-wave mesh workgroup barriers/culling.
use super::super::{OP_ATOMIC_STORE, OP_SET_MESH_OUTPUTS_EXT};
use crate::v2::emit_spirv::helpers::fixture::insts;
use crate::v2::emit_spirv::types::{builtin, glsl, op, storage};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    S(u64),
    V(Vec<u64>),
    P(u32, Vec<u64>),
}

#[derive(Default, Debug)]
pub struct OutState {
    pub mesh_outputs: Option<(u32, u32)>,
    /// Final written value per `(output_var_id, index_chain)`.
    /// Whole-vector stores to `var` expand into `(var, vec![k])` for each component `k`.
    pub outputs: HashMap<(u32, Vec<u64>), Val>,
    /// The invocations that became helpers.
    pub demoted: Vec<u64>,
}

impl OutState {
    pub fn vec4_channels(&self, var: u32) -> [Option<u32>; 4] {
        [0, 1, 2, 3].map(|k| match self.outputs.get(&(var, vec![k])) {
            Some(Val::S(v)) => Some(*v as u32),
            None => None,
            other => panic!("unexpected channel value at ({var}, {k}): {other:?}"),
        })
    }

    pub fn scalar_at(&self, var: u32, idx: u64) -> Option<u64> {
        match self.outputs.get(&(var, vec![idx])) {
            Some(Val::S(v)) => Some(*v),
            None => None,
            other => panic!("unexpected scalar value at ({var}, {idx}): {other:?}"),
        }
    }

    pub fn vec_at(&self, var: u32, idx: u64) -> Option<Vec<u64>> {
        match self.outputs.get(&(var, vec![idx])) {
            Some(Val::V(v)) => Some(v.clone()),
            None => None,
            other => panic!("unexpected vector value at ({var}, {idx}): {other:?}"),
        }
    }
}

struct Module {
    insts: Vec<(u16, Vec<u32>)>,
    consts: HashMap<u32, Val>,
    ints: HashMap<u32, u32>,
    vectors: HashMap<u32, u32>,
    builtins: HashMap<u32, u32>,
    vars: HashMap<u32, u32>,
    var_inits: HashMap<u32, u32>,
    entry_start: usize,
    labels: HashMap<u32, usize>,
}

fn mask(v: u64, bits: u32) -> u64 {
    if bits >= 64 { v } else { v & ((1u64 << bits) - 1) }
}

impl Module {
    fn parse(words: &[u32]) -> Self {
        let all = insts(&words[5..]);
        let mut entry = 0;
        let mut consts = HashMap::new();
        let mut ints = HashMap::new();
        let mut vectors = HashMap::new();
        let mut builtins = HashMap::new();
        let mut vars = HashMap::new();
        let mut var_inits = HashMap::new();
        let mut functions = HashMap::new();
        for (i, (o, a)) in all.iter().enumerate() {
            match *o {
                op::ENTRY_POINT => entry = a[1],
                op::DECORATE if a[1] == 11 => {
                    builtins.insert(a[0], a[2]);
                }
                op::TYPE_INT | op::TYPE_FLOAT => {
                    ints.insert(a[0], a[1]);
                }
                op::TYPE_BOOL => {
                    ints.insert(a[0], 1);
                }
                op::TYPE_VECTOR => {
                    vectors.insert(a[0], a[2]);
                }
                op::CONSTANT => {
                    let hi = a.get(3).map_or(0, |&h| u64::from(h) << 32);
                    consts.insert(a[1], Val::S(u64::from(a[2]) | hi));
                }
                op::CONSTANT_TRUE => {
                    consts.insert(a[1], Val::S(1));
                }
                op::CONSTANT_FALSE | op::CONSTANT_NULL => {
                    let zero = vectors.get(&a[0]).map_or(Val::S(0), |&n| Val::V(vec![0; n as usize]));
                    consts.insert(a[1], zero);
                }
                op::VARIABLE => {
                    vars.insert(a[1], a[2]);
                    if let Some(&init) = a.get(3) {
                        var_inits.insert(a[1], init);
                    }
                    consts.insert(a[1], Val::P(a[1], Vec::new()));
                }
                op::FUNCTION => {
                    functions.insert(a[1], i);
                }
                _ => {}
            }
        }
        let entry_start = functions[&entry] + 1;
        let labels = all[entry_start..]
            .iter()
            .enumerate()
            .take_while(|(_, (o, _))| *o != op::FUNCTION_END)
            .filter(|(_, (o, _))| *o == op::LABEL)
            .map(|(i, (_, a))| (a[0], entry_start + i))
            .collect();
        Self { insts: all, consts, ints, vectors, builtins, vars, var_inits, entry_start, labels }
    }

    fn bits(&self, ty: u32) -> u32 {
        self.ints.get(&ty).copied().unwrap_or(32)
    }
}

struct Thread {
    lane: u64,
    at: usize,
    cur: u32,
    prev: u32,
    done: bool,
    env: HashMap<u32, Val>,
    func_mem: HashMap<u32, Val>,
}

/// Run `words` across invocations `lanes` (synchronizing shared `Workgroup` state at `OpControlBarrier`).
pub fn run(words: &[u32], lanes: &[u64], push: &dyn Fn(u64) -> u32) -> OutState {
    let m = Module::parse(words);
    let mut wg_mem: HashMap<u32, u64> = HashMap::new();
    let mut out = OutState::default();
    let mut threads: Vec<Thread> = lanes
        .iter()
        .map(|&lane| {
            let mut func_mem = HashMap::new();
            for (&var, &class) in &m.vars {
                if class == storage::FUNCTION {
                    let init = m.var_inits.get(&var).and_then(|id| m.consts.get(id)).cloned().unwrap_or(Val::S(0));
                    func_mem.insert(var, init);
                }
            }
            Thread { lane, at: m.entry_start, cur: 0, prev: 0, done: false, env: m.consts.clone(), func_mem }
        })
        .collect();
    let s = |env: &HashMap<u32, Val>, id: u32| match env.get(&id) {
        Some(Val::S(v)) => *v,
        other => panic!("%{id} is no scalar: {other:?}"),
    };
    while threads.iter().any(|t| !t.done) {
        for th in &mut threads {
            if th.done {
                continue;
            }
            loop {
                let (o, a) = &m.insts[th.at];
                th.at += 1;
                let r = match *o {
                    op::LABEL => {
                        th.cur = a[0];
                        continue;
                    }
                    op::VARIABLE | op::SELECTION_MERGE | op::LOOP_MERGE => continue,
                    op::BRANCH => {
                        (th.prev, th.at) = (th.cur, m.labels[&a[0]]);
                        continue;
                    }
                    op::BRANCH_CONDITIONAL => {
                        let to = if s(&th.env, a[0]) != 0 { a[1] } else { a[2] };
                        (th.prev, th.at) = (th.cur, m.labels[&to]);
                        continue;
                    }
                    op::CONTROL_BARRIER => break,
                    op::RETURN => {
                        th.done = true;
                        break;
                    }
                    op::DEMOTE_TO_HELPER_INVOCATION => {
                        out.demoted.push(th.lane);
                        continue;
                    }
                    OP_SET_MESH_OUTPUTS_EXT => {
                        let counts = (s(&th.env, a[0]) as u32, s(&th.env, a[1]) as u32);
                        if let Some(prev) = out.mesh_outputs {
                            assert_eq!(prev, counts, "OpSetMeshOutputsEXT counts must be uniform");
                        }
                        out.mesh_outputs = Some(counts);
                        continue;
                    }
                    OP_ATOMIC_STORE => {
                        let Val::P(var, ix) = &th.env[&a[0]] else { panic!("atomic store target") };
                        assert!(ix.is_empty() && m.vars[var] == storage::WORKGROUP, "unexpected atomic store");
                        wg_mem.insert(*var, s(&th.env, a[3]));
                        continue;
                    }
                    op::ATOMIC_LOAD => {
                        let Val::P(var, ix) = &th.env[&a[2]] else { panic!("atomic load target") };
                        assert!(ix.is_empty() && m.vars[var] == storage::WORKGROUP, "unexpected atomic load");
                        Val::S(wg_mem.get(var).copied().unwrap_or(0))
                    }
                    op::STORE => {
                        let val = th.env[&a[1]].clone();
                        let Val::P(var, ix) = &th.env[&a[0]] else { panic!("store target") };
                        match m.vars[var] {
                            storage::FUNCTION => {
                                assert!(ix.is_empty(), "indexed function store");
                                th.func_mem.insert(*var, val);
                            }
                            storage::OUTPUT => match (&ix[..], val) {
                                ([], Val::V(elems)) => {
                                    for (k, e) in elems.into_iter().enumerate() {
                                        out.outputs.insert((*var, vec![k as u64]), Val::S(e));
                                    }
                                }
                                (_, v) => {
                                    out.outputs.insert((*var, ix.clone()), v);
                                }
                            },
                            class => panic!("unexpected store to storage class {class}"),
                        }
                        continue;
                    }
                    op::LOAD => {
                        let Val::P(var, ix) = &th.env[&a[2]] else { panic!("load target") };
                        match m.vars[var] {
                            storage::OUTPUT => panic!("VUID-07107: output variable %{var} read back"),
                            storage::FUNCTION => th.func_mem[var].clone(),
                            storage::PUSH_CONSTANT => Val::S(u64::from(push(ix[1]))),
                            storage::INPUT if m.builtins.get(var) == Some(&builtin::FRAG_COORD) && ix.is_empty() => {
                                // Four invocations are a quad: pixel (lane % 2, lane / 2) from its corner on.
                                let centre = |at: u64| u64::from((at as f32 + 0.5).to_bits());
                                Val::V(vec![centre(100 + th.lane % 2), centre(200 + th.lane / 2), 0, 0])
                            }
                            storage::INPUT => {
                                let x = match m.builtins.get(var).copied() {
                                    Some(b) if b == builtin::LOCAL_INVOCATION_INDEX || b == builtin::LOCAL_INVOCATION_ID => th.lane,
                                    Some(41) => th.lane % 32,
                                    _ => 0,
                                };
                                match (ix.first(), m.vectors.get(&a[0])) {
                                    (None, Some(&n)) => Val::V([vec![x], vec![0; n as usize - 1]].concat()),
                                    (Some(&i), _) if i > 0 => Val::S(0),
                                    _ => Val::S(x),
                                }
                            }
                            class => panic!("unexpected load from storage class {class}"),
                        }
                    }
                    op::PHI => {
                        let arm = a[2..].chunks(2).find(|c| c[1] == th.prev).expect("phi predecessor");
                        th.env[&arm[0]].clone()
                    }
                    op::ACCESS_CHAIN => {
                        let ix: Vec<u64> = a[3..].iter().map(|&i| s(&th.env, i)).collect();
                        match &th.env[&a[2]] {
                            Val::P(v, base) => Val::P(*v, [base.clone(), ix].concat()),
                            p => panic!("access chain into {p:?}"),
                        }
                    }
                    op::COMPOSITE_CONSTRUCT => Val::V(a[2..].iter().map(|&i| s(&th.env, i)).collect()),
                    op::COMPOSITE_EXTRACT => match &th.env[&a[2]] {
                        Val::V(v) => Val::S(v[a[3] as usize]),
                        v => panic!("extract from {v:?}"),
                    },
                    op::COPY_OBJECT => th.env[&a[2]].clone(),
                    op::BITCAST | op::U_CONVERT => match &th.env[&a[2]] {
                        Val::S(x) => Val::S(mask(*x, m.bits(a[0]))),
                        Val::V(v) => Val::V(v.clone()),
                        p => panic!("bitcast {p:?}"),
                    },
                    op::CONVERT_F_TO_U => Val::S(f32::from_bits(s(&th.env, a[2]) as u32) as u64),
                    op::SELECT => {
                        if s(&th.env, a[2]) != 0 { th.env[&a[3]].clone() } else { th.env[&a[4]].clone() }
                    }
                    op::EXT_INST => {
                        let (x, y) = (s(&th.env, a[4]), s(&th.env, a[5]));
                        Val::S(match a[3] {
                            glsl::U_MIN => x.min(y),
                            glsl::U_MAX => x.max(y),
                            k => panic!("GLSL.std.450 {k}"),
                        })
                    }
                    code => {
                        let (x, y) = (s(&th.env, a[2]), a.get(3).map(|&i| s(&th.env, i)).unwrap_or(0));
                        let w = m.bits(a[0]);
                        let b = |c: bool| u64::from(c);
                        Val::S(mask(
                            match code {
                                op::I_ADD => x.wrapping_add(y),
                                op::I_SUB => x.wrapping_sub(y),
                                op::I_MUL => x.wrapping_mul(y),
                                op::U_DIV => x / y,
                                op::U_MOD => x % y,
                                op::SHIFT_LEFT_LOGICAL => x << y,
                                op::SHIFT_RIGHT_LOGICAL => x >> y,
                                op::BITWISE_AND | op::LOGICAL_AND => x & y,
                                op::BITWISE_OR | op::LOGICAL_OR => x | y,
                                op::BITWISE_XOR => x ^ y,
                                op::LOGICAL_NOT => b(x == 0),
                                op::I_EQUAL | op::LOGICAL_EQUAL => b(x == y),
                                op::I_NOT_EQUAL => b(x != y),
                                op::U_LESS_THAN => b(x < y),
                                op::U_LESS_THAN_EQUAL => b(x <= y),
                                op::U_GREATER_THAN => b(x > y),
                                op::U_GREATER_THAN_EQUAL => b(x >= y),
                                other => panic!("opcode {other} outside spv_io_eval"),
                            },
                            w,
                        ))
                    }
                };
                th.env.insert(a[1], r);
            }
        }
    }
    out
}

/// The pixels of a quad, two in a row, that become helpers when `words` runs with the push words `push`.
pub(crate) fn demoted_pixels(words: &[u32], push: &dyn Fn(u64) -> u32) -> Vec<u64> {
    run(words, &[0, 1, 2, 3], push).demoted
}
