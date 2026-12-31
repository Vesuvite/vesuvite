/// A one-invocation interpreter of the entry function and its callees, for the straight-line and selection code memory
/// lowering emits; it records every storage-buffer and physical-address access so tests prove which words are touched.
use super::super::super::types::{glsl, op, storage};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
enum Val {
    S(u64),
    V(Vec<u64>),
    P(Ptr),
}

#[derive(Clone, Debug, PartialEq)]
enum Ptr {
    Chain(u32, Vec<u64>),
    Psb(u64),
}

/// The host state one invocation sees.
pub struct Host<'h> {
    /// `LocalInvocationId.x` and its other components zero.
    pub lane: u64,
    /// Push-constant dword `i`.
    pub push: &'h dyn Fn(u64) -> u32,
    /// The mapped dword at a physical byte address; `None` faults the run.
    pub psb: &'h dyn Fn(u64) -> Option<u32>,
    /// The null view slot, whose every read returns zero (`nullDescriptor`).
    pub null: u64,
    /// Dwords in set-0 storage-buffer slot `s`, or its texels where it is a texel buffer.
    pub len: &'h dyn Fn(u64) -> u64,
    /// The word at dword `i` of slot `s`.
    pub word: &'h dyn Fn(u64, u64) -> u32,
    /// D3 host: `robustBufferAccess2` zeroes a read past a view of at most `D3_OOB_SENTINEL_DWORD` dwords, and any
    /// dword index whose 32-bit byte offset would wrap faults the run.
    pub rba2: bool,
}

/// Every set-0 storage-buffer read `(slot, dword)` and write `(slot, dword, value)` in program order.
#[derive(Default, Debug)]
pub struct Trace {
    pub reads: Vec<(u64, u64)>,
    pub writes: Vec<(u64, u64, u32)>,
    /// The set-0 slots whose length was asked.
    pub lengths: Vec<u64>,
    /// Every 32-bit store by physical address, `(address, value)`.
    pub stores: Vec<(u64, u32)>,
}

struct Module {
    insts: Vec<(u16, Vec<u32>)>,
    consts: HashMap<u32, Val>,
    ints: HashMap<u32, u32>,
    vectors: HashMap<u32, u32>,
    vec_elems: HashMap<u32, u32>,
    builtins: HashMap<u32, u32>,
    vars: HashMap<u32, u32>,
    functions: HashMap<u32, usize>,
    entry: u32,
}

fn mask(v: u64, bits: u32) -> u64 {
    if bits >= 64 { v } else { v & ((1u64 << bits) - 1) }
}

impl Module {
    fn parse(words: &[u32]) -> Self {
        let insts = super::super::super::helpers::fixture::insts(&words[5..]);
        let mut m = Module {
            insts,
            consts: HashMap::new(),
            ints: HashMap::new(),
            vectors: HashMap::new(),
            vec_elems: HashMap::new(),
            builtins: HashMap::new(),
            vars: HashMap::new(),
            functions: HashMap::new(),
            entry: 0,
        };
        for (i, (o, a)) in m.insts.iter().enumerate() {
            match *o {
                op::ENTRY_POINT => m.entry = a[1],
                op::DECORATE if a[1] == 11 => {
                    m.builtins.insert(a[0], a[2]);
                }
                op::TYPE_INT | op::TYPE_FLOAT => {
                    m.ints.insert(a[0], a[1]);
                }
                op::TYPE_BOOL => {
                    m.ints.insert(a[0], 1);
                }
                op::TYPE_VECTOR => {
                    m.vectors.insert(a[0], a[2]);
                    m.vec_elems.insert(a[0], a[1]);
                }
                op::CONSTANT => {
                    let hi = a.get(3).map_or(0, |&h| u64::from(h) << 32);
                    m.consts.insert(a[1], Val::S(u64::from(a[2]) | hi));
                }
                op::CONSTANT_TRUE => {
                    m.consts.insert(a[1], Val::S(1));
                }
                op::CONSTANT_FALSE | op::CONSTANT_NULL => {
                    let zero = m.vectors.get(&a[0]).map_or(Val::S(0), |&n| Val::V(vec![0; n as usize]));
                    m.consts.insert(a[1], zero);
                }
                op::VARIABLE => {
                    m.vars.insert(a[1], a[2]);
                    m.consts.insert(a[1], Val::P(Ptr::Chain(a[1], Vec::new())));
                }
                op::FUNCTION => {
                    m.functions.insert(a[1], i);
                }
                _ => {}
            }
        }
        m
    }

    fn bits(&self, ty: u32) -> u32 {
        self.ints.get(&ty).copied().unwrap_or(32)
    }

    fn call(&self, h: &Host, t: &mut Trace, f: u32, args: &[Val], texel: Option<[u32; 4]>) -> Option<Val> {
        let start = self.functions[&f];
        let mut env = self.consts.clone();
        let mut at = start + 1;
        let mut params = args.iter();
        while self.insts[at].0 == op::FUNCTION_PARAMETER {
            env.insert(self.insts[at].1[1], params.next().expect("argument").clone());
            at += 1;
        }
        let labels: HashMap<u32, usize> = self.insts[at..]
            .iter()
            .enumerate()
            .take_while(|(_, (o, _))| *o != op::FUNCTION_END)
            .filter(|(_, (o, _))| *o == op::LABEL)
            .map(|(i, (_, a))| (a[0], at + i))
            .collect();
        let (mut cur, mut prev) = (0, 0);
        let s = |env: &HashMap<u32, Val>, id: u32| match env.get(&id) {
            Some(Val::S(v)) => *v,
            other => panic!("%{id} is no scalar: {other:?}"),
        };
        loop {
            let (o, a) = &self.insts[at];
            at += 1;
            let r = match *o {
                op::LABEL => {
                    cur = a[0];
                    continue;
                }
                op::SELECTION_MERGE | op::LOOP_MERGE | op::CONTROL_BARRIER => continue,
                op::BRANCH => {
                    (prev, at) = (cur, labels[&a[0]]);
                    continue;
                }
                op::BRANCH_CONDITIONAL => {
                    let to = if s(&env, a[0]) != 0 { a[1] } else { a[2] };
                    (prev, at) = (cur, labels[&to]);
                    continue;
                }
                op::RETURN => return None,
                op::RETURN_VALUE => return Some(env[&a[0]].clone()),
                op::STORE => {
                    let v = s(&env, a[1]) as u32;
                    match &env[&a[0]] {
                        Val::P(Ptr::Chain(var, ix)) if self.vars[var] == storage::STORAGE_BUFFER => {
                            assert!(ix[0] == h.null || ix[2] < (h.len)(ix[0]), "store past slot {} dword {}", ix[0], ix[2]);
                            t.writes.push((ix[0], ix[2], v));
                        }
                        Val::P(Ptr::Psb(address)) => t.stores.push((*address, v)),
                        p => panic!("store through {p:?}"),
                    }
                    continue;
                }
                op::PHI => {
                    let arm = a[2..].chunks(2).find(|c| c[1] == prev).expect("phi arm of the predecessor");
                    env[&arm[0]].clone()
                }
                op::LOAD => self.load(h, t, &env[&a[2]], a[0]),
                op::ATOMIC_I_ADD | op::ATOMIC_EXCHANGE | op::ATOMIC_AND | op::ATOMIC_OR => match &env[&a[2]] {
                    Val::P(Ptr::Chain(var, ix)) if self.vars[var] == storage::STORAGE_BUFFER => {
                        assert!(ix[0] == h.null || ix[2] < (h.len)(ix[0]), "atomic past slot {} dword {}", ix[0], ix[2]);
                        t.writes.push((ix[0], ix[2], s(&env, a[5]) as u32));
                        Val::S(u64::from((h.word)(ix[0], ix[2])))
                    }
                    p => panic!("atomic through {p:?}"),
                },
                op::ACCESS_CHAIN => {
                    let ix: Vec<u64> = a[3..].iter().map(|&i| s(&env, i)).collect();
                    match &env[&a[2]] {
                        Val::P(Ptr::Chain(v, base)) => Val::P(Ptr::Chain(*v, [base.clone(), ix].concat())),
                        // The one member of a block lies where the block does.
                        Val::P(Ptr::Psb(address)) if ix == [0] => Val::P(Ptr::Psb(*address)),
                        p => panic!("access chain into {p:?}"),
                    }
                }
                op::ARRAY_LENGTH => match &env[&a[2]] {
                    Val::P(Ptr::Chain(_, ix)) if ix.len() == 1 => {
                        t.lengths.push(ix[0]);
                        Val::S(if ix[0] == h.null { 0 } else { (h.len)(ix[0]) })
                    }
                    p => panic!("array length of {p:?}"),
                },
                op::CONVERT_U_TO_PTR => Val::P(Ptr::Psb(s(&env, a[2]))),
                op::FUNCTION_CALL => {
                    let args: Vec<Val> = a[3..].iter().map(|i| env[i].clone()).collect();
                    self.call(h, t, a[2], &args, texel).expect("call result")
                }
                // A texel buffer has as many texels as its slot has dwords.
                op::IMAGE_QUERY_SIZE => Val::S((h.len)(s(&env, a[2]))),
                op::IMAGE_FETCH => {
                    let tx = texel.expect("OpImageFetch without host texel");
                    Val::V(tx.into_iter().map(u64::from).collect())
                }
                op::COMPOSITE_CONSTRUCT => Val::V(a[2..].iter().map(|&i| s(&env, i)).collect()),
                op::COMPOSITE_EXTRACT => match &env[&a[2]] {
                    Val::V(v) => Val::S(v[a[3] as usize]),
                    v => panic!("extract from {v:?} = {:?}", self.insts.iter().find(|(_, x)| x.get(1) == Some(&a[2]))),
                },
                op::COPY_OBJECT => env[&a[2]].clone(),
                op::BITCAST | op::U_CONVERT => match &env[&a[2]] {
                    Val::V(v) if self.vectors.contains_key(&a[0]) => Val::V(v.clone()),
                    Val::V(v) if v.len() == 2 => {
                        let shift = if self.bits(a[0]) == 32 { 16 } else { 32 };
                        Val::S(v[0] | v[1] << shift)
                    }
                    Val::S(x) if self.vectors.contains_key(&a[0]) => {
                        let eb = self.vec_elems.get(&a[0]).map_or(32, |&e| self.bits(e));
                        let n = self.vectors[&a[0]];
                        Val::V((0..u64::from(n)).map(|k| mask(x >> (k * u64::from(eb)), eb)).collect())
                    }
                    Val::S(x) => Val::S(mask(*x, self.bits(a[0]))),
                    v => panic!("convert {v:?}"),
                },
                op::F_CONVERT => {
                    let x = s(&env, a[2]);
                    Val::S(if self.bits(a[0]) == 16 {
                        super::super::half_memory_tests::convert_to_half(x as u32, super::super::half_memory_tests::Host::Rte)
                    } else {
                        super::super::half_memory_tests::half_to_f32_bits(x)
                    })
                }
                op::SELECT => {
                    if s(&env, a[2]) != 0 { env[&a[3]].clone() } else { env[&a[4]].clone() }
                }
                op::U_MUL_EXTENDED => {
                    let p = s(&env, a[2]) * s(&env, a[3]);
                    Val::V(vec![p & 0xffff_ffff, p >> 32])
                }
                super::super::OP_BIT_FIELD_U_EXTRACT => {
                    let (x, at, count) = (s(&env, a[2]), s(&env, a[3]), s(&env, a[4]));
                    Val::S((x >> at) & ((1u64 << count) - 1))
                }
                op::EXT_INST => match a[3] {
                    glsl::U_MIN => Val::S(s(&env, a[4]).min(s(&env, a[5]))),
                    glsl::U_MAX => Val::S(s(&env, a[4]).max(s(&env, a[5]))),
                    58 => match &env[&a[4]] {
                        // PackHalf2x16: model RTNE (NVIDIA behavior) so accidental use fails RTZ tests.
                        Val::V(v) if v.len() == 2 => {
                            let lo = super::super::half_memory_tests::convert_to_half(v[0] as u32, super::super::half_memory_tests::Host::Rte);
                            let hi = super::super::half_memory_tests::convert_to_half(v[1] as u32, super::super::half_memory_tests::Host::Rte);
                            Val::S(lo | (hi << 16))
                        }
                        other => panic!("PackHalf2x16 operand {other:?}"),
                    },
                    k => panic!("GLSL.std.450 {k}"),
                },
                code => {
                    let (x, y) = (s(&env, a[2]), a.get(3).map(|&i| s(&env, i)).unwrap_or(0));
                    let w = self.bits(a[0]);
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
                            op::NOT => !x,
                            op::LOGICAL_NOT => b(x == 0),
                            op::I_EQUAL | op::LOGICAL_EQUAL => b(x == y),
                            op::I_NOT_EQUAL => b(x != y),
                            op::U_LESS_THAN => b(x < y),
                            op::U_LESS_THAN_EQUAL => b(x <= y),
                            op::U_GREATER_THAN => b(x > y),
                            op::U_GREATER_THAN_EQUAL => b(x >= y),
                            other => panic!("opcode {other} outside the evaluator"),
                        },
                        w,
                    ))
                }
            };
            env.insert(a[1], r);
        }
    }

    fn load(&self, h: &Host, t: &mut Trace, p: &Val, ty: u32) -> Val {
        match p {
            Val::P(Ptr::Psb(addr)) => {
                let word = |k: u64| u64::from((h.psb)(addr + 4 * k).unwrap_or_else(|| panic!("unmapped physical read at {:#x}", addr + 4 * k)));
                match self.ints.get(&ty) {
                    Some(64) => Val::S(word(0) | word(1) << 32),
                    Some(_) => Val::S(word(0)),
                    None => Val::V((0..u64::from(self.vectors.get(&ty).copied().unwrap_or(2))).map(word).collect()),
                }
            }
            Val::P(Ptr::Chain(var, ix)) => match self.vars[var] {
                storage::INPUT => {
                    // LocalInvocationId, LocalInvocationIndex, SubgroupLocalInvocationId; any other builtin is zero.
                    let x = match self.builtins.get(var) {
                        Some(27 | 29) => h.lane,
                        Some(41) => h.lane % 32,
                        _ => 0,
                    };
                    match (ix.first(), self.vectors.get(&ty)) {
                        (None, Some(&n)) => Val::V([vec![x], vec![0; n as usize - 1]].concat()),
                        (Some(&i), _) if i > 0 => Val::S(0),
                        _ => Val::S(x),
                    }
                }
                storage::PUSH_CONSTANT => Val::S(u64::from((h.push)(ix[1]))),
                storage::UNIFORM_CONSTANT => Val::S(ix.first().copied().unwrap_or(0)),
                storage::STORAGE_BUFFER => match self.vectors.get(&ty) {
                    // An aliased `uvec{n}` view: element `ix[2]` holds dwords `n * ix[2]..`, each bounded alone.
                    Some(&n) => Val::V((0..u64::from(n)).map(|k| Self::ssbo_dword(h, t, ix[0], u64::from(n) * ix[2] + k)).collect()),
                    None => Val::S(Self::ssbo_dword(h, t, ix[0], ix[2])),
                },
                class => panic!("load from storage class {class}"),
            },
            v => panic!("load through {v:?}"),
        }
    }

    /// Dword `i` of set-0 slot `slot`, recorded as read; an RBA2 host zeroes it past the view.
    fn ssbo_dword(h: &Host, t: &mut Trace, slot: u64, i: u64) -> u64 {
        t.reads.push((slot, i));
        if h.rba2 {
            assert!(i < 1 << 30, "slot {slot} dword {i}: its byte offset wraps 32 bits");
        }
        if slot == h.null {
            return 0;
        }
        if h.rba2 {
            let len = (h.len)(slot);
            assert!(len <= u64::from(super::super::super::super::contracts::D3_OOB_SENTINEL_DWORD), "slot {slot} range {len} past the D3 cap");
            if i >= len {
                return 0;
            }
        }
        assert!(i < (h.len)(slot), "read past slot {slot}: dword {i} of {}", (h.len)(slot));
        u64::from((h.word)(slot, i))
    }
}

/// Run the entry point of `words` for one invocation of `h`.
pub fn run(words: &[u32], h: &Host) -> Trace {
    let m = Module::parse(words);
    let mut t = Trace::default();
    m.call(h, &mut t, m.entry, &[], None);
    t
}

/// Run the entry point of `words` for one invocation of `h`, returning `texel` for `OpImageFetch`.
pub fn run_with_image_fetch(words: &[u32], h: &Host, texel: [u32; 4]) -> Trace {
    let m = Module::parse(words);
    let mut t = Trace::default();
    m.call(h, &mut t, m.entry, &[], Some(texel));
    t
}
