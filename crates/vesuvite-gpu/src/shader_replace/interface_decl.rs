//! The `.interface` sidecar of a replacement and the user data it is bound
//! with: one source for the layer (`shader_replace`) and the replacement
//! oracle (`vesuvite-gpu-vk` `replace_diff.rs`, which includes this file by path),
//! so the two never bind a replacement differently. Depends on `std` and
//! `vesuvite_shader` only.
//!
//! A replacement is compiled against fixed user-data dwords. The console's
//! own words (`Constants`, `Table`) come from the translation or the layout;
//! every host word (`Other(_)`: memory base, view addresses, group base, ...)
//! comes from the sidecar alone, never from the translation, whose host words
//! are the translator's choice and move between translators.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use vesuvite_shader::RootType;
use vesuvite_shader::emit::sites::{RTAS_VIEWS, USER_RTAS};
use vesuvite_shader::emit::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS, UserData};

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `standalone`: the program does not translate; its interface is made from the console
///   layout and this file (`standalone`);
/// - `user <index> <kind>`: user-data dword `index` is the host word `kind`, one of
///   `memory-base`, `view-address <slot> <dword>`, `view-address-hi <slot> <dword>`,
///   `view-bias <slot>`, `group-base`, `structure <k> <slot> <dword>`, `quad-mask`;
/// - `strides` (standalone only): the root SRV `t<SLOT_STRIDES> space1`;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex, `n` from 0 without gaps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Interface {
    pub standalone: bool,
    /// The host words, each `RootType::Other(_)`, in file order.
    pub user: Vec<UserData>,
    pub strides: bool,
    pub samplers: Vec<([u32; 4], bool)>,
}

impl Interface {
    pub fn is_standalone(&self) -> bool {
        self.standalone
    }
}

/// A word the host computes (not the console's root constants or tables).
pub fn is_host_word(root: RootType) -> bool {
    matches!(root, RootType::Other(_))
}

pub fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    parse_interface(&text)
}

pub fn parse_interface(text: &str) -> Result<Interface, String> {
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["standalone"] => f.standalone = true,
            ["user", index, kind @ ..] => {
                let index: u32 = index.parse().map_err(|_| bad("not a decimal user-data dword"))?;
                let u = host_word(index, kind).map_err(|e| bad(&e))?;
                if f.user.iter().any(|p| p.index == index) {
                    return Err(bad(&format!("user-data dword {index} declared twice")));
                }
                if f.user.iter().any(|p| (p.root, p.slot, p.dword) == (u.root, u.slot, u.dword)) {
                    return Err(bad(&format!("the host word {} declared twice", kind.join(" "))));
                }
                f.user.push(u);
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at.parse().map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!("sampler {at} where s{} comes next", f.samplers.len())));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => return Err(bad("the word after the sampler's four is not `compare`")),
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `standalone`, `user <index> <kind>`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    if f.strides && !f.standalone {
        return Err("`strides` without `standalone`: only an interface made from the layout adds root views".into());
    }
    Ok(f)
}

fn host_word(index: u32, kind: &[&str]) -> Result<UserData, String> {
    let num = |w: &str, what: &str| w.parse::<u32>().map_err(|_| format!("{what} `{w}` is not decimal"));
    let slot = |w: &str| u8::try_from(num(w, "root parameter")?).map_err(|_| format!("root parameter {w}"));
    let word = |root: u32, slot: u8, dword: u32| UserData { index, slot, root: RootType::Other(root), dword };
    Ok(match kind {
        ["memory-base"] => word(USER_MEMORY_BASE, 0, 0),
        ["view-address", s, d] => word(USER_VIEW_ADDRESS, slot(s)?, num(d, "dword")?),
        ["view-address-hi", s, d] => word(USER_VIEW_ADDRESS + 1, slot(s)?, num(d, "dword")?),
        ["view-bias", s] => word(USER_VIEW_BIAS, slot(s)?, 0),
        ["group-base"] => word(USER_GROUP_BASE, 0, 0),
        ["structure", k, s, d] => {
            let k = num(k, "structure view")?;
            if k >= u32::from(RTAS_VIEWS) {
                return Err(format!("structure view {k}: there are {RTAS_VIEWS}"));
            }
            word(USER_RTAS + k, slot(s)?, num(d, "dword")?)
        }
        ["quad-mask"] => word(USER_QUAD_MASK, 0, 0),
        _ => {
            return Err(format!(
                "`{}` is not a host word (memory-base, view-address <slot> <dword>, view-address-hi <slot> <dword>, \
                 view-bias <slot>, group-base, structure <k> <slot> <dword>, quad-mask)",
                kind.join(" ")
            ));
        }
    })
}

/// The user data a replacement is bound with: the console's words of `console` (the
/// translation's or the layout's), the host words of its sidecar (none without one) and
/// nothing else, by index. Refused when a sidecar word takes a console word's dword, or when
/// a dword the replacement reads (`reads`, [`user_data_reads`]) is bound to nothing.
pub fn bind_user_data(console: &[UserData], iface: Option<&Interface>, reads: &BTreeSet<u32>) -> Result<Vec<UserData>, String> {
    let mut out: Vec<UserData> = console.iter().copied().filter(|u| !is_host_word(u.root)).collect();
    for &p in iface.map_or(&[][..], |f| f.user.as_slice()) {
        if let Some(u) = out.iter().find(|u| u.index == p.index) {
            return Err(format!(
                "user-data dword {} is the console's ({:?} of root parameter {}) and the sidecar's {:?}",
                p.index, u.root, u.slot, p.root
            ));
        }
        out.push(p);
    }
    out.sort_by_key(|u| u.index);
    let unbound: Vec<u32> = reads.iter().copied().filter(|&r| !out.iter().any(|u| u.index == r)).collect();
    if !unbound.is_empty() {
        return Err(format!(
            "it reads user-data dwords {unbound:?}, which neither the console layout nor its .interface binds"
        ));
    }
    Ok(out)
}

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_COPY_OBJECT: u32 = 83;
const OP_BITCAST: u32 = 124;
const OP_LINE: u32 = 8;
const OP_EXT_INST: u32 = 12;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_IMAGE_WRITE: u32 = 99;
const IMAGE_MASK_AT_5: [u32; 6] = [87, 88, 91, 92, 95, 98];
const IMAGE_MASK_AT_6: [u32; 6] = [89, 90, 93, 94, 96, 97];
const OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u32 = 342;
const GROUP_NON_UNIFORM_REDUCE: std::ops::RangeInclusive<u32> = 349..=364;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;
const SC_UNIFORM: u32 = 2;
const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Clone, Copy)]
struct Place {
    lo: u32,
    hi: u32,
    ty: u32,
    exact: bool,
}

/// The user-data dwords a replacement's DXC SPIR-V (before `remap_dxc_spirv`) reads from its
/// user-data constant buffer (`b0 space0`, set 0 binding 100, or binding 0 as a struct), by
/// every access chain into it: a vector load read only by `OpCompositeExtract` or
/// `OpVectorShuffle` reads the lanes they take; any other read takes its whole range, and a
/// dynamic index the whole array. A use of the buffer the walk does not model is refused.
pub fn user_data_reads(words: &[u32]) -> Result<BTreeSet<u32>, String> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err("not SPIR-V".into());
    }
    let mut insts: Vec<&[u32]> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("malformed instruction at word {i}"));
        }
        insts.push(&words[i..i + wc]);
        i += wc;
    }
    let mut set = HashMap::new();
    let mut binding = HashMap::new();
    let mut stride = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut scalar = HashMap::new();
    let mut vector = HashMap::new();
    let mut array = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut pointer = HashMap::new();
    let mut constant = HashMap::new();
    let mut vars = Vec::new();
    for inst in &insts {
        let op = inst[0] & 0xffff;
        match op {
            OP_DECORATE if inst.len() >= 4 => match inst[2] {
                DEC_DESCRIPTOR_SET => {
                    set.insert(inst[1], inst[3]);
                }
                DEC_BINDING => {
                    binding.insert(inst[1], inst[3]);
                }
                DEC_ARRAY_STRIDE => {
                    stride.insert(inst[1], inst[3]);
                }
                _ => {}
            },
            OP_MEMBER_DECORATE if inst.len() >= 5 && inst[3] == DEC_OFFSET => {
                offsets.insert((inst[1], inst[2]), inst[4]);
            }
            OP_TYPE_INT | OP_TYPE_FLOAT if inst.len() >= 3 => {
                scalar.insert(inst[1], inst[2] / 8);
            }
            OP_TYPE_VECTOR if inst.len() >= 4 => {
                vector.insert(inst[1], (inst[2], inst[3]));
            }
            OP_TYPE_ARRAY if inst.len() >= 4 => {
                array.insert(inst[1], (inst[2], inst[3]));
            }
            OP_TYPE_STRUCT if inst.len() >= 2 => {
                structs.insert(inst[1], inst[2..].to_vec());
            }
            OP_TYPE_POINTER if inst.len() >= 4 => {
                pointer.insert(inst[1], (inst[2], inst[3]));
            }
            OP_CONSTANT if inst.len() >= 4 => {
                constant.insert(inst[2], inst[3]);
            }
            OP_VARIABLE if inst.len() >= 4 => vars.push((inst[1], inst[2], inst[3])),
            _ => {}
        }
    }
    let size = |ty: u32| -> Result<u32, String> { type_size(ty, &scalar, &vector, &array, &structs, &stride, &offsets, &constant) };
    let ud = vars.iter().find_map(|&(ptr_ty, id, sc)| {
        let &(psc, pointee) = pointer.get(&ptr_ty)?;
        let is_struct = structs.contains_key(&pointee);
        let at = (set.get(&id).copied()?, binding.get(&id).copied()?);
        (sc == SC_UNIFORM && psc == SC_UNIFORM && is_struct && (at == (0, 100) || at == (0, 0))).then_some((id, pointee))
    });
    let mut reads = BTreeSet::new();
    let Some((ud, ud_ty)) = ud else {
        return Ok(reads);
    };
    let mut places: HashMap<u32, Place> = HashMap::new();
    places.insert(ud, Place { lo: 0, hi: size(ud_ty)?, ty: ud_ty, exact: true });
    let mut loads: HashMap<u32, Place> = HashMap::new();
    let body = || insts.iter().skip_while(|inst| inst[0] & 0xffff != OP_FUNCTION);
    for inst in body() {
        let op = inst[0] & 0xffff;
        match op {
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN if inst.len() >= 4 && places.contains_key(&inst[3]) => {
                let mut p = places[&inst[3]];
                for &ix in &inst[4..] {
                    let k = constant.get(&ix).copied();
                    if let Some(members) = structs.get(&p.ty) {
                        let k = k.ok_or("a dynamic struct member index into the user data")?;
                        let m = *members.get(k as usize).ok_or("a struct member out of range in the user data")?;
                        let off = *offsets.get(&(p.ty, k)).ok_or("a user-data struct member without an offset")?;
                        p = Place { lo: p.lo + off, hi: p.lo + off + size(m)?, ty: m, exact: p.exact };
                    } else if let Some(&(elem, len)) = array.get(&p.ty) {
                        let es = stride.get(&p.ty).copied().map_or_else(|| size(elem), Ok)?;
                        if k.is_some_and(|k| constant.get(&len).is_none_or(|&len| k >= len)) {
                            return Err("a constant index past the end of a user-data array".into());
                        }
                        p = match k {
                            Some(k) if p.exact => Place { lo: p.lo + k * es, hi: p.lo + k * es + size(elem)?, ty: elem, exact: true },
                            _ => Place { lo: p.lo, hi: p.hi, ty: elem, exact: false },
                        };
                    } else if let Some(&(comp, _)) = vector.get(&p.ty) {
                        let cs = size(comp)?;
                        p = match k {
                            Some(k) if p.exact => Place { lo: p.lo + k * cs, hi: p.lo + (k + 1) * cs, ty: comp, exact: true },
                            _ => Place { lo: p.lo, hi: p.hi, ty: comp, exact: false },
                        };
                    } else {
                        return Err(format!("an access chain into user-data type %{}", p.ty));
                    }
                }
                places.insert(inst[2], p);
            }
            OP_LOAD if inst.len() >= 4 && places.contains_key(&inst[3]) => {
                loads.insert(inst[2], places[&inst[3]]);
            }
            _ => {
                if id_operands(inst).any(|w| places.contains_key(&w)) {
                    return Err(format!("the user data is used by opcode {op}, which the walk does not model"));
                }
            }
        }
    }
    let mut whole: BTreeSet<u32> = BTreeSet::new();
    let mut lanes: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    // A value that is a load's lanes as they are (a bitcast or copy to as many lanes as wide).
    let mut alias: HashMap<u32, u32> = loads.keys().map(|&id| (id, id)).collect();
    let lanes_of_type = |ty: u32| vector.get(&ty).and_then(|&(c, n)| Some((size(c).ok()?, n)));
    for inst in body() {
        let op = inst[0] & 0xffff;
        let root = |k: usize| inst.get(k).and_then(|w| alias.get(w)).copied();
        match op {
            OP_BITCAST | OP_COPY_OBJECT if inst.len() == 4 && root(3).is_some() => {
                let load = root(3).expect("checked");
                if lanes_of_type(inst[1]).is_some() && lanes_of_type(inst[1]) == lanes_of_type(loads[&load].ty) {
                    alias.insert(inst[2], load);
                } else {
                    whole.insert(load);
                }
            }
            OP_COMPOSITE_EXTRACT if inst.len() == 5 && root(3).is_some() => {
                lanes.entry(root(3).expect("checked")).or_default().insert(inst[4]);
            }
            OP_VECTOR_SHUFFLE if inst.len() >= 5 => {
                let first = root(3).and_then(|l| vector.get(&loads[&l].ty)).map(|&(_, n)| n);
                for (src, load) in [(0, root(3)), (1, root(4))] {
                    let Some(load) = load else { continue };
                    let Some(n1) = first else {
                        whole.insert(load);
                        continue;
                    };
                    for &c in inst[5..].iter().filter(|&&c| c != u32::MAX) {
                        let lane = if src == 0 { (c < n1).then_some(c) } else { c.checked_sub(n1) };
                        if let Some(lane) = lane {
                            lanes.entry(load).or_default().insert(lane);
                        }
                    }
                }
            }
            _ => whole.extend(id_operands(inst).filter_map(|w| alias.get(&w).copied())),
        }
    }
    for (id, p) in &loads {
        let lanes_of = lanes.get(id).filter(|_| p.exact && !whole.contains(id)).zip(vector.get(&p.ty));
        let ranges: Vec<(u32, u32)> = match lanes_of {
            Some((ls, &(comp, _))) => {
                let cs = size(comp)?;
                ls.iter().map(|&l| (p.lo + l * cs, p.lo + (l + 1) * cs)).collect()
            }
            None if whole.contains(id) || lanes.contains_key(id) => vec![(p.lo, p.hi)],
            None => Vec::new(),
        };
        for (lo, hi) in ranges {
            reads.extend(lo / 4..hi.div_ceil(4));
        }
    }
    Ok(reads)
}

/// The words of a function-body instruction that may name an id: all but its opcode and the
/// literals of the instructions that carry them (a literal is never taken for a use).
fn id_operands<'a>(inst: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
    let op = inst[0] & 0xffff;
    let at = |k: &'a [usize]| k.iter().filter_map(|&k| inst.get(k).copied()).collect::<Vec<_>>();
    let from = |k: usize| inst.get(k..).unwrap_or_default().to_vec();
    let skip = |lit: usize| inst.iter().enumerate().skip(1).filter(|&(k, _)| k != lit).map(|(_, &w)| w).collect::<Vec<_>>();
    let ids = match op {
        OP_LINE | OP_LOOP_MERGE | OP_SELECTION_MERGE => Vec::new(),
        OP_EXT_INST => from(5),
        OP_COMPOSITE_EXTRACT => at(&[3]),
        OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => at(&[3, 4]),
        OP_LOAD => at(&[3]),
        OP_STORE | OP_COPY_MEMORY => at(&[1, 2]),
        OP_BRANCH_CONDITIONAL | OP_SWITCH => at(&[1]),
        OP_VARIABLE => at(&[4]),
        OP_FUNCTION => Vec::new(),
        OP_IMAGE_WRITE => skip(4),
        op if IMAGE_MASK_AT_5.contains(&op) => skip(5),
        op if IMAGE_MASK_AT_6.contains(&op) => skip(6),
        op if op == OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT || GROUP_NON_UNIFORM_REDUCE.contains(&op) => skip(4),
        _ => from(1),
    };
    ids.into_iter()
}

#[allow(clippy::too_many_arguments)]
fn type_size(
    ty: u32,
    scalar: &HashMap<u32, u32>,
    vector: &HashMap<u32, (u32, u32)>,
    array: &HashMap<u32, (u32, u32)>,
    structs: &HashMap<u32, Vec<u32>>,
    stride: &HashMap<u32, u32>,
    offsets: &HashMap<(u32, u32), u32>,
    constant: &HashMap<u32, u32>,
) -> Result<u32, String> {
    let rec = |t: u32| type_size(t, scalar, vector, array, structs, stride, offsets, constant);
    if let Some(&s) = scalar.get(&ty) {
        return Ok(s);
    }
    if let Some(&(comp, n)) = vector.get(&ty) {
        return Ok(rec(comp)? * n);
    }
    if let Some(&(elem, len)) = array.get(&ty) {
        let len = *constant.get(&len).ok_or("a user-data array without a constant length")?;
        let es = stride.get(&ty).copied().map_or_else(|| rec(elem), Ok)?;
        return Ok(es * len);
    }
    if let Some(members) = structs.get(&ty) {
        let mut end = 0;
        for (k, &m) in members.iter().enumerate() {
            let off = *offsets.get(&(ty, k as u32)).ok_or("a user-data struct member without an offset")?;
            end = end.max(off + rec(m)?);
        }
        return Ok(end);
    }
    Err(format!("user-data type %{ty} has no size the walk knows"))
}
