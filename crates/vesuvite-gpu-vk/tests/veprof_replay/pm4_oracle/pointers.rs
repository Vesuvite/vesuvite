//! Which user data native scalar code forms addresses from, and how far its loads reach.
//!
//! A forward fixpoint over the scalar registers. It proves nothing about values in vector registers, so every access it
//! cannot bound is reported by name instead of assumed safe.

use std::collections::{BTreeMap, BTreeSet};

use vesuvite_shader::gfx10::{self, Encoding, Fields, Instruction, Operand};
use vesuvite_shader::{RootParam, RootType};

use super::descriptors::CBV_ROW_BYTES;
use super::program::NativeLaunch;

/// What a scalar register holds, as far as address formation goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tag {
    Const(u32),
    /// User-data dword `dword` plus `offset` bytes, `None` for an offset or OR-ed bits that are not one constant.
    User { dword: u8, offset: Option<i32> },
    /// An address inside the program: the byte offset of the low half, `None` when it is not one constant.
    Pc(Option<i32>),
    /// Loaded from a descriptor table or heap, `None` when paths load through different pointers.
    Descriptor(Option<TableWord>),
    /// Loaded from any other memory.
    Data,
    /// Never written on any path so far: the dispatch leaves it undefined, so a correct program does not read it.
    Unset,
    Other,
}

/// A dword of the table or heap behind the pointer in user-data dword `pointer`, at `byte` when that is one constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TableWord {
    pub pointer: u8,
    pub byte: Option<u32>,
}

impl Tag {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (Self::Unset, x) | (x, Self::Unset) => x,
            // A null descriptor is all zero words.
            (d @ Self::Descriptor(_), Self::Const(0)) | (Self::Const(0), d @ Self::Descriptor(_)) => d,
            (Self::Descriptor(Some(a)), Self::Descriptor(Some(b))) if a.pointer == b.pointer => {
                Self::Descriptor(Some(TableWord { pointer: a.pointer, byte: None }))
            }
            (Self::Descriptor(_), Self::Descriptor(_)) => Self::Descriptor(None),
            (Self::User { dword: a, .. }, Self::User { dword: b, .. }) if a == b => Self::User { dword: a, offset: None },
            (Self::Pc(_), Self::Pc(_)) => Self::Pc(None),
            _ => Self::Other,
        }
    }

    const fn is_address(self) -> bool {
        matches!(self, Self::User { .. } | Self::Pc(_))
    }

    /// The address with `f` applied to its offset.
    fn moved(self, f: impl FnOnce(i32) -> Option<i32>) -> Self {
        match self {
            Self::User { dword, offset } => Self::User { dword, offset: offset.and_then(f) },
            Self::Pc(offset) => Self::Pc(offset.and_then(f)),
            other => other,
        }
    }
}

/// The scalar registers before one instruction.
#[derive(Clone, Copy)]
pub struct Sgprs {
    tags: [Tag; 128],
    /// The user SGPRs that some path left as the dispatch set them.
    entry: u32,
}

impl Sgprs {
    pub fn tag(&self, code: u8) -> Tag {
        self.tags[usize::from(code)]
    }

    fn read(&self, o: &Operand, dword: u8) -> Tag {
        match *o {
            Operand::Scalar { code: gfx10::NULL, .. } => Tag::Const(0),
            Operand::Scalar { code, .. } => self.tags[usize::from(code + dword)],
            Operand::Const(c @ 128..=192) if dword == 0 => Tag::Const(u32::from(c) - 128),
            Operand::Const(128..=192) => Tag::Const(0),
            Operand::Const(c @ 193..=208) => Tag::Const((192 - i32::from(c)) as u32),
            Operand::Literal(v) if dword == 0 => Tag::Const(v),
            _ => Tag::Other,
        }
    }

    fn write(&mut self, o: &Option<Operand>, value: impl Fn(u8) -> Tag) {
        if let Some(Operand::Scalar { code, dwords }) = *o {
            for d in 0..dwords.min(128 - code) {
                self.tags[usize::from(code + d)] = value(d);
                self.entry &= !1u32.checked_shl((code + d).into()).unwrap_or(0);
            }
        }
    }

    fn join(&mut self, other: &Self) -> bool {
        let before = (self.entry, self.tags);
        self.entry |= other.entry;
        for (a, b) in self.tags.iter_mut().zip(&other.tags) {
            *a = a.join(*b);
        }
        before != (self.entry, self.tags)
    }
}

/// Whether the destination of scalar instruction `name` is an operand too.
fn reads_destination(name: &str) -> bool {
    ["s_addk", "s_mulk", "s_cmov", "s_bitset"].iter().any(|p| name.starts_with(p))
}

/// Every scalar register range `fields` reads.
fn scalar_sources(name: &str, fields: &Fields) -> Vec<Operand> {
    match fields {
        Fields::Sop { dst, src, .. } => src.iter().chain(dst.iter().filter(|_| reads_destination(name))).copied().collect(),
        Fields::Smem { base, soffset, .. } => vec![*base, *soffset],
        Fields::Valu(v) => v.src.clone(),
        Fields::Buffer { rsrc, soffset, .. } => vec![*rsrc, *soffset],
        Fields::Image { rsrc, sampler, .. } => std::iter::once(*rsrc).chain(*sampler).collect(),
        Fields::Flat { saddr, .. } => saddr.iter().copied().collect(),
        _ => Vec::new(),
    }
}

/// The parameter whose user SGPRs hold user-data dword `dword`.
pub fn param_at(layout: &[RootParam], dword: u8) -> Option<&RootParam> {
    let at = u32::from(dword);
    layout.iter().find(|p| p.sgprs > 0 && (u32::from(p.user_data)..u32::from(p.user_data) + p.sgprs).contains(&at))
}

/// Whether `dword` is the 32-bit address of a descriptor table or heap.
pub fn is_heap_pointer(layout: &[RootParam], dword: u8) -> bool {
    param_at(layout, dword)
        .is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap))
}

/// A program's reachable code with the scalar registers before each instruction, over all paths.
pub struct Flow {
    pub code: Vec<Instruction>,
    states: Vec<Option<Sgprs>>,
}

impl Flow {
    pub fn of(machine_code: &[u8], wave64: bool, user_sgprs: u8, layout: &[RootParam]) -> Result<Self, String> {
        let code = gfx10::decode(machine_code).map_err(|e| e.to_string())?;
        let mut entry = Sgprs { tags: [Tag::Unset; 128], entry: (1 << user_sgprs) - 1 };
        for dword in 0..user_sgprs {
            entry.tags[usize::from(dword)] = Tag::User { dword, offset: Some(0) };
        }
        let mut states = vec![None; code.len()];
        let mut work = Vec::new();
        if let Some(first) = states.first_mut() {
            *first = Some(entry);
            work.push(0);
        }
        while let Some(i) = work.pop() {
            let mut s = states[i].expect("a queued instruction has a state");
            step(&mut s, &code[i], wave64, layout);
            for t in successors(&code, i)? {
                let changed = match &mut states[t] {
                    None => {
                        states[t] = Some(s);
                        true
                    }
                    Some(old) => old.join(&s),
                };
                if changed {
                    work.push(t);
                }
            }
        }
        Ok(Self { code, states })
    }

    pub fn iter(&self) -> impl Iterator<Item = (&Instruction, &Sgprs)> {
        self.code.iter().zip(&self.states).filter_map(|(i, s)| Some((i, s.as_ref()?)))
    }
}

/// `offset` plus the scalar offset operand, where that is a constant.
fn constant_offset(soffset: Tag, offset: i32) -> Option<i32> {
    match soffset {
        Tag::Const(c) => offset.checked_add(c as i32),
        _ => None,
    }
}

fn step(s: &mut Sgprs, inst: &Instruction, wave64: bool, layout: &[RootParam]) {
    let name = inst.name().unwrap_or_default();
    let before = *s;
    match &inst.fields(wave64) {
        Fields::Sop { dst, src, imm } => match name {
            "s_mov_b32" | "s_mov_b64" => s.write(dst, |d| before.read(&src[0], d)),
            "s_cselect_b32" | "s_cselect_b64" => s.write(dst, |d| before.read(&src[0], d).join(before.read(&src[1], d))),
            "s_movk_i32" => s.write(dst, |_| imm.map_or(Tag::Other, |v| Tag::Const(i32::from(v as i16) as u32))),
            "s_getpc_b64" => s.write(dst, |_| Tag::Pc(i32::try_from(inst.offset + 4).ok())),
            "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (before.read(&src[0], 0), before.read(&src[1], 0));
                let subtract = name.starts_with("s_sub");
                let by = |t: Tag| match t {
                    Tag::Const(c) => Some(c as i32),
                    _ => None,
                };
                let sum = match (a.is_address(), b.is_address()) {
                    (true, false) => a.moved(|o| if subtract { o.checked_sub(by(b)?) } else { o.checked_add(by(b)?) }),
                    (false, true) if !subtract => b.moved(|o| o.checked_add(by(a)?)),
                    _ => Tag::Other,
                };
                s.write(dst, |_| sum);
            }
            // The carry into an address's high half, and `V#` bits over it.
            "s_addc_u32" | "s_subb_u32" | "s_or_b32" => {
                let (a, b) = (before.read(&src[0], 0), before.read(&src[1], 0));
                let high = match (a, b) {
                    (Tag::Const(x), Tag::Const(y)) if name == "s_or_b32" => Tag::Const(x | y),
                    (a, b) if a.is_address() && !b.is_address() => a.moved(|_| None),
                    (a, b) if b.is_address() && !a.is_address() => b.moved(|_| None),
                    _ => Tag::Other,
                };
                s.write(dst, |_| high);
            }
            _ => s.write(dst, |_| Tag::Other),
        },
        Fields::Smem { data, base, offset, soffset, .. } => {
            let pointer = match (base, before.read(base, 0)) {
                (Operand::Scalar { dwords: 2, .. }, Tag::User { dword, offset }) if is_heap_pointer(layout, dword) => Some((dword, offset)),
                _ => None,
            };
            let added = constant_offset(before.read(soffset, 0), *offset);
            let first = pointer.and_then(|(_, at)| u32::try_from(at?.checked_add(added?)?).ok());
            s.write(data, |d| match pointer {
                Some((pointer, _)) => Tag::Descriptor(Some(TableWord { pointer, byte: first.map(|b| b + 4 * u32::from(d)) })),
                None => Tag::Data,
            });
        }
        Fields::Valu(v) => {
            s.write(&v.dst, |_| Tag::Other);
            s.write(&v.carry, |_| Tag::Other);
        }
        _ => {}
    }
}

/// The instruction indices control may reach after instruction `i`; refuses what the decoder does not follow.
fn successors(code: &[Instruction], i: usize) -> Result<Vec<usize>, String> {
    let inst = &code[i];
    let name = inst.name().unwrap_or_default();
    let refuse = |why: &str| format!("{name} at {:#x}: {why}", inst.offset);
    let next = (inst.offset + 4 * inst.words.len()) as i64;
    let at = |offset: i64| {
        let found = usize::try_from(offset).ok().and_then(|o| code.binary_search_by_key(&o, |x| x.offset).ok());
        found.ok_or_else(|| refuse(&format!("continues at {offset:#x}, which is not decoded")))
    };
    let branch = || at(next + 4 * i64::from(inst.words[0] as u16 as i16));
    Ok(match name {
        "s_endpgm" => vec![],
        "s_branch" => vec![branch()?],
        "s_setpc_b64" => vec![at(far_jump(&code[..=i]).ok_or_else(|| refuse("is no far jump"))?)?],
        "s_endpgm_saved" | "s_endpgm_ordered_ps_done" | "s_code_end" | "s_call_b64" | "s_swappc_b64" | "s_rfe_b64" => {
            return Err(refuse("does not end or continue a compute program"));
        }
        n if n.starts_with("s_cbranch") => vec![branch()?, at(next)?],
        _ => vec![at(next)?],
    })
}

/// Where the compiler's far jump ending `run` goes: `s_getpc_b64`, `s_add_u32` or `s_sub_u32` of a literal, the carry, `s_setpc_b64`.
fn far_jump(run: &[Instruction]) -> Option<i64> {
    let (setpc, before) = run.split_last()?;
    let low = setpc.words[0] & 0xff;
    let (mut at, mut delta) = (setpc.offset, None);
    for inst in before.iter().rev().take(4) {
        let w = inst.words[0];
        if inst.offset + 4 * inst.words.len() != at {
            return None;
        }
        at = inst.offset;
        match inst.name() {
            Some(op @ ("s_add_u32" | "s_sub_u32")) if w & 0xffff == 0xff00 | low && w >> 16 & 0x7f == low && delta.is_none() => {
                let literal = i64::from(inst.words[1] as i32);
                delta = Some(if op == "s_add_u32" { literal } else { -literal });
            }
            Some("s_getpc_b64") if w >> 16 & 0x7f == low => return Some(at as i64 + 4 + delta?),
            _ => {}
        }
    }
    None
}

/// A vector buffer access through a descriptor loaded from a table or heap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorAccess {
    /// `mnemonic at pc`.
    pub what: String,
    /// The first word of the descriptor, `None` when it may come through several pointers.
    pub from: Option<TableWord>,
    /// It counts elements of the `V#`'s own stride, so a view without one reads element 0 for every index.
    pub strided: bool,
    /// It loads inside one 16-byte row, which the index alone selects.
    pub row: bool,
}

impl VectorAccess {
    /// Whether it may use the descriptor at `byte` behind `pointer`.
    pub fn may_reach(&self, pointer: u8, byte: u32) -> bool {
        self.from.is_none_or(|w| w.pointer == pointer && w.byte.is_none_or(|b| b == byte))
    }

    fn of(inst: &Instruction, fields: &Fields, s: &Sgprs) -> Option<Self> {
        let Fields::Buffer { data, rsrc: Operand::Scalar { code, .. }, soffset, offset, offen, idxen, .. } = *fields else { return None };
        let name = inst.name().unwrap_or_default();
        let from = match s.tag(code) {
            // The null descriptor: `Addresses::access` accepts it only whole.
            Tag::Const(0) => return None,
            Tag::Descriptor(entry) => entry,
            _ => None,
        };
        let dwords = data.map_or(0, |o| match o {
            Operand::Vector { dwords, .. } => i32::from(dwords),
            _ => 0,
        });
        let untyped = !name.contains("_format_");
        let end = constant_offset(s.read(&soffset, 0), i32::from(offset) + 4 * dwords);
        let in_row = end.is_some_and(|e| (0..=CBV_ROW_BYTES as i32).contains(&e));
        Some(Self {
            what: format!("{name} at {:#x}", inst.offset),
            from,
            strided: idxen && untyped,
            row: idxen && !offen && untyped && name.starts_with("buffer_load") && in_row,
        })
    }
}

/// What a program's memory accesses need from the addresses in its user data.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Addresses {
    /// `(byte offset, bytes)` of every descriptor fetch, by the user-data dword of its table or heap pointer.
    pub heaps: BTreeMap<u8, BTreeSet<(u32, u32)>>,
    /// The furthest byte read at a constant offset through each root descriptor, by its first user-data dword.
    pub root_reach: BTreeMap<u8, u32>,
    /// The user-data dwords the program reads as the dispatch set them.
    pub user_reads: BTreeSet<u8>,
    pub vector: Vec<VectorAccess>,
    /// Each access no constant bounds, as `mnemonic at pc: why`.
    pub unproven: Vec<String>,
}

const RUN_TIME_ROOT: &str = "indexes a root descriptor, whose size the program does not know, at run time";
/// No launchable corpus program masks such an index below a heap's size, so no static bound is looked for.
const RUN_TIME_HEAP: &str = "indexes a descriptor table or heap, which ends with its last captured entry, at run time";
const RUN_TIME_CODE: &str = "indexes a constant table of the program at run time";
const UNKNOWN_ORIGIN: &str = "has an address of unknown origin";

/// Where the four or eight descriptor words in the registers from `first` on come from.
enum Resource {
    Table,
    Root(u8),
    Unknown,
}

fn resource(s: &Sgprs, first: u8, words: u8, layout: &[RootParam]) -> Resource {
    // Words of two entries, or a patched size, would bound the access by something other than its own buffer.
    let entry = |d: u8| match s.tag(first + d) {
        Tag::Descriptor(Some(w)) => Tag::Descriptor(Some(TableWord { byte: w.byte.and_then(|b| b.checked_sub(4 * u32::from(d))), ..w })),
        other => other,
    };
    if matches!(entry(0), Tag::Descriptor(_) | Tag::Const(0)) && (1..words).all(|d| entry(d) == entry(0)) {
        return Resource::Table;
    }
    match (s.tag(first), s.tag(first + 1)) {
        (Tag::User { dword, offset: Some(0) }, Tag::User { dword: high, .. })
            if high == dword + 1 && param_at(layout, dword).is_some_and(|p| p.root == RootType::Descriptor && p.user_data == dword) =>
        {
            Resource::Root(dword)
        }
        _ => Resource::Unknown,
    }
}

impl Addresses {
    pub fn of(launch: &NativeLaunch) -> Result<Self, String> {
        let layout = &launch.layout;
        let flow = Flow::of(&launch.code, launch.wave64, launch.user_sgprs, layout)?;
        let mut out = Self::default();
        for (inst, s) in flow.iter() {
            let name = inst.name().unwrap_or_default();
            let fields = inst.fields(launch.wave64);
            for o in scalar_sources(name, &fields) {
                if let Operand::Scalar { code, dwords } = o {
                    out.user_reads.extend((code..code.saturating_add(dwords)).filter(|&c| c < 32 && s.entry >> c & 1 != 0));
                }
            }
            match out.access(inst, &fields, s, layout, launch.code.len()) {
                Ok(()) => out.vector.extend(VectorAccess::of(inst, &fields, s)),
                Err(why) => out.unproven.push(format!("{name} at {:#x}: {why}", inst.offset)),
            }
        }
        Ok(out)
    }

    fn access(&mut self, inst: &Instruction, fields: &Fields, s: &Sgprs, layout: &[RootParam], code_len: usize) -> Result<(), &'static str> {
        match *fields {
            Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), base: Operand::Scalar { code, dwords: base }, offset, soffset, .. } => {
                let bytes = 4 * u32::from(dwords);
                let added = constant_offset(s.read(&soffset, 0), offset);
                if base == 4 {
                    return match (resource(s, code, 4, layout), added.and_then(|a| u32::try_from(a).ok())) {
                        (Resource::Table, _) => Ok(()),
                        (Resource::Root(dword), Some(at)) => self.reach(dword, at, bytes),
                        (Resource::Root(_), None) => Err(RUN_TIME_ROOT),
                        (Resource::Unknown, _) => Err(UNKNOWN_ORIGIN),
                    };
                }
                let total = |offset: Option<i32>| offset.zip(added).and_then(|(a, b)| u32::try_from(a.checked_add(b)?).ok());
                match (s.tag(code), s.tag(code + 1)) {
                    (Tag::User { dword, offset }, Tag::Const(0)) if is_heap_pointer(layout, dword) => {
                        let at = total(offset).ok_or(RUN_TIME_HEAP)?;
                        self.heaps.entry(dword).or_default().insert((at, bytes));
                        Ok(())
                    }
                    (Tag::User { dword, offset }, Tag::User { dword: high, .. })
                        if high == dword + 1 && param_at(layout, dword).is_some_and(|p| p.root == RootType::Descriptor && p.user_data == dword) =>
                    {
                        self.reach(dword, total(offset).ok_or(RUN_TIME_ROOT)?, bytes)
                    }
                    (Tag::Pc(offset), Tag::Pc(_)) => match total(offset) {
                        Some(at) if at as usize + bytes as usize <= code_len => Ok(()),
                        Some(_) => Err("reads past the program"),
                        None => Err(RUN_TIME_CODE),
                    },
                    _ => Err(UNKNOWN_ORIGIN),
                }
            }
            Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } => match resource(s, code, 4, layout) {
                Resource::Table => Ok(()),
                Resource::Root(_) => Err(RUN_TIME_ROOT),
                Resource::Unknown => Err(UNKNOWN_ORIGIN),
            },
            Fields::Image { rsrc: Operand::Scalar { code, dwords }, .. } => match resource(s, code, dwords, layout) {
                Resource::Table => Ok(()),
                _ => Err(UNKNOWN_ORIGIN),
            },
            Fields::Flat { saddr, .. } if matches!(inst.encoding, Encoding::Flat | Encoding::Global) => match saddr {
                Some(Operand::Scalar { code, .. }) if code != gfx10::NULL && matches!(s.tag(code), Tag::Pc(_)) => Err(RUN_TIME_CODE),
                Some(Operand::Scalar { code, .. }) if code != gfx10::NULL => Err(UNKNOWN_ORIGIN),
                _ => Err("takes its address from vector registers"),
            },
            _ => Ok(()),
        }
    }

    fn reach(&mut self, dword: u8, at: u32, bytes: u32) -> Result<(), &'static str> {
        let end = at.checked_add(bytes).ok_or("reaches past 4 GiB of a root descriptor")?;
        let reach = self.root_reach.entry(dword).or_default();
        *reach = (*reach).max(end);
        Ok(())
    }
}

#[cfg(test)]
#[path = "pointer_tests.rs"]
mod tests;
