//! What both runs share: the seeded inputs, memory, and who touched what since the last group barrier.
use super::arith::low;
use crate::v2::ir::{AtomicOp, FxMap, FxSet, IntOp, Module, Op, Ty};

/// One finalizer round over `a` and `b`.
pub(super) fn mix(a: u64, b: u64) -> u64 {
    let mut x = (a.rotate_left(25) ^ b).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ x >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ x >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ x >> 31
}

/// The values a shader's inputs take under one seed.
pub(super) struct Inputs {
    pub seed: u64,
    /// Small constants the shader's integer operations name: loads return them often, so that both sides of its tests are seen.
    named: Vec<u32>,
}

impl Inputs {
    pub(super) fn new(m: &Module, seed: u64) -> Self {
        let mut named = vec![0, 1];
        for v in &m.values {
            if let Op::Int(op, a) = &v.op
                && !matches!(op, IntOp::Shl | IntOp::Lshr | IntOp::Ashr)
            {
                named.extend(a.as_slice().iter().filter_map(|x| match m.values[x.index()] {
                    ref c if c.ty == Ty::U32 => match c.op {
                        Op::Bits(k) if k < 1 << 20 => Some(k as u32),
                        _ => None,
                    },
                    _ => None,
                }));
            }
        }
        named.sort_unstable();
        named.dedup();
        Self { seed: mix(seed, 0x7265_6665), named }
    }

    /// A word made of `h` whose spread the seed picks for `class`.
    pub(super) fn word(&self, h: u64, class: u64) -> u32 {
        let h = mix(h, self.seed);
        // One word in four breaks the pattern of its class, so that no test sees one side only.
        let kind = if h >> 60 < 4 { h >> 50 } else { mix(self.seed, class) };
        match kind % 9 {
            0 => (h % 4) as u32,
            1 => (h % 16) as u32,
            2 => (h & 1) as u32,
            3 => self.named[(h % self.named.len() as u64) as usize].wrapping_add((h >> 40 & 3 == 0) as u32),
            4 => (h >> 16) as u32,
            5 => (h % 200) as u32,
            6 => (h >> 16) as u32 & 0x7f_ffff | 0x3f00_0000,
            7 => (h & 15) as u32 | ((h >> 8) as u32 & 1) << 31,
            _ => if h & 3 == 0 { (h >> 8) as u32 & 0xff } else { 0 },
        }
    }

    /// A yes with a chance the seed picks for `class`.
    pub(super) fn answer(&self, h: u64, class: u64) -> bool {
        let chance = [8, 32, 128, 128, 224, 248][(mix(self.seed, !class) % 6) as usize];
        mix(h, self.seed) & 0xff < chance
    }
}

/// A dword of shared memory or a buffer, or one texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Place {
    /// The resource, or [`SHARED`].
    pub object: u64,
    pub at: u64,
}

pub(super) const SHARED: u64 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Doing {
    Read,
    /// The stored word, and whether the place held it already.
    Write { word: u32, silent: bool },
    Atomic { op: AtomicOp, returns: bool },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Touch {
    /// The thread, or in the wave's run the wave.
    pub who: u32,
    /// Which pass of which instruction, counted per wave; `None` for one the wave's run does not have.
    pub pass: Option<u32>,
    pub bytes: u8,
    pub doing: Doing,
    pub offset: u32,
}

impl Touch {
    /// The order of the two shows nowhere.
    pub(super) fn agrees(&self, other: &Self) -> bool {
        if self.bytes & other.bytes == 0 {
            return true;
        }
        match (self.doing, other.doing) {
            (Doing::Read, Doing::Read) => true,
            (Doing::Read, Doing::Write { silent, .. }) | (Doing::Write { silent, .. }, Doing::Read) => silent,
            (Doing::Write { word: a, .. }, Doing::Write { word: b, .. }) => {
                let both = spread(self.bytes & other.bytes);
                (a ^ b) & both == 0
            }
            (Doing::Atomic { op: a, returns: false }, Doing::Atomic { op: b, returns: false }) => a == b && commutes(a),
            _ => false,
        }
    }
}

/// The bits of the bytes in `bytes`.
pub(super) fn spread(bytes: u8) -> u32 {
    (0..4).filter(|b| bytes >> b & 1 != 0).fold(0, |m, b| m | 0xff << (8 * b))
}

pub(super) fn commutes(op: AtomicOp) -> bool {
    use AtomicOp::*;
    matches!(op, Add | Sub | And | Or | Xor | SMin | UMin | SMax | UMax)
}

/// An integer atomic's new value; a float one is a hash of what it reads.
pub(super) fn atomic(op: AtomicOp, bits: u32, old: u64, data: &[u64]) -> u64 {
    use AtomicOp::*;
    let up = 64 - bits;
    let s = |x: u64| (x << up) as i64 >> up;
    let x = data.first().copied().unwrap_or(0);
    let new = match op {
        Swap => x,
        CmpSwap => if data.get(1) == Some(&old) { x } else { old },
        Add => old.wrapping_add(x),
        Sub => old.wrapping_sub(x),
        SMin => if s(x) < s(old) { x } else { old },
        SMax => if s(x) > s(old) { x } else { old },
        UMin => old.min(x),
        UMax => old.max(x),
        And => old & x,
        Or => old | x,
        Xor => old ^ x,
        Inc => if old >= x { 0 } else { old + 1 },
        Dec => if old == 0 || old > x { x } else { old - 1 },
        FAdd | FMin | FMax | FCmpSwap => data.iter().fold(mix(op as u64, old), |h, &d| mix(h, d)),
    };
    new & low(bits)
}

#[derive(Default)]
struct Touched {
    reads: Vec<Touch>,
    writes: Vec<Touch>,
}

/// Memory of one run.
pub(super) struct Memory {
    pub shared: Vec<u32>,
    pub device: FxMap<Place, u32>,
    /// How often and with what an image was written, for reads of more than one texel.
    pub versions: FxMap<u64, u64>,
    touched: FxMap<Place, Touched>,
}

impl Memory {
    pub(super) fn new(inputs: &Inputs, bytes: u32) -> Self {
        let shared = (0..u64::from(bytes.div_ceil(4))).map(|i| inputs.word(mix(SHARED, i), mix(SHARED, i & 7))).collect();
        Self { shared, device: FxMap::default(), versions: FxMap::default(), touched: FxMap::default() }
    }

    pub(super) fn read(&self, inputs: &Inputs, p: Place) -> u32 {
        if p.object == SHARED {
            return self.shared.get(p.at as usize).copied().unwrap_or(0);
        }
        self.device.get(&p).copied().unwrap_or_else(|| inputs.word(mix(p.object, p.at), mix(p.object, p.at & 15)))
    }

    pub(super) fn write(&mut self, p: Place, word: u32) {
        if p.object == SHARED {
            if let Some(slot) = self.shared.get_mut(p.at as usize) {
                *slot = word;
            }
        } else {
            self.device.insert(p, word);
        }
    }

    /// Notes `t` at `p` and hands every earlier touch it conflicts with to `clash`.
    pub(super) fn touch(&mut self, p: Place, t: Touch, mut clash: impl FnMut(&Touch)) {
        let all = self.touched.entry(p).or_default();
        let read = t.doing == Doing::Read;
        all.writes.iter().chain(if read { &[][..] } else { &all.reads[..] }).filter(|o| !t.agrees(o)).for_each(&mut clash);
        let list = if read { &mut all.reads } else { &mut all.writes };
        if !(read && list.iter().rev().take(4).any(|o| (o.who, o.pass, o.bytes) == (t.who, t.pass, t.bytes))) {
            list.push(t);
        }
    }

    /// Every thread of the group has met.
    pub(super) fn meet(&mut self) {
        self.touched.clear();
    }
}

pub(super) type Places = FxSet<Place>;
