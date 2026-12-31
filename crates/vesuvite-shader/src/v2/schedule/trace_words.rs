use super::trace_tables::{ARRAY_LENGTH, Def, DefTable, EXT_INST, I_ADD, I_EQUAL, LOGICAL_AND, SELECT, U_LESS_THAN, UseTable};
use crate::v2::contracts::{D3_MAX_LOAD_WORDS, D3_OOB_SENTINEL_DWORD, D3_WINDOW_WORDS};
use crate::v2::ir::FxMap;
use vesuvite_gpu_abi::view_record::NULL_SLOT;

/// How a paired word's pointer reaches dword `k` past its group's first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WordAddress {
    /// At `first + k`.
    Direct,
    /// A load word past its first at `Select(ok, first + k, first)`, `ok` that word's own bound; its value select tests `ok`.
    Redirected { ok: u32 },
    /// A load's first word at `Select(c0, base, 0)`, `c0` proving `base < len`; its value select tests `c0` or `c0 && base < len`.
    SelectedFirst { c0: u32, base: u32, len: u32 },
    /// D3 only: a load word at `Select(c, base, D3_OOB_SENTINEL_DWORD) + k`, `c` proving `base < D3_OOB_SENTINEL_DWORD`;
    /// `robustBufferAccess2` zeroes it past the view, so its value is used unselected.
    Sentinel,
}

/// How a word group's first index is guarded.
#[derive(Clone, Copy)]
pub(super) enum First {
    /// A raw index, inside the access's own branch.
    Raw,
    /// `Select(c0, base, 0)` with `c0 = [P &&] base < len` of the view read, which falls back to the null or safe view.
    Selected { c0: u32, base: u32, len: u32 },
    /// D3: `Select(c, base, D3_OOB_SENTINEL_DWORD)` with `c = [P &&] base < D3_OOB_SENTINEL_DWORD`.
    Sentinel,
}

/// The traced definitions and load uses a paired word's address proof reads.
#[derive(Clone, Copy)]
pub(super) struct WordFacts<'t> {
    pub(super) defs: &'t DefTable,
    pub(super) addressing: &'t FxMap<u32, (u16, &'t [u32])>,
    pub(super) collective: &'t FxMap<u32, (u16, &'t [u32])>,
    pub(super) uses: &'t UseTable,
    pub(super) robust_ssbo_loads: bool,
    pub(super) glsl: Option<u32>,
}

/// GLSL.std.450 `UMin`.
pub(super) const GLSL_U_MIN: u32 = 38;

impl WordFacts<'_> {
    pub(super) fn bits(&self, id: u32) -> Option<u64> {
        self.defs.bits(id)
    }

    pub(super) fn is_bool(&self, id: u32) -> bool {
        matches!(self.defs.get(id), Def::Value { ty, .. } if self.defs.get(ty) == Def::TypeBool)
    }

    pub(super) fn is_word(&self, id: u32) -> bool {
        matches!(self.defs.get(id), Def::Value { ty, .. } if self.defs.get(ty) == Def::TypeWord)
    }

    /// D3 only: `x` is the word `GLSL.std.450 UMin(d, D3_OOB_SENTINEL_DWORD)`, in either operand order, of a word `d`: `d`.
    pub(super) fn umin_sentinel(&self, x: u32) -> Option<u32> {
        if !self.robust_ssbo_loads || !self.is_word(x) {
            return None;
        }
        let [set, inst, a, b] = self.args(x, EXT_INST)?;
        if self.glsl != Some(set) || inst != GLSL_U_MIN {
            return None;
        }
        let sentinel = |y: u32| self.bits(y) == Some(u64::from(D3_OOB_SENTINEL_DWORD));
        let d = match (sentinel(a), sentinel(b)) {
            (_, true) => a,
            (true, false) => b,
            (false, false) => return None,
        };
        self.is_word(d).then_some(d)
    }

    pub(super) fn args<const N: usize>(&self, id: u32, op: u16) -> Option<[u32; N]> {
        match self.collective.get(&id) {
            Some((o, a)) if *o == op => (*a).try_into().ok(),
            _ => None,
        }
    }

    /// `x` is `base + c` for a constant `c` (or `base` itself): `c`.
    pub(super) fn offset_from(&self, base: u32, x: u32) -> Option<u64> {
        if x == base {
            return Some(0);
        }
        match self.addressing.get(&x) {
            Some((128, a)) => match *a {
                [l, r] if *l == base => self.bits(*r),
                [l, r] if *r == base => self.bits(*l),
                _ => None,
            },
            _ => None,
        }
    }

    /// Pointer `p` addresses the dword `k` past `first`: the access chain's last index or the physical address moved by `k`.
    pub(super) fn word_offset(&self, first: u32, p: u32) -> Option<u64> {
        if first == p {
            return Some(0);
        }
        match (self.addressing.get(&first)?, self.addressing.get(&p)?) {
            ((65, f), (65, q)) if f.len() == q.len() && f.len() >= 2 && f[..f.len() - 1] == q[..q.len() - 1] => {
                self.offset_from(f[f.len() - 1], q[q.len() - 1])
            }
            ((120, f), (120, q)) => match (*f, *q) {
                ([a], [b]) => self.offset_from(*a, *b).filter(|d| d % 4 == 0).map(|d| d / 4),
                _ => None,
            },
            _ => None,
        }
    }

    /// `c` is `x < len`: `len`.
    pub(super) fn bound_of(&self, c: u32, x: u32) -> Option<u32> {
        self.args(c, U_LESS_THAN).and_then(|[d, len]| (d == x).then_some(len))
    }

    /// `c` is `a && o` or `o && a`: `o`.
    pub(super) fn conjunct(&self, c: u32, a: u32) -> Option<u32> {
        match self.args(c, LOGICAL_AND)? {
            [l, o] if l == a => Some(o),
            [o, r] if r == a => Some(o),
            _ => None,
        }
    }

    /// `len` is the `OpArrayLength` of storage-buffer view `slot` of `var`: `slot`.
    pub(super) fn view_of(&self, var: u32, len: u32) -> Option<u32> {
        let Some((ARRAY_LENGTH, l)) = self.addressing.get(&len) else {
            return None;
        };
        let &[view, 0] = *l else {
            return None;
        };
        match self.addressing.get(&view) {
            Some((65, v)) => match *v {
                &[w, slot] if w == var => Some(slot),
                _ => None,
            },
            _ => None,
        }
    }

    /// Chain slot `cs` reads view `slot` whenever `c0` holds, else the null view, or the null view once `slot` is empty.
    pub(super) fn falls_back(&self, cs: u32, slot: u32, len: u32, c0: u32) -> bool {
        let null = |n: u32| self.bits(n) == Some(u64::from(NULL_SLOT));
        match self.args(cs, SELECT) {
            Some([c, s, n]) if c == c0 && s == slot => null(n),
            Some([e, n, s]) if s == slot && null(n) => self.args(e, I_EQUAL).is_some_and(|[l, z]| l == len && self.bits(z) == Some(0)),
            _ => false,
        }
    }

    /// How the word chain `[var, cs, .., fi]` at `first` guards its first index; `None` for a zero select it cannot prove.
    pub(super) fn first(&self, first: u32) -> Option<First> {
        let Some((65, f)) = self.addressing.get(&first) else {
            return Some(First::Raw);
        };
        let &[var, cs, .., fi] = *f else {
            return Some(First::Raw);
        };
        let Some([c0, base, z]) = self.args(fi, SELECT) else {
            return Some(if self.umin_sentinel(fi).is_some() { First::Sentinel } else { First::Raw });
        };
        if self.bits(z) == Some(u64::from(D3_OOB_SENTINEL_DWORD)) {
            let clamped = self.is_bool(c0) && self.umin_sentinel(base).is_some();
            return (self.sentinel_bounded(c0, base) || clamped).then_some(First::Sentinel);
        }
        if self.bits(z) != Some(0) {
            return Some(First::Raw);
        }
        let len = self.bound_of(c0, base).or_else(|| {
            let [a, b] = self.args(c0, LOGICAL_AND)?;
            self.bound_of(a, base).or_else(|| self.bound_of(b, base))
        })?;
        let slot = self.view_of(var, len)?;
        self.falls_back(cs, slot, len, c0).then_some(First::Selected { c0, base, len })
    }

    /// D3: only under `robust_ssbo_loads`, `c` is `[P &&] base < D3_OOB_SENTINEL_DWORD` for the sentinel constant itself.
    pub(super) fn sentinel_bounded(&self, c: u32, base: u32) -> bool {
        let below = |x: u32| self.bits(x) == Some(u64::from(D3_OOB_SENTINEL_DWORD));
        let bounds = |x: u32| self.bound_of(x, base).is_some_and(below);
        self.robust_ssbo_loads && self.is_bool(c) && (bounds(c) || self.args(c, LOGICAL_AND).is_some_and(|[a, b]| bounds(a) || bounds(b)))
    }

    /// The second window must clamp exactly first + 8, with the same buffer, slot and member.
    pub(super) fn sentinel_word(&self, first: u32, p: u32, k: u64) -> Option<WordAddress> {
        let width = u64::from(D3_WINDOW_WORDS);
        if k < width {
            return (self.word_offset(first, p) == Some(k)).then_some(WordAddress::Sentinel);
        }
        if k >= u64::from(D3_MAX_LOAD_WORDS) {
            return None;
        }
        let (65, f) = self.addressing.get(&first)? else { return None };
        let (65, q) = self.addressing.get(&p)? else { return None };
        let (&base, prefix) = f.split_last()?;
        let (&index, other) = q.split_last()?;
        if prefix != other {
            return None;
        }
        let window = if k == width {
            index
        } else {
            let [a, b] = self.args(index, I_ADD)?;
            if self.bits(b) == Some(k - width) {
                a
            } else if self.bits(a) == Some(k - width) {
                b
            } else {
                return None;
            }
        };
        if let Some(next) = self.umin_sentinel(window) {
            return (self.offset_from(base, next) == Some(width)).then_some(WordAddress::Sentinel);
        }
        let [below, next, sentinel] = self.args(window, SELECT)?;
        (self.bits(sentinel) == Some(u64::from(D3_OOB_SENTINEL_DWORD))
            && self.offset_from(base, next) == Some(width)
            && self.bound_of(below, next) == Some(sentinel))
            .then_some(WordAddress::Sentinel)
    }

    /// Pointer `p` is word `k` of the group at `first`: directly, or for a load redirected by a select on that word's own
    /// bound against the view's length (and the group's predicate `c0`) to the first word's index (`emit_spirv` `mem_load_word`).
    pub(super) fn word_at(&self, first: u32, p: u32, k: u64, load: bool) -> Option<WordAddress> {
        if !load {
            return (self.word_offset(first, p) == Some(k)).then_some(WordAddress::Direct);
        }
        let guard = self.first(first)?;
        if matches!(guard, First::Sentinel) {
            return self.sentinel_word(first, p, k);
        }
        if k == 0 {
            return (p == first).then_some(match guard {
                First::Raw | First::Sentinel => WordAddress::Direct,
                First::Selected { c0, base, len } => WordAddress::SelectedFirst { c0, base, len },
            });
        }
        if matches!(guard, First::Raw) && self.word_offset(first, p) == Some(k) {
            return Some(WordAddress::Direct);
        }
        let (Some((65, f)), Some((65, q))) = (self.addressing.get(&first), self.addressing.get(&p)) else {
            return None;
        };
        let (Some((&fi, fp)), Some((&qi, qp))) = (f.split_last(), q.split_last()) else {
            return None;
        };
        if fp.len() < 2 || fp != qp {
            return None;
        }
        let [ok, x, r] = self.args(qi, SELECT)?;
        let bounded = match guard {
            First::Raw => {
                self.offset_from(fi, x) == Some(k) && self.bound_of(ok, x).is_some_and(|len| self.view_of(fp[0], len) == Some(fp[1]))
            }
            First::Selected { c0, base, len } => {
                self.offset_from(base, x) == Some(k) && self.conjunct(ok, c0).and_then(|o| self.bound_of(o, x)) == Some(len)
            }
            First::Sentinel => false,
        };
        (r == fi && self.is_bool(ok) && bounded).then_some(WordAddress::Redirected { ok })
    }

    /// Every redirected load's only use is `Select(c, load, 0)` on its own bound `c`, so no unbounded word escapes.
    pub(super) fn zeroed_only(&self, redirects: &[(u32, WordAddress)]) -> bool {
        redirects.iter().all(|&(load, address)| {
            let Some(&(1, user)) = self.uses.get(&load) else {
                return false;
            };
            let Some([c, yes, no]) = self.args(user, SELECT) else {
                return false;
            };
            let bound = match address {
                WordAddress::Direct | WordAddress::Sentinel => false,
                WordAddress::Redirected { ok } => c == ok,
                WordAddress::SelectedFirst { c0, base, len } => {
                    c == c0 || self.conjunct(c, c0).and_then(|o| self.bound_of(o, base)) == Some(len)
                }
            };
            yes == load && self.bits(no) == Some(0) && bound
        })
    }
}
