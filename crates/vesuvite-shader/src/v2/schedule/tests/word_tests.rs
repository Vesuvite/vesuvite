use super::super::predicates::glsl_import;
use super::super::trace_exchange::Recorded;
use super::super::trace_tables::{
    ARRAY_LENGTH, Def, DefTable, EXT_INST, I_ADD, I_EQUAL, LOAD, LOGICAL_AND, PHI, SELECT, U_LESS_THAN, UseTable,
    record_operands, record_uses,
};
use super::super::trace_words::{GLSL_U_MIN, WordAddress, WordFacts};
use crate::v2::contracts::{D3_OOB_SENTINEL_DWORD, D3_WINDOW_WORDS};
use crate::v2::ir::FxMap;
use vesuvite_gpu_abi::view_record::NULL_SLOT;

const BOOL: u32 = 1;
const WORD: u32 = 2;
const CHAIN: u16 = 65;
const VAR: u32 = 10;
const SLOT: u32 = 11;
const ZERO: u32 = 12;
const DWORD: u32 = 13;
const LEN: u32 = 14;
const ONE: u32 = 15;
const TWO: u32 = 16;
const NULL: u32 = 17;
const OTHER_SLOT: u32 = 18;
const FIRST: u32 = 20;
const OTHER_LEN: u32 = 23;
/// The access predicate, and an unrelated bool.
const P: u32 = 24;
const Q: u32 = 25;
/// The `OpExtInstImport "GLSL.std.450"` id.
const GLSL: u32 = 9;

/// The traced module's own instruction words, `(opcode, [ty, id, operands..])`, in emission order.
#[derive(Default)]
struct Traced {
    defs: DefTable,
    insts: Vec<(u16, Vec<u32>)>,
    uses: UseTable,
    robust: bool,
}

impl Traced {
    fn value(&mut self, id: u32, ty: u32, bits: Option<u64>) {
        self.defs.insert_value(id, ty, id, bits);
    }

    /// One typed instruction, recorded as the trace records it.
    fn op(&mut self, id: u32, op: u16, ty: u32, operands: &[u32]) -> u32 {
        self.value(id, ty, None);
        let args = [&[ty, id][..], operands].concat();
        record_uses(&mut self.uses, op, &args);
        self.insts.push((op, args));
        id
    }

    /// The operands of the latest instruction defining `id`.
    fn operands(&self, id: u32) -> &[u32] {
        let (_, args) = self.insts.iter().rev().find(|(_, a)| a[1] == id).expect("traced id");
        &args[2..]
    }

    /// Run `f` on the facts a lane-pair trace holds, its operand tables borrowing this module's words.
    fn with_facts<R>(&self, f: impl FnOnce(WordFacts<'_>) -> R) -> R {
        let (mut addressing, mut collective) = (FxMap::default(), FxMap::default());
        for (op, args) in &self.insts {
            record_operands(&mut addressing, &mut collective, Recorded::All, *op, args[1], args);
        }
        f(WordFacts {
            defs: &self.defs,
            addressing: &addressing,
            collective: &collective,
            uses: &self.uses,
            robust_ssbo_loads: self.robust,
            glsl: Some(GLSL),
        })
    }

    fn word_at(&self, first: u32, p: u32, k: u64) -> Option<WordAddress> {
        self.word_at_as(first, p, k, true)
    }

    fn word_at_as(&self, first: u32, p: u32, k: u64, load: bool) -> Option<WordAddress> {
        self.with_facts(|f| f.word_at(first, p, k, load))
    }

    fn zeroed_only(&self, redirects: &[(u32, WordAddress)]) -> bool {
        self.with_facts(|f| f.zeroed_only(redirects))
    }

    /// Pointer `[VAR, cs, ZERO, Select(ok, from + k_const, false_arm)]` with `ok = [co &&] from + k_const < len`.
    #[allow(clippy::too_many_arguments)]
    fn word(&mut self, id: u32, cs: u32, from: u32, k_const: u32, len: u32, co: Option<u32>, false_arm: u32) -> (u32, u32) {
        let d = self.op(id, I_ADD, WORD, &[from, k_const]);
        let fits = self.op(id + 1, U_LESS_THAN, BOOL, &[d, len]);
        let ok = match co {
            Some(c) => self.op(id + 2, LOGICAL_AND, BOOL, &[c, fits]),
            None => fits,
        };
        let at = self.op(id + 3, SELECT, WORD, &[ok, d, false_arm]);
        (self.op(id + 4, CHAIN, WORD, &[VAR, cs, ZERO, at]), ok)
    }

    /// A raw load through `p` whose value is `Select(ok, load, 0)`.
    fn load(&mut self, id: u32, p: u32, ok: u32) -> u32 {
        let w = self.op(id, LOAD, WORD, &[p]);
        self.op(id + 1, SELECT, WORD, &[ok, w, ZERO]);
        w
    }
}

/// Views `VAR[SLOT]` (length `LEN`) and `VAR[OTHER_SLOT]` (length `OTHER_LEN`); the access reads `DWORD` first through
/// `FIRST` at a raw index, as inside a uniform view's access branch.
fn view() -> Traced {
    let mut t = Traced::default();
    t.defs.insert_def(BOOL, Def::TypeBool);
    t.defs.insert_def(WORD, Def::TypeWord);
    for (id, bits) in [(ZERO, 0), (ONE, 1), (TWO, 2), (NULL, u64::from(NULL_SLOT))] {
        t.value(id, WORD, Some(bits));
    }
    for id in [VAR, SLOT, OTHER_SLOT, DWORD] {
        t.value(id, WORD, None);
    }
    t.value(P, BOOL, None);
    t.value(Q, BOOL, None);
    t.op(21, CHAIN, WORD, &[VAR, SLOT]);
    t.op(LEN, ARRAY_LENGTH, WORD, &[21, 0]);
    t.op(22, CHAIN, WORD, &[VAR, OTHER_SLOT]);
    t.op(OTHER_LEN, ARRAY_LENGTH, WORD, &[22, 0]);
    t.op(FIRST, CHAIN, WORD, &[VAR, SLOT, ZERO, DWORD]);
    t
}

/// A first index `Select(c0, DWORD, 0)` with `c0 = P && DWORD < len` read through chain slot `cs(t, c0)`: `(first, c0, fi, cs)`.
fn selected(t: &mut Traced, len: u32, cs: impl FnOnce(&mut Traced, u32) -> u32) -> (u32, u32, u32) {
    let fits = t.op(30, U_LESS_THAN, BOOL, &[DWORD, len]);
    let c0 = t.op(31, LOGICAL_AND, BOOL, &[P, fits]);
    let fi = t.op(32, SELECT, WORD, &[c0, DWORD, ZERO]);
    let cs = cs(t, c0);
    (t.op(34, CHAIN, WORD, &[VAR, cs, ZERO, fi]), c0, fi)
}

fn null_fallback(t: &mut Traced, c0: u32) -> u32 {
    t.op(33, SELECT, WORD, &[c0, SLOT, NULL])
}

fn safe_fallback(t: &mut Traced, _: u32) -> u32 {
    let empty = t.op(35, I_EQUAL, BOOL, &[LEN, ZERO]);
    t.op(33, SELECT, WORD, &[empty, NULL, SLOT])
}

/// A D3 group `[VAR, SLOT, ZERO, Select(c, DWORD, sentinel) + k]`, `c = P && DWORD < bound`: `(first, word k pointers)`.
fn sentinel_group(t: &mut Traced, bound: u64, sentinel: u64, words: u32) -> (u32, Vec<u32>) {
    let (s, b) = (60, 61);
    t.value(s, WORD, Some(sentinel));
    t.value(b, WORD, Some(bound));
    let below = t.op(62, U_LESS_THAN, BOOL, &[DWORD, b]);
    let c = t.op(63, LOGICAL_AND, BOOL, &[P, below]);
    let base = t.op(64, SELECT, WORD, &[c, DWORD, s]);
    let first = t.op(65, CHAIN, WORD, &[VAR, SLOT, ZERO, base]);
    let mut ptrs = vec![first];
    for k in 1..words {
        let kc = 70 + 4 * k;
        t.value(kc, WORD, Some(u64::from(k)));
        let d = t.op(kc + 1, I_ADD, WORD, &[base, kc]);
        ptrs.push(t.op(kc + 2, CHAIN, WORD, &[VAR, SLOT, ZERO, d]));
    }
    (first, ptrs)
}

#[test]
fn second_d3_window_requires_the_original_slot_exact_offset_and_sentinel() {
    let sent = u64::from(D3_OOB_SENTINEL_DWORD);
    for (slot, offset, fallback, valid) in [(SLOT, 8, 60, true), (OTHER_SLOT, 8, 60, false), (SLOT, 9, 60, false), (SLOT, 8, ZERO, false)] {
        let mut t = view();
        t.robust = true;
        let (first, _) = sentinel_group(&mut t, sent, sent, 1);
        t.value(70, WORD, Some(offset));
        let next = t.op(71, I_ADD, WORD, &[64, 70]);
        let below = t.op(72, U_LESS_THAN, BOOL, &[next, 60]);
        let window = t.op(73, SELECT, WORD, &[below, next, fallback]);
        let p = t.op(74, CHAIN, WORD, &[VAR, slot, ZERO, window]);
        assert_eq!(t.word_at(first, p, 8), valid.then_some(WordAddress::Sentinel));
    }
}

#[test]
fn d3_sentinel_words_are_accepted_only_under_robust_ssbo_loads() {
    let sent = u64::from(D3_OOB_SENTINEL_DWORD);
    for robust in [false, true] {
        let mut t = view();
        t.robust = robust;
        let (first, ptrs) = sentinel_group(&mut t, sent, sent, D3_WINDOW_WORDS);
        for (k, &p) in (0u64..).zip(&ptrs) {
            let want = robust.then_some(WordAddress::Sentinel);
            assert_eq!(t.word_at(first, p, k), want, "robust={robust} word {k}");
        }
        assert_eq!(t.word_at(first, ptrs[1], 2), None, "robust={robust}: word 1 is not word 2");
    }
    let mut t = view();
    t.robust = true;
    let (first, ptrs) = sentinel_group(&mut t, sent, sent, D3_WINDOW_WORDS + 1);
    assert_eq!(t.word_at(first, ptrs[8], 8), None, "a ninth word runs past the sentinel's headroom");
    for (bound, sentinel) in [(sent + 1, sent), (sent - 1, sent), (u64::from(u32::MAX), sent)] {
        let mut t = view();
        t.robust = true;
        let (first, _) = sentinel_group(&mut t, bound, sentinel, 1);
        assert_eq!(t.word_at(first, first, 0), None, "bound {bound:#x} is not the sentinel");
    }
}

/// The D3 sentinel constant, and a wrong one.
const SENT: u32 = 200;
const WRONG: u32 = 201;

/// [`view`] under `robust`, with the sentinel and a wrong sentinel constant.
fn d3_view(robust: bool) -> Traced {
    let mut t = view();
    t.robust = robust;
    t.value(SENT, WORD, Some(u64::from(D3_OOB_SENTINEL_DWORD)));
    t.value(WRONG, WORD, Some(u64::from(D3_OOB_SENTINEL_DWORD - 8)));
    t
}

/// `UMin(x, s)`, or `UMin(s, x)` when `swap`, as GLSL instruction `inst` of import `set`.
#[allow(clippy::too_many_arguments)]
fn umin(t: &mut Traced, id: u32, set: u32, inst: u32, x: u32, s: u32, swap: bool) -> u32 {
    let (a, b) = if swap { (s, x) } else { (x, s) };
    t.op(id, EXT_INST, WORD, &[set, inst, a, b])
}

/// A group `[VAR, SLOT, ZERO, fi + k]` of `words` words from first index `fi`: `(first, word k pointers)`.
fn group_at(t: &mut Traced, fi: u32, words: u32) -> (u32, Vec<u32>) {
    let first = t.op(100, CHAIN, WORD, &[VAR, SLOT, ZERO, fi]);
    let mut ptrs = vec![first];
    for k in 1..words {
        let kc = 100 + 4 * k;
        t.value(kc, WORD, Some(u64::from(k)));
        let d = t.op(kc + 1, I_ADD, WORD, &[fi, kc]);
        ptrs.push(t.op(kc + 2, CHAIN, WORD, &[VAR, SLOT, ZERO, d]));
    }
    (first, ptrs)
}

#[test]
fn only_the_glsl_std_450_import_names_the_d3_umin() {
    let words = |s: &str| -> Vec<u32> {
        let mut b = s.as_bytes().to_vec();
        b.resize((b.len() / 4 + 1) * 4, 0);
        b.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    assert!(glsl_import(&words("GLSL.std.450")));
    assert!(!glsl_import(&words("GLSL.std.45")) && !glsl_import(&words("NonSemantic.DebugPrintf")));
    assert!(!glsl_import(&[u32::from_le_bytes(*b"GLSL"), u32::from_le_bytes(*b".std"), u32::from_le_bytes(*b".450")]), "unterminated");
}

/// Lane 2: a bare `UMin(base, sentinel)` first index, in either operand order, is a sentinel word only under D3 (else a
/// raw index inside the access's own guard); a wrong sentinel, instruction or import never is.
#[test]
fn d3_umin_first_index_is_a_sentinel_word_in_either_operand_order() {
    for swap in [false, true] {
        for robust in [false, true] {
            let mut t = d3_view(robust);
            let fi = umin(&mut t, 90, GLSL, GLSL_U_MIN, DWORD, SENT, swap);
            let (first, ptrs) = group_at(&mut t, fi, D3_WINDOW_WORDS);
            let want = if robust { WordAddress::Sentinel } else { WordAddress::Direct };
            for (k, &p) in (0u64..).zip(&ptrs) {
                assert_eq!(t.word_at(first, p, k), Some(want), "swap={swap} robust={robust} word {k}");
            }
        }
    }
    for (name, set, inst, s) in [("wrong sentinel", GLSL, GLSL_U_MIN, WRONG), ("UMax", GLSL, 41, SENT), ("FMax", GLSL, 40, SENT), ("other import", 99, GLSL_U_MIN, SENT)] {
        let mut t = d3_view(true);
        let fi = umin(&mut t, 90, set, inst, DWORD, s, false);
        let (first, _) = group_at(&mut t, fi, 1);
        assert_ne!(t.word_at(first, first, 0), Some(WordAddress::Sentinel), "{name}");
    }
}

/// Lane 2: `Select(c, base, sentinel)` is a sentinel word when `base` is the sentinel `UMin` (any bool `c`, e.g. a
/// structured or carry predicate), never for a raw base, a wrong clamp, a non-bool `c` or without D3.
#[test]
fn d3_select_of_a_umin_clamp_is_a_sentinel_word_only_when_clamped() {
    for (name, robust, c, clamp, valid) in [
        ("clamped", true, P, Some(SENT), true),
        ("raw base", true, P, None, false),
        ("wrong clamp", true, P, Some(WRONG), false),
        ("word condition", true, DWORD, Some(SENT), false),
        ("robust off", false, P, Some(SENT), false),
    ] {
        let mut t = d3_view(robust);
        let base = clamp.map_or(DWORD, |s| umin(&mut t, 90, GLSL, GLSL_U_MIN, DWORD, s, false));
        let fi = t.op(91, SELECT, WORD, &[c, base, SENT]);
        let (first, ptrs) = group_at(&mut t, fi, D3_WINDOW_WORDS);
        for (k, &p) in (0u64..).zip(&ptrs) {
            assert_eq!(t.word_at(first, p, k), valid.then_some(WordAddress::Sentinel), "{name} word {k}");
        }
    }
}

/// Lane 2 window 2: `UMin(first + 8, sentinel)` (either order) rebases words 8.. on the original slot; another offset,
/// slot, instruction or sentinel does not.
#[test]
fn d3_second_window_accepts_a_umin_rebase_of_exactly_first_plus_8() {
    let cases = [
        ("umin", 8, SLOT, GLSL_U_MIN, SENT, false, true),
        ("umin swapped", 8, SLOT, GLSL_U_MIN, SENT, true, true),
        ("offset 9", 9, SLOT, GLSL_U_MIN, SENT, false, false),
        ("other slot", 8, OTHER_SLOT, GLSL_U_MIN, SENT, false, false),
        ("UMax", 8, SLOT, 41, SENT, false, false),
        ("wrong sentinel", 8, SLOT, GLSL_U_MIN, WRONG, false, false),
    ];
    for (name, offset, slot, inst, s, swap, valid) in cases {
        let mut t = d3_view(true);
        let clamp = umin(&mut t, 90, GLSL, GLSL_U_MIN, DWORD, SENT, false);
        let fi = t.op(91, SELECT, WORD, &[P, clamp, SENT]);
        let (first, _) = group_at(&mut t, fi, 1);
        t.value(140, WORD, Some(offset));
        let next = t.op(141, I_ADD, WORD, &[fi, 140]);
        let window = umin(&mut t, 142, GLSL, inst, next, s, swap);
        let p8 = t.op(143, CHAIN, WORD, &[VAR, slot, ZERO, window]);
        let d9 = t.op(144, I_ADD, WORD, &[window, ONE]);
        let p9 = t.op(145, CHAIN, WORD, &[VAR, slot, ZERO, d9]);
        assert_eq!(t.word_at(first, p8, 8), valid.then_some(WordAddress::Sentinel), "{name}: word 8");
        assert_eq!(t.word_at(first, p9, 9), valid.then_some(WordAddress::Sentinel), "{name}: word 9");
    }
}

#[test]
fn a_word_at_first_plus_k_is_direct_and_stores_never_redirect() {
    let mut t = view();
    let d = t.op(40, I_ADD, WORD, &[DWORD, ONE]);
    let p = t.op(41, CHAIN, WORD, &[VAR, SLOT, ZERO, d]);
    for load in [true, false] {
        assert_eq!(t.word_at_as(FIRST, FIRST, 0, load), Some(WordAddress::Direct));
        assert_eq!(t.word_at_as(FIRST, p, 1, load), Some(WordAddress::Direct));
        assert_eq!(t.word_at_as(FIRST, p, 2, load), None, "the raw form keeps its own offset");
    }
    let (r, _) = t.word(50, SLOT, DWORD, ONE, LEN, None, DWORD);
    assert_eq!(t.word_at_as(FIRST, r, 1, false), None, "stores keep the raw form");
}

#[test]
fn a_uniform_view_load_redirects_past_its_first_on_its_own_view_length() {
    let mut t = view();
    let (p1, ok1) = t.word(40, SLOT, DWORD, ONE, LEN, None, DWORD);
    let (p2, ok2) = t.word(50, SLOT, DWORD, TWO, LEN, None, DWORD);
    assert_eq!(t.word_at(FIRST, p1, 1), Some(WordAddress::Redirected { ok: ok1 }));
    assert_eq!(t.word_at(FIRST, p2, 2), Some(WordAddress::Redirected { ok: ok2 }));
    let w1 = t.load(60, p1, ok1);
    let w2 = t.load(62, p2, ok2);
    let redirects = [(w1, WordAddress::Redirected { ok: ok1 }), (w2, WordAddress::Redirected { ok: ok2 })];
    assert!(t.zeroed_only(&redirects));
}

#[test]
fn a_selected_first_load_falls_back_to_the_null_or_safe_view() {
    for fallback in [null_fallback as fn(&mut Traced, u32) -> u32, safe_fallback] {
        let mut t = view();
        let (first, c0, fi) = selected(&mut t, LEN, fallback);
        let w0_at = WordAddress::SelectedFirst { c0, base: DWORD, len: LEN };
        assert_eq!(t.word_at(first, first, 0), Some(w0_at));
        let cs = t.operands(first)[1];
        let (p1, ok1) = t.word(40, cs, DWORD, ONE, LEN, Some(c0), fi);
        assert_eq!(t.word_at(first, p1, 1), Some(WordAddress::Redirected { ok: ok1 }));
        let w0 = t.load(60, first, c0);
        let fits0 = t.op(62, U_LESS_THAN, BOOL, &[DWORD, LEN]);
        let ok0 = t.op(63, LOGICAL_AND, BOOL, &[c0, fits0]);
        let w0b = t.load(64, first, ok0);
        let w1 = t.load(66, p1, ok1);
        assert!(t.zeroed_only(&[(w0, w0_at), (w0b, w0_at), (w1, WordAddress::Redirected { ok: ok1 })]));
    }
}

/// F445: the bound is the read view's own length, and the only extra conjunct is the group's predicate `c0`.
#[test]
fn a_redirect_needs_its_view_length_and_the_group_predicate() {
    let mut t = view();
    t.value(26, WORD, None);
    for (id, len) in [(40, OTHER_LEN), (50, ZERO), (60, 26)] {
        let (p, _) = t.word(id, SLOT, DWORD, ONE, len, None, DWORD);
        assert_eq!(t.word_at(FIRST, p, 1), None, "bound {len} is not this view's length");
    }
    let (foreign, _) = t.word(70, SLOT, DWORD, ONE, LEN, Some(Q), DWORD);
    assert_eq!(t.word_at(FIRST, foreign, 1), None, "a uniform view's word takes no extra conjunct");

    let mut t = view();
    let (first, c0, fi) = selected(&mut t, LEN, null_fallback);
    let cs = t.operands(first)[1];
    let (foreign, _) = t.word(40, cs, DWORD, ONE, LEN, Some(Q), fi);
    assert_eq!(t.word_at(first, foreign, 1), None, "a foreign co-operand");
    let (alone, _) = t.word(50, cs, DWORD, ONE, LEN, None, fi);
    assert_eq!(t.word_at(first, alone, 1), None, "ok does not imply c0");
    let (other, _) = t.word(60, cs, DWORD, ONE, OTHER_LEN, Some(c0), fi);
    assert_eq!(t.word_at(first, other, 1), None, "another view's length");
    let d = t.op(70, I_ADD, WORD, &[DWORD, ONE]);
    let raw = t.op(71, CHAIN, WORD, &[VAR, cs, ZERO, d]);
    assert_eq!(t.word_at(first, raw, 1), None, "a raw word past a selected first may leave the fallback view");
    let (wrong_k, _) = t.word(80, cs, DWORD, ONE, LEN, Some(c0), fi);
    assert_eq!(t.word_at(first, wrong_k, 2), None, "wrong k in the true arm");
}

#[test]
fn a_selected_first_needs_its_own_view_bound_and_a_null_or_safe_fallback() {
    let unproven = |len: u32, cs: &dyn Fn(&mut Traced, u32) -> u32| {
        let mut t = view();
        let (first, _, _) = selected(&mut t, len, cs);
        t.word_at(first, first, 0)
    };
    assert_eq!(unproven(OTHER_LEN, &null_fallback), None, "c0 bounds another view");
    assert_eq!(unproven(LEN, &|_, _| SLOT), None, "an out-of-view first reads the view itself");
    assert_eq!(unproven(LEN, &|t, c0| t.op(33, SELECT, WORD, &[c0, SLOT, ONE])), None, "a fallback that is not the null view");
    assert_eq!(unproven(LEN, &|t, _| t.op(33, SELECT, WORD, &[Q, SLOT, NULL])), None, "a fallback on another condition");
    assert_eq!(unproven(LEN, &|t, _| t.op(33, SELECT, WORD, &[Q, NULL, SLOT])), None, "a safe view not keyed on emptiness");
    let mut t = view();
    let fi = t.op(32, SELECT, WORD, &[Q, DWORD, ZERO]);
    let cs = t.op(33, SELECT, WORD, &[Q, SLOT, NULL]);
    let first = t.op(34, CHAIN, WORD, &[VAR, cs, ZERO, fi]);
    assert_eq!(t.word_at(first, first, 0), None, "c0 bounds nothing");
}

#[test]
fn a_redirect_is_refused_off_its_false_arm_bound_or_view() {
    let mut t = view();
    let (elsewhere, _) = t.word(40, SLOT, DWORD, TWO, LEN, None, ZERO);
    assert_eq!(t.word_at(FIRST, elsewhere, 2), None, "a false arm at index 0 of the access's own view");
    let d1 = t.op(50, I_ADD, WORD, &[DWORD, ONE]);
    let d2 = t.op(51, I_ADD, WORD, &[DWORD, TWO]);
    let fits2 = t.op(52, U_LESS_THAN, BOOL, &[d2, LEN]);
    let at = t.op(53, SELECT, WORD, &[fits2, d1, DWORD]);
    let crossed = t.op(54, CHAIN, WORD, &[VAR, SLOT, ZERO, at]);
    assert_eq!(t.word_at(FIRST, crossed, 1), None, "the select tests another word's bound");
    let at = t.op(55, SELECT, WORD, &[Q, d1, DWORD]);
    let unbound = t.op(56, CHAIN, WORD, &[VAR, SLOT, ZERO, at]);
    assert_eq!(t.word_at(FIRST, unbound, 1), None, "the select tests no bound");
    let (moved, _) = t.word(60, OTHER_SLOT, DWORD, ONE, OTHER_LEN, None, DWORD);
    assert_eq!(t.word_at(FIRST, moved, 1), None, "another view than the first word's");
}

/// F446: a redirected raw load has exactly one use, the zero select on its own bound, for word 0 and word k alike.
#[test]
fn a_redirected_load_escapes_only_through_its_zero_select() {
    let mut t = view();
    let (first, c0, fi) = selected(&mut t, LEN, null_fallback);
    let cs = t.operands(first)[1];
    let (p1, ok1) = t.word(40, cs, DWORD, ONE, LEN, Some(c0), fi);
    let words = [(first, WordAddress::SelectedFirst { c0, base: DWORD, len: LEN }), (p1, WordAddress::Redirected { ok: ok1 })];
    for (n, (p, at)) in words.into_iter().enumerate() {
        let ok = if n == 0 { c0 } else { ok1 };
        let base = 100 * (n as u32 + 1);
        let refused = |t: &Traced, w: u32, why: &str| assert!(!t.zeroed_only(&[(w, at)]), "word {n}: {why}");
        let w = t.op(base, LOAD, WORD, &[p]);
        refused(&t, w, "no select");
        t.op(base + 1, SELECT, WORD, &[ok, w, ZERO]);
        assert!(t.zeroed_only(&[(w, at)]), "word {n}");
        t.op(base + 2, I_ADD, WORD, &[w, ONE]);
        refused(&t, w, "a dead-correct select next to a live raw use");
        let w = t.op(base + 10, LOAD, WORD, &[p]);
        t.op(base + 11, SELECT, WORD, &[Q, w, ZERO]);
        refused(&t, w, "selected on a foreign condition");
        let w = t.op(base + 20, LOAD, WORD, &[p]);
        t.op(base + 21, SELECT, WORD, &[ok, w, ONE]);
        refused(&t, w, "a non-zero false value");
        let w = t.op(base + 30, LOAD, WORD, &[p]);
        t.op(base + 31, SELECT, WORD, &[ok, ZERO, w]);
        refused(&t, w, "the load on the false arm");
    }
    let w = t.op(300, LOAD, WORD, &[p1]);
    t.op(301, SELECT, WORD, &[c0, w, ZERO]);
    assert!(!t.zeroed_only(&[(w, WordAddress::Redirected { ok: ok1 })]), "word 1 selected on word 0's predicate");
}

/// F446: a loop-header `OpPhi` naming a redirected load defined later in the body is a use, beside a valid select.
#[test]
fn a_forward_phi_use_of_a_redirected_load_is_refused() {
    let mut t = view();
    let (p1, ok1) = t.word(40, SLOT, DWORD, ONE, LEN, None, DWORD);
    let at = WordAddress::Redirected { ok: ok1 };
    t.op(50, PHI, WORD, &[ZERO, 51, 60, 52]);
    let w = t.load(60, p1, ok1);
    assert!(!t.zeroed_only(&[(w, at)]), "the phi reads the raw load");
}

/// Literal operands equal to a load's id are not uses: an `OpExtInst` instruction number and an `OpSwitch` case.
#[test]
fn literals_equal_to_a_redirected_load_id_are_not_uses() {
    let mut t = view();
    let (p1, ok1) = t.word(40, SLOT, DWORD, ONE, LEN, None, DWORD);
    let w = t.load(60, p1, ok1);
    t.op(70, EXT_INST, WORD, &[1, w, ONE]);
    record_uses(&mut t.uses, 251, &[ONE, 71, w, 72]);
    record_uses(&mut t.uses, LOAD, &[WORD, 73, p1, 2, w]);
    assert!(t.zeroed_only(&[(w, WordAddress::Redirected { ok: ok1 })]));
}
