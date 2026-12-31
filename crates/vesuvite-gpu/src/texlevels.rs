//! Diagnostics: the textures behind a picture fault, named where the
//! other lines only total them. Counts
//! only; nothing here changes what is drawn.
//!
//! Texture views stages bind (the table and list entries a stage names,
//! `crate::draw` `readable`) whose host texture lacks the bytes of a
//! level inside the view's level range: for a texture of
//! `crate::texevents`' registry, its levels from the one its last read
//! found all there ([`bound`]); for a texture object whose host copy
//! the title's events feed, whether pages were missing at its last fill.
//! By texture, most bound first. Programs that pick textures by an
//! index they compute read the heap without a bind: they are not seen
//! here.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How a bound texture view stands. Registry textures: every viewed level's
/// bytes there at its last read; its first copy not drained at the bind
/// (its bytes read at the drain, which runs before the list); no read of
/// it ever had bytes (its uploads dropped); pages of a viewed level not
/// there at its last read (zeros shown). Texture objects the title's
/// events feed: fed; fed, with pages not there at its last fill.
pub(crate) const FULL: usize = 0;
pub(crate) const NOT_DRAINED: usize = 1;
pub(crate) const NEVER: usize = 2;
pub(crate) const MISSING: usize = 3;
pub(crate) const OBJ_FED: usize = 4;
pub(crate) const OBJ_MISSING: usize = 5;
/// A texture's first level with all bytes there at its last read
/// (`crate::texevents`' `present`): no read of it went into a copy yet.
pub(crate) const NEVER_READ: u32 = u32::MAX;
/// Its last read found not even the smallest level's bytes all there.
pub(crate) const NONE_THERE: u32 = u32::MAX - 1;

/// Not a kind of its own: a registry view whose first level is finer than
/// the host texture holds (the view is clamped to the levels held, so the
/// texture is drawn coarser than the title shows it).
const CLAMPED: usize = 6;
const KINDS: usize = 7;
const KIND_NAMES: [&str; KINDS] = [
    "all there",
    "first copy not drained",
    "no bytes ever copied",
    "pages of a viewed level not there at its read",
    "fed",
    "fed, pages not there at its last fill",
    "viewed finer than held",
];

/// Whether a bind of this kind names its texture in the line's table.
fn lacking(kind: usize) -> bool {
    matches!(kind, NEVER | MISSING | OBJ_MISSING)
}

/// A texture as the line names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Tex {
    pub(crate) address: u64,
    pub(crate) bytes: u64,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) slices: u32,
    pub(crate) mips: u32,
    pub(crate) format: u32,
    /// A registry texture (else a texture object).
    pub(crate) registry: bool,
}

/// What the binds of one texture found, since the last line.
#[derive(Default)]
struct Row {
    binds: [u64; KINDS],
    /// The last bind's viewed levels (first, end), the first level the
    /// host texture holds, and the first whose bytes were there (registry;
    /// [`NEVER_READ`], [`NONE_THERE`]).
    viewed: (u32, u32),
    held: u32,
    present: u32,
}

static BOUND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static ROWS: Mutex<Option<HashMap<Tex, Row>>> = Mutex::new(None);

/// A stage bound a view of `tex` (made only if it is named) of the title
/// levels `viewed` (first, end), found as `kind`; `clamped`: the view's
/// first level is finer than `held`, the first the host texture holds.
/// `present`: the first level whose bytes were all there at the texture's
/// last read (registry; [`NEVER_READ`], [`NONE_THERE`]; 0 for objects).
pub(crate) fn bound(kind: usize, clamped: bool, tex: impl FnOnce() -> Tex, viewed: (u32, u32), held: u32, present: u32) {
    BOUND[kind.min(KINDS - 1)].fetch_add(1, Relaxed);
    if clamped {
        BOUND[CLAMPED].fetch_add(1, Relaxed);
    }
    if !lacking(kind) && !clamped {
        return;
    }
    let tex = tex();
    let mut rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());
    let row = rows.get_or_insert_with(HashMap::new).entry(tex).or_default();
    row.binds[kind.min(KINDS - 1)] += 1;
    if clamped {
        row.binds[CLAMPED] += 1;
    }
    (row.viewed, row.held, row.present) = (viewed, held, present);
}

/// The line, per frame.
pub(crate) fn report(frames: f64) {
    let per = |n: u64| n as f64 / frames;
    let b = BOUND.each_ref().map(|n| n.swap(0, Relaxed));
    let mut rows: Vec<(Tex, Row)> =
        ROWS.lock().unwrap_or_else(|e| e.into_inner()).take().map(|r| r.into_iter().collect()).unwrap_or_default();
    let total = |r: &Row| r.binds.iter().sum::<u64>();
    rows.sort_unstable_by(|a, b| total(&b.1).cmp(&total(&a.1)).then_with(|| a.0.address.cmp(&b.0.address)));
    let level = |l: u32| match l {
        NEVER_READ => "(no read copied)".to_owned(),
        NONE_THERE => "none".to_owned(),
        l => l.to_string(),
    };
    let top: Vec<String> = rows
        .iter()
        .take(16)
        .map(|(t, r)| {
            let why: Vec<String> = (0..KINDS)
                .filter(|&k| r.binds[k] > 0 && (lacking(k) || k == CLAMPED))
                .map(|k| format!("{} {:.1}", KIND_NAMES[k], per(r.binds[k])))
                .collect();
            format!(
                "{} {:#x}+{:#x} {}x{}x{} format {} levels {}: viewed {}-{}, held from {}, bytes there from {}: {}",
                if t.registry { "placed" } else { "object" },
                t.address,
                t.bytes,
                t.width,
                t.height,
                t.slices,
                t.format,
                t.mips,
                r.viewed.0,
                r.viewed.1.saturating_sub(1),
                r.held,
                level(r.present),
                why.join(", "),
            )
        })
        .collect();
    tracing::debug!(
        "  texture views stages bound lacking levels, per frame (table and list entries a stage names; programs \
         that pick textures by index are not seen): registry textures with every viewed level's bytes there {:.1}, \
         their first copy not drained at the bind (it runs before the list) {:.1}; lacking the bytes of a viewed \
         level: no bytes ever copied (uploads dropped) {:.2}, pages of a viewed level not there at the last read \
         (zeros) {:.2}; viewed from a level finer than the host texture holds (clamped, drawn coarser) {:.2}; texture \
         objects fed by the title's events {:.1}, fed with pages not there at the last fill {:.2}; by texture, most \
         bound first ({} textures) [{}]",
        per(b[FULL]),
        per(b[NOT_DRAINED]),
        per(b[NEVER]),
        per(b[MISSING]),
        per(b[CLAMPED]),
        per(b[OBJ_FED]),
        per(b[OBJ_MISSING]),
        rows.len(),
        top.join("; "),
    );
}
