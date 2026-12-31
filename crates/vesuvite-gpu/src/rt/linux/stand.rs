//! Top levels for the tests of other modules, as builds leave them: there is no card, so nothing is built.

use super::*;

/// Of the empty top level's memory; the others count up from it.
const EMPTY: u32 = 0x5E00;

fn owned(n: u32) -> Arc<AccelOwned> {
    Arc::new(AccelOwned { handle: AccelStructHandle::from_parts(n, 1), backing: OwnedBuffer::new(BufferId::from_parts(n, 1)), _lease: None, memory: unrun::Memory::default() })
}

fn structure(owned: Arc<AccelOwned>, top: bool, holds: Vec<Arc<Structure>>) -> Arc<Structure> {
    let gpu = 0x7E00_0000 + u64::from(owned.handle.index()) * 0x1000;
    Arc::new(Structure {
        owned,
        gpu,
        top,
        flags: 0,
        size: 4096,
        cap: 4096,
        range: None,
        post: None,
        compacted: AtomicU64::new(0),
        holds,
        blas_sigs: None,
        made_from: None,
        recipe: None,
        life: unrun::Life::default(),
    })
}

/// The host traces rays from here on, for a test alone in its process. The empty top level.
pub(crate) fn rays() -> AccelStructHandle {
    let (empty, buffer) = (AccelStructHandle::from_parts(EMPTY, 1), BufferId::from_parts(EMPTY, 1));
    let ready = Ready { empty, empty_buf: buffer, empty_gpu: 0x7E00_0000, counts_buf: buffer, counts_gpu: 0, counts_ptr: 0, positions_pool: None };
    assert!(READY.set(Some(ready)).is_ok(), "made once a process");
    empty
}

/// A top level the title built.
pub(crate) struct Stands {
    pub(crate) handle: AccelStructHandle,
    /// The bottom level of this build alone.
    bottom: std::sync::Weak<Structure>,
    whole: std::sync::Weak<Structure>,
    memory: std::sync::Weak<AccelOwned>,
}

impl Stands {
    /// Whether anything still holds the bottom level of this very build.
    pub(crate) fn holds_its_bottom(&self) -> bool {
        self.bottom.strong_count() != 0
    }

    /// Who holds this build, the table of what stands among them.
    pub(crate) fn held_by(&self) -> usize {
        self.whole.strong_count()
    }

    /// Who holds the memory it is built in, builds there among them.
    pub(crate) fn memory_held_by(&self) -> usize {
        self.memory.strong_count()
    }
}

/// The title builds a top level at `title`: in the memory of the one that stands there, or `moved`, in memory of its own.
pub(crate) fn build(title: u64, moved: bool) -> Stands {
    build_on(None, title, moved)
}

/// As [`build`], recorded on `list`, on whose fate it hangs then.
pub(crate) fn build_on(list: Option<&HostList>, title: u64, moved: bool) -> Stands {
    let standing = live_top(Some(title)).ok().filter(|_| !moved);
    build_in(list, title, standing.map_or_else(|| owned(next()), |s| Arc::clone(&s.owned)))
}

/// The title builds a top level at `title` in memory of its own, of which [`handle_in`] says the handle ahead.
pub(crate) fn build_as(title: u64, n: u32) {
    let _ = build_in(None, title, owned(OWN + n));
}

pub(crate) fn handle_in(n: u32) -> AccelStructHandle {
    AccelStructHandle::from_parts(OWN + n, 1)
}

/// Of the memory of [`build_as`], apart from what is counted.
const OWN: u32 = 0x6E00;

fn next() -> u32 {
    static NEXT: AtomicU64 = AtomicU64::new(EMPTY as u64 + 1);
    NEXT.fetch_add(1, Ordering::Relaxed) as u32
}

/// The title builds a larger top level where the one at `title` stands, in its own room: in memory of its own, at the same card address.
pub(crate) fn grows_on(list: &HostList, title: u64) -> Stands {
    let standing = live_top(Some(title)).unwrap_or_else(|_| panic!("none stands there"));
    let bottom = structure(owned(next()), false, Vec::new());
    let mut top = Arc::into_inner(structure(owned(next()), true, vec![Arc::clone(&bottom)])).expect("nobody else has it");
    top.gpu = standing.gpu;
    stands(Some(list), title, Arc::new(top), &bottom)
}

fn build_in(list: Option<&HostList>, title: u64, memory: Arc<AccelOwned>) -> Stands {
    let bottom = structure(owned(next()), false, Vec::new());
    let top = structure(memory, true, vec![Arc::clone(&bottom)]);
    stands(list, title, top, &bottom)
}

fn stands(list: Option<&HostList>, title: u64, top: Arc<Structure>, bottom: &Arc<Structure>) -> Stands {
    let stands = Stands { handle: top.owned.handle, bottom: Arc::downgrade(bottom), whole: Arc::downgrade(&top), memory: Arc::downgrade(&top.owned) };
    let stood = BlasStoreRef::global().insert(title, Arc::clone(&top));
    if let Some(list) = list {
        list.uses_structure(unrun::Use::writes(title, &top, None).over(stood.as_ref()));
        // As the title's build does.
        list.hold(Box::new(stood.clone()));
    }
    drop((stood, top));
    remake_shown(title);
    stands
}

/// The title builds a bottom level over whatever stands at `title`, on `list`.
pub(crate) fn bottom_on(list: &HostList, title: u64) {
    let bottom = structure(owned(next()), false, Vec::new());
    let stood = BlasStoreRef::global().insert(title, Arc::clone(&bottom));
    list.uses_structure(unrun::Use::writes(title, &bottom, None).over(stood.as_ref()));
    drop((stood, bottom));
    remake_shown(title);
}

/// The top level at `title` ends, as with a refused build.
pub(crate) fn end(title: u64) {
    assert!(gone(title).is_some_and(|s| s.top), "none stood there");
}
