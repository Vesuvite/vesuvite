//! What a program may have done before, or may still do after, each of its points.

/// How much of the program's writes a point may see, least first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub(in crate::v2) enum WriteOrder {
    /// No write can precede it.
    #[default]
    Clean,
    /// Writes may precede it, but no sync follows one.
    Written,
    /// A sync follows a write, or an acquire may have shown another workgroup's.
    Ordered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum OrderEvent {
    Write,
    /// Makes the writes before it visible after it.
    Sync,
    /// May read what another workgroup publishes, or is not understood.
    Acquire,
}

impl WriteOrder {
    pub(in crate::v2) fn then(self, event: Option<OrderEvent>) -> Self {
        match event {
            None => self,
            Some(OrderEvent::Write) => self.max(Self::Written),
            Some(OrderEvent::Sync) if self == Self::Clean => Self::Clean,
            Some(OrderEvent::Sync | OrderEvent::Acquire) => Self::Ordered,
        }
    }
}

/// What holds at a point of the program, joined over the ways that lead there.
pub(in crate::v2) trait Fact: Copy + Default + PartialEq {
    fn join(self, other: Self) -> Self;
}

impl Fact for WriteOrder {
    fn join(self, other: Self) -> Self {
        self.max(other)
    }
}

/// The fact at the entry of each node, loops included, for a monotone `step` over it; a node is revisited only when its fact grows.
/// With predecessors for `successors` it is the fact at each exit, looking back from the end.
pub(in crate::v2) fn entry_facts<F: Fact>(
    nodes: usize,
    successors: impl Fn(usize, &mut dyn FnMut(usize)),
    step: impl Fn(usize, F) -> F,
) -> Vec<F> {
    let mut entry = vec![F::default(); nodes];
    let mut work: Vec<usize> = (0..nodes).rev().collect();
    while let Some(n) = work.pop() {
        let out = step(n, entry[n]);
        successors(n, &mut |s| {
            let joined = entry[s].join(out);
            if joined != entry[s] {
                entry[s] = joined;
                work.push(s);
            }
        });
    }
    entry
}
