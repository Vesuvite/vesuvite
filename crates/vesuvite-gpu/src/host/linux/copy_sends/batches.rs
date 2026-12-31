//! Which lists a drain's texture work goes in: one for all of it, unless the card's side refuses to record that.

use std::collections::{BTreeMap, BTreeSet};

/// Lists one drain sends of one kind of work at most: what is over goes to the next one. Finding one bad texture among 10,000 takes under 30.
pub(super) const LISTS: usize = 64;

/// The lists `work` starts in, last first: that of each texture refused before (`apart`) in one of its own, sent first; then all the rest in one.
pub(super) fn batches<T>(work: Vec<T>, texture: impl Fn(&T) -> usize, apart: impl Fn(&T) -> bool) -> Vec<Vec<T>> {
    let mut place: BTreeMap<usize, usize> = BTreeMap::new();
    let mut lists: Vec<Vec<T>> = Vec::new();
    let mut rest = Vec::new();
    for w in work {
        if !apart(&w) {
            rest.push(w);
            continue;
        }
        let at = *place.entry(texture(&w)).or_insert(lists.len());
        if at == lists.len() {
            lists.push(Vec::new());
        }
        lists[at].push(w);
    }
    if !rest.is_empty() {
        lists.push(rest);
    }
    lists.reverse();
    lists
}

/// A refused list's `work` in two lists of half its textures each, a texture's work whole and in its order; `Err` with it when it is all of one texture: that is the bad one.
pub(super) fn halves<T>(work: Vec<T>, texture: impl Fn(&T) -> usize) -> Result<[Vec<T>; 2], Vec<T>> {
    let mut textures = Vec::new();
    let mut seen = BTreeSet::new();
    for w in &work {
        let t = texture(w);
        if seen.insert(t) {
            textures.push(t);
        }
    }
    if textures.len() < 2 {
        return Err(work);
    }
    let first: BTreeSet<usize> = textures[..textures.len() / 2].iter().copied().collect();
    let (a, b) = work.into_iter().partition(|w| first.contains(&texture(w)));
    Ok([a, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_refused_before_goes_alone_and_first() {
        let work = vec![(1, 'a'), (2, 'b'), (3, 'c'), (2, 'd'), (1, 'e'), (4, 'f')];
        let mut lists = batches(work, |w| w.0, |w| matches!(w.0, 2 | 4));
        assert_eq!(lists.pop(), Some(vec![(2, 'b'), (2, 'd')]));
        assert_eq!(lists.pop(), Some(vec![(4, 'f')]));
        assert_eq!(lists.pop(), Some(vec![(1, 'a'), (3, 'c'), (1, 'e')]));
        assert_eq!(lists.pop(), None);
    }

    #[test]
    fn halving_finds_one_bad_texture_among_many_in_few_lists() {
        for bad in [0usize, 4_321, 9_999] {
            let mut open = vec![(0..10_000usize).flat_map(|t| [(t, 0), (t, 1)]).collect::<Vec<_>>()];
            let (mut lists, mut sent, mut found) = (0, 0, Vec::new());
            while let Some(work) = open.pop() {
                lists += 1;
                if !work.iter().any(|w| w.0 == bad) {
                    sent += work.len();
                    continue;
                }
                match halves(work, |w| w.0) {
                    Ok([a, b]) => open.extend([b, a]),
                    Err(one) => found = one,
                }
            }
            assert_eq!((found, sent), (vec![(bad, 0), (bad, 1)], 2 * 9_999));
            assert!(lists < 30, "{lists}");
        }
    }
}
