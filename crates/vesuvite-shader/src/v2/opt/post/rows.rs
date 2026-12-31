//! Per-value lists in one allocation, for whole-module reader tables.
use std::ops::Index;

pub(super) struct Rows {
    start: Vec<u32>,
    items: Vec<usize>,
}

impl Rows {
    /// Row `r` holds the items of `r`'s `(row, item)` pairs in their given order.
    pub(super) fn of(rows: usize, pairs: &[(u32, u32)]) -> Self {
        let mut start = vec![0u32; rows + 1];
        for &(r, _) in pairs {
            start[r as usize + 1] += 1;
        }
        for r in 0..rows {
            start[r + 1] += start[r];
        }
        let mut next = start.clone();
        let mut items = vec![0; pairs.len()];
        for &(r, item) in pairs {
            let at = &mut next[r as usize];
            items[*at as usize] = item as usize;
            *at += 1;
        }
        Self { start, items }
    }
}

impl Index<usize> for Rows {
    type Output = [usize];

    fn index(&self, r: usize) -> &[usize] {
        &self.items[self.start[r] as usize..self.start[r + 1] as usize]
    }
}

#[cfg(test)]
#[test]
fn rows_keep_pair_order_and_empty_rows() {
    let rows = Rows::of(4, &[(2, 7), (0, 3), (2, 5), (2, 7)]);
    assert_eq!([&rows[0], &rows[1], &rows[2], &rows[3]], [&[3][..], &[], &[7, 5, 7], &[]]);
}
