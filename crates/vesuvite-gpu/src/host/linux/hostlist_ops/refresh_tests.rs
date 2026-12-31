//! How often a list refreshes one range of a copy, by who asks.

use super::*;
use crate::askwhy::{Ask, Who};
use crate::shadow::Shadow;

fn steps(asks: &[(Who, usize)]) -> usize {
    let shadow = Arc::new(Shadow::pieces(BufferId::from_parts(0x8200, 1), 0, 0x9000, 256));
    let mut list = LinuxDeferred::default();
    for &(who, len) in asks {
        list.refresh(&shadow, 0x9000, len, Ask::sizeless(who));
    }
    list.steps.len()
}

#[test]
fn a_binds_refresh_stands_for_the_view_heaps_and_not_the_other_way_round() {
    use Who::{HeapViews, TableCbv};
    assert_eq!(steps(&[(TableCbv, 256), (HeapViews, 256), (TableCbv, 256)]), 1);
    assert_eq!(steps(&[(HeapViews, 256), (HeapViews, 256)]), 1);
    assert_eq!(steps(&[(HeapViews, 256), (TableCbv, 256), (TableCbv, 256), (HeapViews, 256)]), 2, "the first may be excused at the submission");
    assert_eq!(steps(&[(TableCbv, 256), (TableCbv, 128)]), 2, "another range");
}
