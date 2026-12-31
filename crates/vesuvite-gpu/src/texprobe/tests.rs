use super::*;

#[test]
fn counts_go_from_the_most_to_the_least_and_the_rest_is_said() {
    assert_eq!(counted(["a", "b", "b", "c", "b", "c"].into_iter(), 2), "b 3, c 2, 1 more");
    assert_eq!(counted(std::iter::empty::<&str>(), 2), "none");
}

#[test]
fn a_row_has_as_many_cells_as_the_list_has_columns() {
    let view = View::Placed(false, [3; 14], [0; 16]);
    let seen = SlotSeen { handle: 0x40, index: 2, tag: 0, view: Some(view), key: 0, slot: None };
    let row = row(Subject { seen, named: None, known: None, ask: None, shown: Shown::Null, held_back: false }, &[], 9);
    assert_eq!(row.verdict, Verdict::NoTexture);
    assert_eq!(row.line(9).split('\t').count(), COLUMNS.split('\t').count(), "{}", row.line(9));
}
