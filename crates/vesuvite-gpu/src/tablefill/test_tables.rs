//! Tables and layouts as the title keeps them, for tests.

/// A title layout of `runs` (SRV, UAV, CBV) over a table of `count` slots.
pub(crate) fn layout(count: u16, runs: [&[u32]; 3]) -> u64 {
    let mut words = vec![0u32; 6 + runs.iter().map(|r| r.len()).sum::<usize>()];
    words[2] = u32::from(count) | (runs[0].len() as u32) << 24;
    words[3] = (runs[1].len() as u32) << 8 | (runs[2].len() as u32) << 24;
    for (at, k) in words[6..].iter_mut().zip(runs.iter().copied().flatten()) {
        *at = k << 16;
    }
    Box::leak(words.into_boxed_slice()).as_ptr() as u64
}

/// Makes `tables`, each a layout and an address, the title's persistent tables; for tests alone in their process.
pub(crate) fn persistent_tables(tables: &[(u64, u64)]) {
    let objects: Vec<usize> = tables.iter().map(|&(layout, table)| Box::leak(Box::new([layout, table])).as_ptr() as usize).collect();
    let array = Vec::leak(objects);
    let made: &'static u8 = Box::leak(Box::new(1));
    super::persistent_tables(array.as_ptr() as usize, tables.len(), std::ptr::from_ref(made) as usize, 0, 8);
    for (i, &(_, table)) in (0..).zip(tables) {
        assert_eq!(super::unfilled(table), super::Described::Persistent(i));
    }
}

/// [`persistent_tables`] of one.
pub(crate) fn persistent_table(layout: u64, table: u64) {
    persistent_tables(&[(layout, table)]);
}
