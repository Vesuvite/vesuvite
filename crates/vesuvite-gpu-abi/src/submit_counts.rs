/// The parts of the backend's submit call, one after another; a name with a dot is inside the part ahead of the dot.
pub const SUBMIT_PARTS: [&str; 11] = [
    "handover",
    "lists",
    "tables",
    "tables.locks",
    "tables.scan",
    "tables.stage",
    "tables.record",
    "turn",
    "assemble",
    "send",
    "send.driver",
];

/// What the backend sent to its queues since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubmitCounts {
    pub submissions: u64,
    /// Semaphores the submissions waited for, timeline and binary.
    pub semaphore_waits: u64,
    /// The host's lists that went to a queue.
    pub lists: u64,
    /// The lists of the submissions that had no command at all in their command buffer, which is left out: not in `lists`.
    pub lists_left_out: u64,
    /// Of `lists`, those whose only commands are barriers.
    pub lists_only_barriers: u64,
    /// Lists that end with a barrier command of the title's or the host's that nothing in the list followed.
    pub list_end_barriers: u64,
    pub table_copies: u64,
    /// Bytes staged for those copies.
    pub table_copy_bytes: u64,
    /// Regions the card copied for them, those between two copies of the table included.
    pub table_copy_regions: u64,
    /// Table slots whose content changed before a copy, and the runs they stand in; counted only while the card is timed.
    pub changed_slots: u64,
    pub changed_runs: u64,
    /// Those runs when up to 8 unchanged slots are taken along.
    pub changed_near_runs: u64,
    /// Time in each of [`SUBMIT_PARTS`], in nanoseconds.
    pub parts_ns: [u64; SUBMIT_PARTS.len()],
}

impl SubmitCounts {
    pub fn since(self, before: Self) -> Self {
        Self {
            submissions: self.submissions.saturating_sub(before.submissions),
            semaphore_waits: self.semaphore_waits.saturating_sub(before.semaphore_waits),
            lists: self.lists.saturating_sub(before.lists),
            lists_left_out: self.lists_left_out.saturating_sub(before.lists_left_out),
            lists_only_barriers: self.lists_only_barriers.saturating_sub(before.lists_only_barriers),
            list_end_barriers: self.list_end_barriers.saturating_sub(before.list_end_barriers),
            table_copies: self.table_copies.saturating_sub(before.table_copies),
            table_copy_bytes: self.table_copy_bytes.saturating_sub(before.table_copy_bytes),
            table_copy_regions: self.table_copy_regions.saturating_sub(before.table_copy_regions),
            changed_slots: self.changed_slots.saturating_sub(before.changed_slots),
            changed_runs: self.changed_runs.saturating_sub(before.changed_runs),
            changed_near_runs: self.changed_near_runs.saturating_sub(before.changed_near_runs),
            parts_ns: std::array::from_fn(|i| self.parts_ns[i].saturating_sub(before.parts_ns[i])),
        }
    }
}
