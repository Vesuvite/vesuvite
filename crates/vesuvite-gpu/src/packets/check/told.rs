//! What the check of late packets found: the differences by kind with the first case of each, what was compared, and what was not and why.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::list::Cause;

macro_rules! named {
    ($(#[$about:meta])* $name:ident { $($(#[$what:meta])* $item:ident = $text:literal,)* }) => {
        $(#[$about])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum $name { $($(#[$what])* $item,)* }

        impl $name {
            const ALL: &[Self] = &[$(Self::$item,)*];

            const fn text(self) -> &'static str {
                match self { $(Self::$item => $text,)* }
            }
        }
    };
}

named! {
    /// Something a run found other than its call.
    Kind {
        /// A table's entry names another view.
        Entry = "table_entry",
        /// A table's entry names the same view with other words behind it.
        Words = "table_entry_words",
        /// A table's bytes changed where its layout names no entry.
        Unlisted = "table_bytes_no_entry",
        Sampler = "sampler",
        Layout = "table_layout",
        /// A draw of records reads a persistent table in another room than its call named, or other bytes in it.
        Version = "persistent_table_of_another_version",
        /// The view an entry names ended.
        Ended = "view_ended",
        /// An entry whose record stands resolves to null, or no more to null, or to another image, or to other bytes of a copy or another copy.
        Nulled = "entry_resolves_to_null",
        NoLongerNull = "entry_resolved_to_null_at_the_call",
        Image = "entry_resolves_to_another_image",
        Copy = "entry_resolves_to_other_bytes",
        /// The buffer copy behind a root, vertex or index view or a buffer copy, or the place in it.
        View = "view_resolves_to_other_bytes",
        /// The run asks for a buffer that was let go of since the call, as one that nobody could name ([`crate::list::named`]).
        Unnamed = "buffer_released_as_named_by_nobody",
        /// A target view's texture.
        Target = "target",
        TargetAt = "target_at_address",
        ObjectAt = "object_at_address",
        PlacedAt = "placed_texture_at_address",
        /// A packet's run made the target that a lookup found and its call could not.
        MadeByPacket = "target_made_by_a_packet",
        Structure = "structure_at_address",
        /// The lists were to run ahead of a new top level, and a packet from before that had not run.
        NotAhead = "top_level_the_lists_did_not_run_ahead_of",
        /// Constants copied once: between the call and the copy, and between the copy and the submission.
        Constants = "constants_call_to_copy",
        ConstantsAfter = "constants_copy_to_submission",
        /// What the title says of its memory went into the texture it released there, which only older lists still show.
        FedReleased = "event_into_a_released_texture",
        OutOfStep = "check_out_of_step",
    }
}

named! {
    /// What was compared, and what it was compared for.
    N {
        Submissions = "submissions",
        SubmissionsReversed = "of_several_lists",
        Binds = "binds",
        Draws = "draws",
        Tables = "tables",
        Entries = "entries",
        Samplers = "samplers",
        /// Entries of both kinds, by what they resolve to.
        Resolved = "resolved_entries",
        /// Of them, constant views in tables: the record and the copy and place in it; their bytes are read as the list runs.
        ConstantViews = "of_them_constant_views",
        /// Root, vertex and index views and the sides of buffer copies on the card.
        Views = "resolved_views",
        /// Of them, root views, constants' among them.
        RootViews = "of_them_root_views",
        /// The small buffers released while recordings were under way, those of them let go of as ones that nobody can name ([`crate::list::named`]), and how often a run was asked whether what it takes is one: sides of buffer copies, writes in a list's order, value waits, sides of copies left to title memory, lookups of copies and lengths, and views and copies on the card.
        SmallReleased = "small_buffers_released",
        LetGo = "buffers_let_go",
        AskedCopies = "let_go_asked_by_buffer_copies",
        AskedWrites = "let_go_asked_by_value_writes",
        AskedWaits = "let_go_asked_by_value_waits",
        AskedMemory = "let_go_asked_by_title_memory_copies",
        AskedLookups = "let_go_asked_by_lookups",
        AskedViews = "let_go_asked_by_views",
        Targets = "targets",
        TargetsAt = "targets_at",
        ObjectsAt = "objects_at",
        PlacedAt = "placed_at",
        Structures = "structures",
        /// Constant views whose bytes the bind itself reads, as no copy on the card can hold them: only of these can the bytes be another's.
        ConstantsCopied = "constants_copied",
        Constants = "constants",
        ConstantsAtSubmission = "constants_at_submission",
        /// Of the counts above, what draws of records had: the draws; the versions of persistent tables they read, beside the binds whose call had one; the entries of tables, by what the bind gave the shader or left in the table for it; and the root views at the title's own address.
        RecordsDraws = "draws_of_records",
        VersionsBound = "versions_bound_of_records",
        Versions = "versions_of_records",
        ResolvedRecords = "resolved_entries_of_records",
        RootViewsPlaced = "root_views_of_records_in_place",
    }
}

named! {
    /// Why something was not compared.
    Skipped {
        Unkept = "memory_limit",
        Unreadable = "memory_not_readable",
        /// A table with no layout in no heap that shaders see.
        NoHeap = "bind_in_no_heap",
        /// A draw read such a table, or one that could not be read at its bind.
        TableUnkept = "table_not_read_at_its_bind",
        NoBind = "table_bound_before_or_never",
        PastWindow = "entry_past_the_64_kept",
        /// An entry that named no view at its bind: only its bytes are held against the call.
        NoView = "entry_with_no_view",
        /// Of an entry's resolving: its record is told of already; the call's copy of the buffer was not made; or the title had released what it names, which older lists kept until they had run.
        RecordTold = "resolved_entry_of_a_changed_record",
        BufferUnmade = "resolved_entry_whose_buffer_had_no_copy_at_its_call",
        Released = "entry_of_a_resource_released_before_its_call",
        /// Held against its call as what stands at its address.
        Structure = "resolved_entry_of_a_ray_structure",
        SlotUntold = "resolved_entry_in_a_slot_written_unseen",
        /// Of a record: the view behind it had ended, so that nothing says which title memory its address is of.
        ViewGone = "resolved_entry_whose_view_had_ended",
        /// Constants a draw of records reads from a copy with zeros behind: their bytes are compared instead (`constants`).
        ShortCopied = "resolved_entry_of_short_constants_copied",
        /// Those that the card copies itself, at the draw: nobody can hold their bytes against anything.
        ShortOnCard = "resolved_entry_of_short_constants_the_card_copied",
        /// The address and slot in a record of a table that the title did not just fill, which the layer writes itself: a draw of records is held to what they lead to, one of slot lists does not read them.
        PlacedAnew = "address_and_slot_written_anew_by_the_layer",
        /// The draw was refused, or read an entry that its table's layout does not name.
        Unbound = "resolved_entry_of_no_bind",
        Unlisted = "resolved_entry_the_layout_does_not_name",
        ViewUnmade = "resolved_view_whose_buffer_had_no_copy_at_its_call",
        /// Bound before the recording's packets, or taken for another use.
        ViewUnbound = "resolved_view_of_no_packet",
        NoPipeline = "draw_without_a_pipeline",
        AnswerGone = "old_answers_let_go",
        /// A placed texture that nothing had looked for at the call: the lookup makes it.
        MadeByLookup = "placed_texture_first_looked_for",
        TargetWithoutImage = "target_without_an_image_at_its_call",
        /// The values of root constants: the packet itself has them.
        RootConstants = "root_constants_whose_values_are_in_the_packet",
        /// The bytes behind a constant view of a table whose record and place were compared: no recording reads them, they go up at the submission or the card reads them.
        ConstantBytes = "bytes_of_constant_views_in_tables_that_no_recording_reads",
        ConstantsUnbound = "constants_of_no_bind",
        ConstantsOutside = "constants_copied_outside_a_run",
        /// Neither it nor the list that built it was sent, so there is no order to judge by.
        NeverSent = "new_top_level_found_by_a_list_never_sent",
    }
}

named! {
    /// What a run finds other than its call did, where the console reads the later of the two; each is proven in the check itself, on the spot.
    Explained {
        /// Nothing was at the address at the call, and a build or copy that goes to the card before the packet's list put a top level there since ([`super::put`]): the console reads the address as the list runs.
        TopAppeared = "top_level_built_at_the_address_since_its_call_and_sent_before_it",
        /// Nothing was at the address at the call, and no view had ever named that address by then ([`super::at::NAMED`]): the packet cannot have asked for it. Its bind asks for a view written since, for whichever list that is.
        NamedSince = "address_first_named_by_a_view_since_its_call",
        /// The title's object behind an entry of a draw of records ended while its list was open: the shaders read slot or address as at the call, which stay for the list ([`crate::descriptor::held`]).
        EndedHeld = "view_ended_since_its_call_and_read_as_it_was",
    }
}

/// The counts that say something was held against its call.
const COMPARED: [N; 12] = [
    N::Tables, N::Entries, N::Samplers, N::Resolved, N::Views, N::Targets, N::TargetsAt, N::ObjectsAt, N::PlacedAt, N::Structures, N::Constants, N::ConstantsAtSubmission,
];

/// What no part of the check looks at, whatever a run counts.
const NEVER: [&str; 10] = [
    "bytes of a texture between the title's fill of a table, which makes its image, and the packets",
    "textures of copies, and buffers copied to and from them",
    "buffer copies made in title memory at the submission",
    "resources of barriers, queries and value writes",
    "lookups at addresses that a view in a heap ever named, against the buffers let go of",
    "buffers of barriers, indirect arguments, texture copies and queries resolved on the card, against the buffers let go of, but by the lookups their runs make",
    "argument buffers of indirect draws",
    "heap slots picked by an index in a shader",
    "geometry pieces",
    "the commands recorded",
];

/// The title's packets that ran, by what ran them.
static PACKETS: [AtomicU64; Cause::COUNT] = [const { AtomicU64::new(0) }; Cause::COUNT];

/// Whether packets run for `cause` run at their list's submission: a checked list goes to the workers at no other time.
const fn at_submission(cause: Cause) -> bool {
    matches!(cause, Cause::Submission | Cause::Worker)
}

pub(super) fn ran(cause: Cause, packets: u64) {
    PACKETS[cause as usize].fetch_add(packets, Relaxed);
}

/// The packets run at their list's submission, those run before it, and these by what ran them.
fn packets_text() -> String {
    let of = |cause: Cause| PACKETS[cause as usize].load(Relaxed);
    let sum = |wanted: bool| Cause::ALL.into_iter().filter(|&cause| at_submission(cause) == wanted).map(of).sum::<u64>();
    let by = listed(Cause::ALL.into_iter().filter(|&cause| !at_submission(cause)).map(|cause| (cause.name(), of(cause))));
    format!("packets=[at_submission={},before_it={},by=[{by}]]", sum(true), sum(false))
}

/// What was compared of nothing although it had to be, by the counts `count`.
fn blind(count: impl Fn(N) -> u64) -> Vec<&'static str> {
    let any = COMPARED.iter().any(|&n| count(n) != 0);
    let (binds, released) = (any && count(N::Binds) != 0, count(N::SmallReleased) != 0);
    let records = any && count(N::RecordsDraws) != 0;
    [
        (!any, None, "at all"),
        (binds, Some(N::Tables), "of the tables bound"),
        (binds, Some(N::Entries), "of the entries of the tables bound"),
        (binds, Some(N::Resolved), "of what these entries resolve to"),
        (records, Some(N::ResolvedRecords), "of what the entries that draws of records read resolve to"),
        (records && count(N::VersionsBound) != 0, Some(N::Versions), "of the versions of persistent tables bound"),
        (released, Some(N::LetGo), "against buffers let go of, as every small buffer released waited for the lists"),
        (released, Some(N::AskedCopies), "of the buffers that buffer copies name, against those let go of"),
    ]
    .into_iter()
    .filter(|&(wanted, n, _)| wanted && n.is_none_or(|n| count(n) == 0))
    .map(|(.., what)| what)
    .collect()
}

static COUNTS: [AtomicU64; N::ALL.len()] = [const { AtomicU64::new(0) }; N::ALL.len()];
static EXPLAINED: [AtomicU64; Explained::ALL.len()] = [const { AtomicU64::new(0) }; Explained::ALL.len()];
static SKIPPED: [AtomicU64; Skipped::ALL.len()] = [const { AtomicU64::new(0) }; Skipped::ALL.len()];

pub(super) fn add(what: N, count: u64) {
    COUNTS[what as usize].fetch_add(count, Relaxed);
}

/// The explained cases of each kind that are said one by one.
const EXPLAINED_SAID: u64 = 128;

/// Something was held against its call, found to be another, and explained: each case is said, up to [`EXPLAINED_SAID`] of a kind; all are counted.
pub(super) fn explained(why: Explained, case: impl FnOnce() -> Case) {
    let before = EXPLAINED[why as usize].fetch_add(1, Relaxed);
    if before < EXPLAINED_SAID {
        tracing::info!("packet_check: explained, {}: {}", why.text(), case().text());
    } else if before == EXPLAINED_SAID {
        tracing::warn!("packet_check: explained, {}: more than {EXPLAINED_SAID}, from here on only counted", why.text());
    }
}

pub(super) fn skip(why: Skipped, count: u64) {
    SKIPPED[why as usize].fetch_add(count, Relaxed);
}

/// One difference.
pub(super) struct Case {
    /// The list, recording and packet.
    pub(super) place: String,
    pub(super) field: String,
    pub(super) call: String,
    pub(super) run: String,
    pub(super) address: u64,
}

impl Case {
    fn text(&self) -> String {
        let Self { place, field, call, run, address } = self;
        format!("{place}: {field}: at the call {call}, at the run {run}, address {address:#x}")
    }
}

struct Difference {
    count: u64,
    /// Of `count`, those in the last report.
    reported: u64,
    first: String,
}

static DIFFERENCES: Mutex<[Option<Difference>; Kind::ALL.len()]> = Mutex::new([const { None }; Kind::ALL.len()]);

/// Counts a difference of `kind`; the first is kept and said at once, for a run that ends before its report.
pub(super) fn differs(kind: Kind, case: impl FnOnce() -> Case) {
    let mut differences = DIFFERENCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(known) = &mut differences[kind as usize] {
        known.count += 1;
        return;
    }
    let first = case().text();
    tracing::error!("packet_check: first {}: {first}", kind.text());
    differences[kind as usize] = Some(Difference { count: 1, reported: 0, first });
}

/// The bytes that all sheets may keep.
const MOST_KEPT: u64 = 256 << 20;
static KEPT: AtomicU64 = AtomicU64::new(0);
static KEPT_MOST: AtomicU64 = AtomicU64::new(0);

/// Bytes a sheet keeps, counted until this goes.
#[derive(Default)]
pub(super) struct Weight(u64);

impl Weight {
    /// None past [`MOST_KEPT`].
    pub(super) fn of(bytes: usize) -> Option<Self> {
        let weight = Self(bytes as u64);
        let now = KEPT.fetch_add(weight.0, Relaxed) + weight.0;
        if now > MOST_KEPT {
            return None;
        }
        KEPT_MOST.fetch_max(now, Relaxed);
        Some(weight)
    }
}

impl Drop for Weight {
    fn drop(&mut self) {
        KEPT.fetch_sub(self.0, Relaxed);
    }
}

fn listed(items: impl Iterator<Item = (&'static str, u64)>) -> String {
    items.map(|(name, count)| format!("{name}={count}")).collect::<Vec<_>>().join(",")
}

/// The report's lines, all counts since the start: one for each kind of difference, the last with what was compared and what never is; and of what nothing was compared ([`blind`]).
pub(super) fn lines() -> (Vec<String>, Vec<&'static str>) {
    let count = |n: N| COUNTS[n as usize].load(Relaxed);
    let mut lines = Vec::new();
    let mut all = 0;
    for (kind, difference) in Kind::ALL.iter().zip(DIFFERENCES.lock().unwrap_or_else(|e| e.into_inner()).iter_mut()) {
        let Some(difference) = difference else { continue };
        let new = difference.count - std::mem::replace(&mut difference.reported, difference.count);
        all += difference.count;
        lines.push(format!("packet_check: {}: {} ({new} new); first: {}", kind.text(), difference.count, difference.first));
    }
    let answers: Vec<String> = super::at::counts().iter().map(|(name, c)| format!("{name}=[now={},most={}]", c.kept, c.most)).collect();
    lines.push(format!(
        "packet_check: differences={all} since the start; explained=[{}] {} compared=[{}] not_compared=[{}] never_compared=[{}] kept_kb=[now={},most={},limit={}] old_answers=[{}]",
        listed(Explained::ALL.iter().map(|&why| (why.text(), EXPLAINED[why as usize].load(Relaxed)))),
        packets_text(),
        listed(N::ALL.iter().map(|&n| (n.text(), count(n)))),
        listed(Skipped::ALL.iter().map(|&why| (why.text(), SKIPPED[why as usize].load(Relaxed)))),
        NEVER.join("; "),
        KEPT.load(Relaxed) >> 10,
        KEPT_MOST.load(Relaxed) >> 10,
        MOST_KEPT >> 10,
        answers.join(","),
    ));
    (lines, blind(count))
}

/// The lines of a report window or of the end; none unless late packets are checked.
pub(crate) fn report() {
    if !super::on() {
        return;
    }
    let (mut lines, blind) = lines();
    let last = lines.pop();
    for line in lines {
        tracing::error!("{line}");
    }
    if let Some(last) = last {
        tracing::info!("{last}");
    }
    for what in blind {
        tracing::error!("packet_check: NOTHING was compared {what}: this run says nothing about late packets there");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_of_which_nothing_was_compared_is_named() {
        let with = |some: &'static [N]| blind(move |n| u64::from(some.contains(&n)));
        assert_eq!(with(&[N::Binds, N::Draws]), ["at all"]);
        assert_eq!(with(&[N::Binds, N::Targets]), ["of the tables bound", "of the entries of the tables bound", "of what these entries resolve to"]);
        assert_eq!(with(&[N::Binds, N::Tables, N::Resolved]), ["of the entries of the tables bound"]);
        assert_eq!(with(&[N::Binds, N::Tables, N::Entries]), ["of what these entries resolve to"]);
        assert!(with(&[N::Binds, N::Tables, N::Entries, N::Resolved]).is_empty() && with(&[N::Targets]).is_empty());
        let [nothing, copies] = ["against buffers let go of, as every small buffer released waited for the lists", "of the buffers that buffer copies name, against those let go of"];
        assert_eq!(with(&[N::SmallReleased]), ["at all", nothing, copies]);
        assert_eq!(with(&[N::Targets, N::SmallReleased, N::AskedCopies]), [nothing]);
        assert_eq!(with(&[N::Targets, N::SmallReleased, N::LetGo, N::AskedViews]), [copies]);
        assert!(with(&[N::Targets, N::SmallReleased, N::LetGo, N::AskedCopies]).is_empty());
        let [entries, versions] = ["of what the entries that draws of records read resolve to", "of the versions of persistent tables bound"];
        assert_eq!(with(&[N::Targets, N::RecordsDraws]), [entries]);
        assert_eq!(with(&[N::Targets, N::RecordsDraws, N::VersionsBound, N::ResolvedRecords]), [versions]);
        assert!(with(&[N::Targets, N::VersionsBound]).is_empty() && with(&[N::Targets, N::RecordsDraws, N::ResolvedRecords]).is_empty());
    }

    #[test]
    fn what_is_kept_ends_at_the_limit_and_is_given_back() {
        let some = Weight::of(1 << 20).expect("room");
        assert!(KEPT.load(Relaxed) >= 1 << 20 && KEPT_MOST.load(Relaxed) >= 1 << 20);
        assert!(Weight::of(MOST_KEPT as usize).is_none(), "past the limit nothing is kept");
        let before = KEPT.load(Relaxed);
        drop(some);
        assert!(KEPT.load(Relaxed) < before && Weight::of(1 << 20).is_some());
    }
}
