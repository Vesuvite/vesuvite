//! The names of the rows of the card's time, as the layer writes them and the reader sorts them by kind.

/// What a list holds before its first command.
pub const LIST_START: &str = "list start, before a draw or dispatch";
/// What the title records behind its upscaler dispatch.
pub const BEHIND_UPSCALER: &str = "the title's work behind its upscaler dispatch";
/// Joins every row over the limit of names.
pub const LABELS_FULL: &str = "<overflow: label limit reached>";
/// The rest of a list that has no timestamps left.
pub const LIST_FULL: &str = "<overflow: the list has no timestamps left>";

pub const DRAWS: &str = "draws: ";
pub const BARRIER: &str = "barrier: ";
pub const CLEAR: &str = "clear: ";
pub const COPY: &str = "copy: ";
pub const ACCEL: &str = "acceleration structure: ";
pub const QUERY: &str = "query: ";
pub const LAYER: &str = "layer: ";

/// Between what a row is and the shader it follows.
pub const AFTER: &str = ", after ";
/// In a barrier's row: a barrier in it waits for or holds back ALL_COMMANDS.
pub const ALL_COMMANDS: &str = ", all commands";
/// Behind [`BARRIER`]: it changes an image's layout.
pub const LAYOUT: &str = "layout";
/// Behind [`BARRIER`]: memory and buffers only.
pub const MEMORY: &str = "memory";

/// What kind of work a row is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CardKind {
    Compute,
    Draws,
    Barriers,
    Clears,
    Copies,
    Accel,
    Queries,
    Layer,
    ListStart,
    /// Rows that ran out of names or timestamps.
    Unattributed,
}

impl CardKind {
    pub const COUNT: usize = 10;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Compute,
        Self::Draws,
        Self::Barriers,
        Self::Clears,
        Self::Copies,
        Self::Accel,
        Self::Queries,
        Self::Layer,
        Self::ListStart,
        Self::Unattributed,
    ];

    pub fn of(row: &str) -> Self {
        const PREFIXES: [(&str, CardKind); 7] = [
            (DRAWS, CardKind::Draws),
            (BARRIER, CardKind::Barriers),
            (CLEAR, CardKind::Clears),
            (COPY, CardKind::Copies),
            (ACCEL, CardKind::Accel),
            (QUERY, CardKind::Queries),
            (LAYER, CardKind::Layer),
        ];
        match row {
            LIST_START | BEHIND_UPSCALER => Self::ListStart,
            LABELS_FULL | LIST_FULL => Self::Unattributed,
            "draws" => Self::Draws,
            _ => PREFIXES.iter().find(|(p, _)| row.starts_with(p)).map_or(Self::Compute, |&(_, kind)| kind),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Compute => "shader compute",
            Self::Draws => "draws",
            Self::Barriers => "barriers",
            Self::Clears => "clears",
            Self::Copies => "copies",
            Self::Accel => "acceleration structures",
            Self::Queries => "query resolves",
            Self::Layer => "layer",
            Self::ListStart => "list heads",
            Self::Unattributed => "unattributed",
        }
    }

    pub const fn is_shader(self) -> bool {
        matches!(self, Self::Compute | Self::Draws)
    }
}

/// What a barrier's row says of its barrier; `None` for any other row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierRow {
    pub layout: bool,
    pub all_commands: bool,
}

impl BarrierRow {
    pub fn of(row: &str) -> Option<Self> {
        let rest = row.strip_prefix(BARRIER)?;
        let what = rest.split_once(AFTER).map_or(rest, |(what, _)| what);
        Some(Self { layout: what.starts_with(LAYOUT), all_commands: what.ends_with(ALL_COMMANDS) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_sorted_by_what_it_is_and_not_by_the_shader_it_follows() {
        let rows = [
            ("compute 0123456789abcdef", CardKind::Compute),
            ("dispatches", CardKind::Compute),
            ("drawsomething [compute 3f]", CardKind::Compute),
            ("draws", CardKind::Draws),
            ("draws: mesh 1 + pixel 2", CardKind::Draws),
            ("barrier: memory, after draws: vertex 1", CardKind::Barriers),
            ("clear: depth 2560x1440 D32_SFLOAT, after compute 1", CardKind::Clears),
            ("copy: buffer up to 64 KiB, after compute 1", CardKind::Copies),
            ("acceleration structure: bottom-level build, after compute 1", CardKind::Accel),
            ("query: resolve, after draws: vertex 1", CardKind::Queries),
            ("layer: indirect clamp, after compute 1", CardKind::Layer),
            (LIST_START, CardKind::ListStart),
            (BEHIND_UPSCALER, CardKind::ListStart),
            (LABELS_FULL, CardKind::Unattributed),
            (LIST_FULL, CardKind::Unattributed),
        ];
        for (row, kind) in rows {
            assert_eq!(CardKind::of(row), kind, "{row}");
        }
        assert!(CardKind::ALL.iter().enumerate().all(|(i, &k)| k as usize == i));
    }

    #[test]
    fn a_barriers_row_says_what_it_does_and_the_shader_behind_it_does_not() {
        let of = |row| BarrierRow::of(row).map(|b| (b.layout, b.all_commands));
        assert_eq!(of("barrier: memory, after layer: layout, all commands"), Some((false, false)));
        assert_eq!(of("barrier: memory, all commands, after compute 1"), Some((false, true)));
        assert_eq!(of("barrier: layout 64x64 R8_UNORM, after compute 1"), Some((true, false)));
        assert_eq!(of("barrier: layout and more, all commands"), Some((true, true)));
        assert_eq!(of("compute 1"), None);
    }
}
