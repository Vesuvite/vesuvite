use crate::interner::Interner;
use crate::v1;

/// One ended part of a camera flight, its name not yet interned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StretchRow {
    pub name: String,
    pub part: v1::StretchPart,
    pub start_ns: u64,
    pub end_ns: u64,
    /// Textures and geometry unpacked during it.
    pub loaded_bytes: u64,
    /// Its seconds with more than 1 MB of that, together.
    pub loading_ms: u64,
    pub started_loading: bool,
}

impl StretchRow {
    pub(crate) fn into_message(self, interner: &mut Interner) -> v1::Stretch {
        v1::Stretch {
            name_id: interner.intern(&self.name),
            part: self.part as i32,
            start_ns: self.start_ns,
            end_ns: self.end_ns,
            loaded_bytes: self.loaded_bytes,
            loading_ms: self.loading_ms,
            started_loading: self.started_loading,
        }
    }
}
