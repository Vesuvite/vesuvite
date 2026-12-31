use std::collections::HashMap;

use crate::v1::StringEntry;

/// Interns strings to 1-based ids (0 means absent) and tracks unemitted entries.
#[derive(Default, Debug)]
pub struct Interner {
    ids: HashMap<String, u32>,
    pending: Vec<(u32, String)>,
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = self.ids.len() as u32 + 1;
        self.ids.insert(s.to_owned(), id);
        self.pending.push((id, s.to_owned()));
        id
    }

    pub fn intern_opt(&mut self, s: &str) -> u32 {
        if s.is_empty() { 0 } else { self.intern(s) }
    }

    pub fn take_new(&mut self) -> Vec<StringEntry> {
        let entries = self
            .pending
            .drain(..)
            .map(|(id, value)| StringEntry { id, value })
            .collect();
        if self.pending.capacity() > 64 {
            self.pending.shrink_to(64);
        }
        entries
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn contains(&self, s: &str) -> bool {
        self.ids.contains_key(s)
    }
}

/// Resolves 1-based string ids back to text for capture readers.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct StringTable {
    by_id: HashMap<u32, String>,
}

impl StringTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_entries(entries: &[StringEntry]) -> Self {
        let mut table = Self::new();
        for entry in entries {
            table.insert(entry.id, entry.value.clone());
        }
        table
    }

    pub fn insert(&mut self, id: u32, value: String) {
        if id != 0 {
            self.by_id.insert(id, value);
        }
    }

    pub fn resolve(&self, id: u32) -> Option<&str> {
        if id == 0 {
            return None;
        }
        self.by_id.get(&id).map(String::as_str)
    }

    pub fn resolve_or<'a>(&'a self, id: u32, fallback: &'a str) -> &'a str {
        self.resolve(id).unwrap_or(fallback)
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }
}
