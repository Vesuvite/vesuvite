//! What the CPU found of the reads by address of each case, kept beside the results: a case goes to the card only with an answer for its very modules.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::super::records::captured::Reach;
use super::super::records::plan::RecordsSet;

/// BLAKE3 of a module's words, little endian.
pub fn hash(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    blake3::hash(&bytes).to_hex().to_string()
}

/// The modules of a case, each by stage, program and hash.
pub fn modules(set: Option<&RecordsSet>) -> Vec<String> {
    let name = |s: &super::super::records::plan::RecordsStage| format!("{:?} {:016x} blake3 {}", s.role, s.shader_hash, hash(&s.spirv_words));
    set.into_iter().flat_map(|s| &s.stages).map(name).collect()
}

#[derive(Serialize, Deserialize)]
struct Line {
    case: String,
    modules: Vec<String>,
    reach: Reach,
}

pub struct Checked {
    path: PathBuf,
    by_case: BTreeMap<(String, Vec<String>), Reach>,
}

impl Checked {
    /// The answers beside the results file `out`.
    pub fn read(out: &Path) -> Result<Self, String> {
        let path = out.with_extension("reach");
        let text = match std::fs::read_to_string(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            text => text.map_err(|e| format!("{}: {e}", path.display()))?,
        };
        let mut by_case = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let Line { case, modules, reach } = serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", path.display(), i + 1))?;
            by_case.insert((case, modules), reach);
        }
        Ok(Self { path, by_case })
    }

    pub fn add(&mut self, case: &str, modules: &[String], reach: &Reach) -> Result<(), String> {
        let line = Line { case: case.to_owned(), modules: modules.to_vec(), reach: reach.clone() };
        let text = serde_json::to_string(&line).map_err(|e| e.to_string())? + "\n";
        let open = std::fs::OpenOptions::new().create(true).append(true).open(&self.path);
        open.and_then(|mut f| f.write_all(text.as_bytes())).map_err(|e| format!("{}: {e}", self.path.display()))?;
        self.by_case.insert((line.case, line.modules), line.reach);
        Ok(())
    }

    pub fn of(&self, case: &str, modules: &[String]) -> Option<&Reach> {
        self.by_case.get(&(case.to_owned(), modules.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_holds_for_its_very_modules_and_outlives_the_process() {
        let out = std::env::temp_dir().join(format!("checked-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(out.with_extension("reach"));
        let (one, other) = (["a".to_owned()], ["b".to_owned()]);
        let mut checked = Checked::read(&out).unwrap();
        checked.add("case", &one, &Reach::Open("why".into())).unwrap();
        let again = Checked::read(&out).unwrap();
        assert_eq!(again.of("case", &one), Some(&Reach::Open("why".into())));
        assert_eq!((again.of("case", &other), again.of("another", &one)), (None, None));
        std::fs::remove_file(out.with_extension("reach")).unwrap();
    }
}
