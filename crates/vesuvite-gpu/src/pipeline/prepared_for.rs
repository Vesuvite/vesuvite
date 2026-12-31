//! That a folder of pipelines was made for records, noted in a file beside them. One of an older build may say `lists`: a run over it makes every pipeline again, which takes minutes and looks like a fault if nobody says why. Written once they are made, so a start that was broken off says it again.

use std::io;
use std::path::{Path, PathBuf};

const FILE: &str = "prepared-for.txt";
const RECORDS: &str = "records";

fn file(pipelines: &Path) -> PathBuf {
    pipelines.join(FILE)
}

/// What stands in the file of `pipelines`; `None` if there is none.
fn noted(pipelines: &Path) -> io::Result<Option<String>> {
    match std::fs::read_to_string(file(pipelines)) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

fn has_records(text: &str) -> bool {
    text.lines().any(|line| line == RECORDS)
}

/// Notes that the pipelines in the folder `pipelines` are made for records.
pub fn note(pipelines: &Path) -> io::Result<()> {
    if noted(pipelines)?.is_some_and(|text| has_records(&text)) {
        return Ok(());
    }
    // Never half a file: a second process may read it now.
    let half = pipelines.join(format!("{FILE}.{}", std::process::id()));
    std::fs::write(&half, format!("{RECORDS}\n"))?;
    std::fs::rename(&half, file(pipelines))
}

/// What to say at the start of a run over the folder `pipelines`; nothing if they are for records, or if nobody noted what they are for.
pub fn missing(pipelines: &Path) -> Option<String> {
    let text = match noted(pipelines) {
        Ok(text) => text?,
        Err(e) => return Some(format!("what the pipelines in {} were made for cannot be read: {e}", pipelines.display())),
    };
    if has_records(&text) {
        return None;
    }
    let made: Vec<&str> = text.lines().collect();
    Some(format!("the pipelines in {} were made for a run on {}, and this one is on {RECORDS}", pipelines.display(), made.join(" and ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_of_an_older_build_for_lists_is_told_and_no_other() {
        let dir = std::env::temp_dir().join(format!("vesuvite-prepared-for-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(missing(&dir), None, "nobody noted it: an older store");
        std::fs::write(dir.join(FILE), "lists\n").unwrap();
        let said = missing(&dir).expect("said");
        assert!(said.contains("run on lists, and this one is on records"), "{said}");
        note(&dir).unwrap();
        note(&dir).unwrap();
        assert_eq!(missing(&dir), None);
        std::fs::write(dir.join(FILE), "lists\nrecords\n").unwrap();
        assert_eq!(missing(&dir), None, "an older build made both");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "nothing half written is left");
        std::fs::remove_file(dir.join(FILE)).unwrap();
        std::fs::create_dir(dir.join(FILE)).unwrap();
        assert!(missing(&dir).is_some_and(|said| said.contains("cannot be read")) && note(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
