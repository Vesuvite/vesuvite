//! Which programs of a corpus were asked and which got no module, against what b41f44dab's compiler left out of its records form.
use std::collections::{BTreeMap, BTreeSet};

/// `created-shaders.bin` as b41f44dab was asked of it: its digest, all programs, pixel programs.
const KNOWN: (&str, usize, usize) = ("7095806453b75968fd22b36f2105fde1a61f9606b9df5a2e393e0f4c501e2d70", 19_066, 8_529);

/// Title and reason.
fn left_out() -> BTreeMap<&'static str, &'static str> {
    let lines = include_str!("refused_on_records.txt").lines().filter(|line| !line.starts_with('#'));
    lines.map(|line| line.split_once(' ').expect("a title and a reason")).collect()
}

/// The titles `TEST_CFG_IDS` asks for; none for all.
pub fn asked_ids() -> Vec<String> {
    let ids = std::env::var("TEST_CFG_IDS").unwrap_or_default();
    let ids: BTreeSet<String> = ids.split(',').filter(|id| !id.is_empty()).map(str::to_ascii_lowercase).collect();
    ids.into_iter().collect()
}

/// How many programs of `corpus`, or pixel programs of it, a run without `TEST_CFG_IDS` asks; `None` for a corpus nobody counted.
pub fn known_count(corpus: &[u8], pixel: bool) -> Option<usize> {
    let known = blake3::hash(corpus).to_hex().as_str() == KNOWN.0;
    known.then_some(if pixel { KNOWN.2 } else { KNOWN.1 })
}

/// Counts `rows`, a title and the refusal's text each, prints them and names every one b41f44dab had otherwise.
pub fn check(what: &str, count: Option<usize>, rows: &[(String, Option<String>)]) -> Result<(), String> {
    let before = left_out();
    let mut reasons = BTreeMap::<&str, usize>::new();
    let mut wrong = Vec::new();
    for (title, refused) in rows {
        let expected = before.get(title.as_str()).copied();
        match (refused, expected) {
            (None, None) => {}
            (Some(why), Some(reason)) if why.ends_with(reason) => *reasons.entry(reason).or_default() += 1,
            _ => wrong.push(format!("{title}: {refused:?}, before {expected:?}")),
        }
    }
    let left: usize = reasons.values().sum();
    println!("{what}: {} asked, {} admitted, {left} left out {reasons:?}, {} not as before", rows.len(), rows.len() - left - wrong.len(), wrong.len());
    if count.is_some_and(|count| count != rows.len()) {
        return Err(format!("{what}: {} programs asked, {count:?} before", rows.len()));
    }
    if wrong.is_empty() { Ok(()) } else { Err(format!("{what}: {} not as before:\n{}", wrong.len(), wrong.join("\n"))) }
}
