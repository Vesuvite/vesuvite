//! What a list uses that the card may have, when nobody can ever say that it is through with it: kept to the end of the process.

use super::*;

static KEPT: Mutex<Vec<Box<dyn std::any::Any + Send>>> = Mutex::new(Vec::new());

pub(super) fn for_good(what: &'static str, item: impl Send + 'static) {
    let mut kept = held(&KEPT);
    kept.push(Box::new(item));
    tracing::error!(what, kept = kept.len(), "frame generation: the device was lost at a submission, so the card may have the list and will never say when it is through: what it uses is kept to the end");
}

#[cfg(test)]
pub(crate) fn kept_for_test() -> usize {
    held(&KEPT).len()
}
