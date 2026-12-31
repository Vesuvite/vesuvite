//! The words the program is started with.

/// Asks for work on the card, which is off without it.
const WORK: &str = "--work";
/// Looks only at devices with this in their name.
const NAME: &str = "--device-name";
/// The parent's word to a child: which device, from 0.
const INDEX: &str = "--device";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words {
    pub work: bool,
    pub name: Option<String>,
    pub index: Option<usize>,
}

impl Words {
    /// `None` for a word nobody knows, or one without what belongs to it.
    pub fn read(all: impl IntoIterator<Item = String>) -> Option<Self> {
        let mut words = Self::default();
        let mut all = all.into_iter();
        while let Some(word) = all.next() {
            match word.as_str() {
                WORK => words.work = true,
                NAME => words.name = Some(all.next().filter(|part| !part.trim().is_empty() && !part.starts_with("--"))?),
                INDEX => words.index = Some(all.next()?.parse().ok()?),
                _ => return None,
            }
        }
        Some(words)
    }

    /// The words for the child that looks at device `index`.
    pub fn for_child(&self, index: usize) -> Vec<String> {
        let mut all = vec![INDEX.to_owned(), index.to_string()];
        all.extend(self.work.then(|| WORK.to_owned()));
        all.extend(self.name.iter().flat_map(|part| [NAME.to_owned(), part.clone()]));
        all
    }

    /// Whether a device of this name is to be looked at; capitals do not count.
    pub fn wants(&self, device: &str) -> bool {
        self.name.as_ref().is_none_or(|part| device.to_lowercase().contains(&part.trim().to_lowercase()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(all: &[&str]) -> Option<Words> {
        Words::read(all.iter().map(|&word| word.to_owned()))
    }

    #[test]
    fn a_child_gets_what_its_parent_was_told() {
        assert_eq!(read(&[]), Some(Words::default()), "no work, every device");
        for all in [&["--work"][..], &["--device-name", "4090"], &["--work", "--device-name", "RTX 4090"], &["--device-name", "radv", "--work"]] {
            let parent = read(all).unwrap();
            assert_eq!(Words::read(parent.for_child(2)), Some(Words { index: Some(2), ..parent }));
        }
    }

    #[test]
    fn a_word_nobody_knows_starts_nothing() {
        for all in [&["--works"][..], &["work"], &["--device-name"], &["--device-name", " "], &["--device-name", "--work"], &["--device", "x"]] {
            assert_eq!(read(all), None, "{all:?}");
        }
    }

    #[test]
    fn a_device_is_chosen_by_a_part_of_its_name() {
        let words = read(&["--device-name", "radv"]).unwrap();
        assert!(words.wants("AMD Ryzen 9 7900X 12-Core Processor (RADV RAPHAEL_MENDOCINO)") && !words.wants("NVIDIA GeForce RTX 4090"));
        assert!(Words::default().wants("anything"));
    }
}
