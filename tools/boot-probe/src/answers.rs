//! The last lines: one answer a question.

use crate::verdict::Wish;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Yes(String),
    /// Yes, but at the title's address + this K: never a yes for the title's own addresses.
    AtK(u64, String),
    No(String),
    NotTried(String),
}

impl Answer {
    pub fn is_yes(&self) -> bool {
        matches!(self, Self::Yes(_))
    }

    fn words(&self) -> String {
        let (word, more) = match self {
            Self::Yes(more) => ("YES", more),
            Self::AtK(k, more) => return format!("YES, at title + K (K = {k:#x}; {more})"),
            Self::No(more) => ("NO", more),
            Self::NotTried(more) => ("NOT TRIED", more),
        };
        if more.is_empty() { word.into() } else { format!("{word} ({more})") }
    }
}

/// The line of the work on the card.
pub fn work_line(work: &Answer) -> String {
    format!("12. The card reads and writes through these addresses (--work): {}", work.words())
}

#[derive(Clone)]
pub struct Answers {
    pub own: Answer,
    pub offset: Answer,
    /// The offset that works, where the wish goes, and whether vesuvite's rule gives it.
    pub found: Option<(u64, Wish, bool)>,
    pub sparse: Answer,
    pub cpu: Answer,
    pub placed: Answer,
    /// Low addresses by our own `amdgpu_va_range_alloc`.
    pub low: Answer,
    /// RAM at the title's address, imported for the card at that address.
    pub shared: Answer,
    pub demands: Answer,
    /// All memory of vesuvite's start in full size, at once: what the verdict rests on.
    pub full: Answer,
    /// More than that; no verdict rests on it.
    pub stress: Answer,
    /// Reads and writes by the card; `None` where nobody asked for them.
    pub work: Option<Answer>,
}

impl Answers {
    /// Every question open for the same reason.
    pub fn open(why: &str, cpu: Answer) -> Self {
        let open = || Answer::NotTried(why.into());
        Self { own: open(), offset: open(), found: None, sparse: open(), cpu, placed: open(), low: open(), shared: open(), demands: open(), full: open(), stress: open(), work: None }
    }

    fn way(&self) -> String {
        let addresses = match (&self.found, &self.own) {
            (Some((0, Wish::Buffer, _)), _) => "the title's own addresses, asked of the buffer, as on NVIDIA under Linux".into(),
            (Some((0, wish, _)), _) => format!("the title's own addresses, {}: vesuvite must learn to ask that way", wish.words()),
            // Before K, which every shader would have to know.
            _ if self.low.is_yes() => "the title's own addresses by way L: this program answers the driver's address function".into(),
            (Some((k, wish, true)), _) => format!("a fixed offset K = {k:#x}, {}: vesuvite must learn K", wish.words()),
            (Some((k, wish, false)), _) => format!("a fixed offset such as K = {k:#x}, {}: vesuvite must learn K, and its rule for K does not find one here", wish.words()),
            (None, Answer::NotTried(_)) => "unknown".into(),
            (None, _) => "none found".into(),
        };
        let ram = if !self.placed.is_yes() && self.shared.is_yes() { "; shared RAM in place of mapped card memory" } else { "" };
        let sizes = if matches!(self.full, Answer::No(_)) { "; BUT not in full size, see above" } else { "" };
        addresses + ram + sizes
    }

    /// Whether today's vesuvite could start, as far as this program sees.
    fn today(&self) -> Answer {
        let needs = [("own addresses", &self.own), ("sparse buffer", &self.sparse), ("CPU addresses", &self.cpu), ("placed map", &self.placed), ("demands", &self.demands), ("full sizes", &self.full)];
        // Where the card was asked to work, a start rests on that too.
        let needs: Vec<_> = needs.into_iter().chain(self.work.as_ref().map(|work| ("work on the card", work))).collect();
        let short: Vec<_> = needs.iter().filter(|(_, a)| !a.is_yes()).map(|&(name, _)| name).collect();
        if needs.iter().any(|(_, a)| matches!(a, Answer::No(_))) || matches!(self.found, Some((k, wish, _)) if k != 0 || wish != Wish::Buffer) {
            Answer::No(if short.is_empty() { "the wish must go elsewhere".into() } else { format!("not met: {}", short.join(", ")) })
        } else if short.is_empty() {
            Answer::Yes("as far as this program sees".into())
        } else {
            Answer::NotTried(format!("open: {}", short.join(", ")))
        }
    }

    pub fn lines(&self) -> Vec<String> {
        let all = [
            ("1. Buffers at the title's own addresses", self.own.words()),
            ("2. Buffers at a fixed offset K", self.offset.words()),
            ("3. A sparse buffer at such an address", self.sparse.words()),
            ("4. The process can keep the title's CPU addresses", self.cpu.words()),
            ("5. Card memory mapped at an address of our choice", self.placed.words()),
            ("6. Way L, low addresses through libdrm (AMD, Linux)", self.low.words()),
            ("7. RAM at the title's address, shared with the card at that address", self.shared.words()),
            ("8. Everything else vesuvite's start demands", self.demands.words()),
            ("9. All memory of vesuvite's start in full size, at once (mix 1)", self.full.words()),
            ("10. The same with more than vesuvite starts with (mix 2, stress)", self.stress.words()),
            ("11. Could vesuvite as it is today start here", self.today().words()),
        ];
        let way = ("Way for vesuvite", self.way());
        let line = |(question, answer): (&str, String)| format!("{question}: {answer}");
        all.into_iter().map(line).chain(self.work.as_ref().map(work_line)).chain([line(way)]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yes() -> Answer {
        Answer::Yes(String::new())
    }

    fn all_yes(k: u64, wish: Wish) -> Answers {
        Answers { own: yes(), offset: yes(), found: Some((k, wish, true)), sparse: yes(), cpu: yes(), placed: yes(), low: yes(), shared: yes(), demands: yes(), full: yes(), stress: yes(), work: None }
    }

    #[test]
    fn today_needs_the_own_addresses_by_the_buffer_and_every_answer() {
        assert!(all_yes(0, Wish::Buffer).today().is_yes());
        assert!(matches!(all_yes(0, Wish::Memory).today(), Answer::No(_)));
        assert!(matches!(all_yes(1 << 40, Wish::Buffer).today(), Answer::No(_)));
        assert!(matches!(Answers { placed: Answer::No("x".into()), ..all_yes(0, Wish::Buffer) }.today(), Answer::No(why) if why.contains("placed map")));
        assert!(matches!(Answers::open("x", yes()).today(), Answer::NotTried(_)));
        assert_eq!(Answers::open("x", yes()).way(), "unknown");
        let no = || Answer::No(String::new());
        let amd = Answers { found: None, own: no(), offset: no(), ..all_yes(0, Wish::Buffer) };
        assert!(amd.way().contains("way L") && matches!(amd.today(), Answer::No(_)), "a way for vesuvite, not for the one of today");
        let both = Answers { found: Some((1 << 40, Wish::Memory, true)), own: no(), ..all_yes(0, Wish::Buffer) };
        assert!(both.way().contains("way L") && !both.way().contains("BUT"), "way L before K");
        assert!(Answers { low: no(), full: no(), ..both }.way().contains("offset K") , "K where way L is not");
        assert!(Answers { full: no(), ..all_yes(0, Wish::Buffer) }.way().ends_with("BUT not in full size, see above"));
        let plain = all_yes(0, Wish::Buffer).lines();
        let worked = Answers { work: Some(yes()), ..all_yes(0, Wish::Buffer) }.lines();
        assert!(worked.len() == plain.len() + 1 && worked[..11] == plain[..11] && worked[12] == plain[11], "without --work the lines are what they were");
        let at_k = |k| Answer::AtK(k, "right".into());
        let k = 0xffff_a000_0000_0000;
        assert_eq!(at_k(k).words(), "YES, at title + K (K = 0xffffa00000000000; right)");
        assert!(!at_k(k).is_yes(), "not the title's own addresses");
        let offset = Answers { own: no(), low: no(), full: at_k(k), stress: at_k(k), work: Some(at_k(k)), ..all_yes(k, Wish::Memory) };
        assert!(matches!(offset.today(), Answer::No(why) if why.contains("work on the card")));
        assert!(offset.way().contains("vesuvite must learn K") && !offset.way().contains("BUT"));
        for (work, starts) in [(yes(), true), (at_k(k), false), (no(), false), (Answer::NotTried("x".into()), false)] {
            assert_eq!(Answers { work: Some(work), ..all_yes(0, Wish::Buffer) }.today().is_yes(), starts);
        }
        let tight = Answers { stress: no(), ..all_yes(0, Wish::Buffer) };
        assert!(tight.today().is_yes() && !tight.way().contains("BUT"), "stress is told, and nothing rests on it");
        assert!(matches!(Answers { full: no(), ..all_yes(0, Wish::Buffer) }.today(), Answer::No(_)));
        let windows = Answers { placed: no(), ..all_yes(0, Wish::Buffer) };
        assert!(windows.way().ends_with("shared RAM in place of mapped card memory") && matches!(windows.today(), Answer::No(_)));
    }
}
