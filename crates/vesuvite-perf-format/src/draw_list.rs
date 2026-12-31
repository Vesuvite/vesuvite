//! The pipelines a capture records one whole draw or dispatch of each of, by the hashes of their shaders.

/// First line of a list file; `VSV_CAPTURE_PAIRS` names the file.
pub const DRAW_LIST_HEADER: &str = "vesuvite-capture-draws 1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedPipeline {
    /// The vertex, mesh or compute shader.
    pub geometry: u64,
    /// `None` for a pipeline without a pixel stage, as every compute pipeline is.
    pub pixel: Option<u64>,
    /// The rest of its line.
    pub note: String,
}

impl ListedPipeline {
    /// How the file's report names it.
    pub fn label(&self) -> String {
        let pixel = self.pixel.map_or("-".to_owned(), |p| format!("{p:016x}"));
        format!("{:016x} {pixel} {}", self.geometry, self.note).trim_end().to_owned()
    }
}

/// One pipeline per line: `<vertex, mesh or compute hash> <pixel hash or -> [any text]`; a line that starts with `#` is a remark. `limit-gib <n>`, or the remark `# limit-gib <n>`, changes how much the capture may store.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawList {
    pub pipelines: Vec<ListedPipeline>,
    /// What the capture may add to the blob store.
    pub limit_gib: u64,
}

/// The limit of a list without a line `limit-gib <n>`.
pub const DEFAULT_LIMIT_GIB: u64 = 8;

/// More pipelines than this are no list for one capture.
pub const MAX_LISTED: usize = 4096;

impl DrawList {
    pub fn is_header(text: &str) -> bool {
        text.lines().next().map(str::trim) == Some(DRAW_LIST_HEADER)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let hash = |raw: &str| (raw.len() == 16).then(|| u64::from_str_radix(raw, 16).ok()).flatten();
        let mut pipelines: Vec<ListedPipeline> = Vec::new();
        let mut limit_gib = DEFAULT_LIMIT_GIB;
        for line in text.lines().skip(1).map(str::trim).filter(|l| !l.is_empty()) {
            // As a remark too, which readers that know no limit pass over.
            if let Some(limit) = line.trim_start_matches('#').trim_start().strip_prefix("limit-gib ") {
                let number = limit.split_whitespace().next().and_then(|n| n.parse().ok());
                limit_gib = number.filter(|n| (1..=1024).contains(n)).ok_or_else(|| format!("{line:?} is no limit of 1 to 1024 GiB"))?;
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let mut words = line.split_whitespace();
            let geometry = words.next().and_then(hash);
            let pixel = words.next().and_then(|w| if w == "-" { Some(None) } else { hash(w).map(Some) });
            let (Some(geometry), Some(pixel)) = (geometry, pixel) else {
                return Err(format!("{line:?} is not \"<16-digit vertex, mesh or compute hash> <pixel hash or -> [text]\""));
            };
            if pipelines.iter().any(|p| (p.geometry, p.pixel) == (geometry, pixel)) {
                return Err(format!("{line:?} is listed twice"));
            }
            pipelines.push(ListedPipeline { geometry, pixel, note: words.collect::<Vec<_>>().join(" ") });
        }
        if pipelines.is_empty() || pipelines.len() > MAX_LISTED {
            return Err(format!("the list names {} pipelines, not 1 to {MAX_LISTED}", pipelines.len()));
        }
        Ok(Self { pipelines, limit_gib })
    }

    pub fn find(&self, geometry: u64, pixel: Option<u64>) -> Option<usize> {
        self.pipelines.iter().position(|p| (p.geometry, p.pixel) == (geometry, pixel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PairSelection;

    #[test]
    fn a_list_names_pipelines_by_both_shaders() {
        let text = format!("{DRAW_LIST_HEADER}\n# remark\n000000000000000a 000000000000000b 0.36 ms hair\n000000000000000a -\n");
        let selection = PairSelection::parse_with("/tmp/list", |_| Ok(text)).expect("a list");
        assert!(!selection.is_list(), "no list of pairs");
        let list = selection.draws().expect("a list of draws");
        assert_eq!((list.find(10, Some(11)), list.find(10, None), list.find(11, Some(10))), (Some(0), Some(1), None));
        assert_eq!(list.pipelines[0].label(), "000000000000000a 000000000000000b 0.36 ms hair");
        assert_eq!(list.limit_gib, DEFAULT_LIMIT_GIB);
        let raised = DrawList::parse(&format!("{DRAW_LIST_HEADER}\nlimit-gib 14\n000000000000000a -")).expect("a list");
        assert_eq!((raised.limit_gib, raised.pipelines.len()), (14, 1));
        let remark = DrawList::parse(&format!("{DRAW_LIST_HEADER}\n# noon\n# limit-gib 24 a run of 382\n000000000000000a -")).expect("a list");
        assert_eq!((remark.limit_gib, remark.pipelines.len()), (24, 1));
        for bad in ["limit-gib 0\n000000000000000a -", "# limit-gib many\n000000000000000a -", "", "a b", "000000000000000a", "000000000000000a -\n000000000000000a -"] {
            assert!(DrawList::parse(&format!("{DRAW_LIST_HEADER}\n{bad}")).is_err(), "{bad:?}");
        }
    }

    #[test]
    #[ignore = "reads the lists named in VSV_DRAW_LISTS"]
    fn the_lists_of_a_run_are_read() {
        for file in std::env::split_paths(&std::env::var_os("VSV_DRAW_LISTS").expect("VSV_DRAW_LISTS names files")) {
            let selection = PairSelection::parse(file.to_str().expect("a path of words")).unwrap_or_else(|why| panic!("{}: {why}", file.display()));
            let list = selection.draws().expect("a list of draws");
            println!("{}: {} lines, {} of them without a pixel stage, {} GiB", file.display(), list.pipelines.len(), list.pipelines.iter().filter(|p| p.pixel.is_none()).count(), list.limit_gib);
        }
    }
}
