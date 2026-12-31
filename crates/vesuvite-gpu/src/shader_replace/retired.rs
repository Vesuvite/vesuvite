//! The hand-written replacements that builds do without, for every system: the title's own program runs, as the translator makes it. Their sources stay in `shaders/replace` as yardsticks.

pub const RETIRED_COMPUTE: &[&str] = &[
    "136986812880cead",
    "a1bf269d5b19f025",
    "1aa247ed3653b616",
    "6871d6e4b3ac9a10",
    "926c46bab3b86bd6",
    "a10179ab7eda0dc3",
    "191ecaed66eea3b1",
    "b96880482a17f632",
    "b1eb5db361c10621",
    "c07823591d4c66c0",
    "2561af9577c47289",
    "7c1419b5888b6d38",
    "1f1fbd86759b3da2",
];

pub const RETIRED_PIXEL: &[&str] = &[
    "c3f65a5eb6b8cbb3",
    "7c649c422f6208e4",
];

pub fn is_retired(hash: &str, stage: &str) -> bool {
    let of = |name: &str, list: &[&str]| stage.eq_ignore_ascii_case(name) && list.iter().any(|h| h.eq_ignore_ascii_case(hash));
    of("compute", RETIRED_COMPUTE) || of("pixel", RETIRED_PIXEL)
}
