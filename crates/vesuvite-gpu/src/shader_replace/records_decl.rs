//! What a replacement under the records interface says of itself: the push plan beside its module, and which ray structures a bind can see to. One source for the layer
//! (`records.rs`) and the corpus gate, which includes this file by path, so the two never judge a replacement differently.

use vesuvite_gpu_abi::push_plan::{PlanWord, RootKind, RootWord, Side, StagePlan, What};

/// Dwords of a record, as the lists count the places of a table.
const VIEW_DWORDS: u32 = vesuvite_gpu_abi::view_record::VIEW_WORDS as u32;

/// What the way a replacement with `plan` reaches a ray structure asks for and a bind does not give. A bind sees to the structures whose slots it pushes, so each one of `views` (root parameter and dword, which today's form declares) has to have a slot word. Those it picks from the view heap its list holds as it is sent (`at_bind::hold_picked_structures`).
pub(super) fn no_structure(plan: &StagePlan, mut views: impl Iterator<Item = (u8, u32)>) -> Option<&'static str> {
    if plan.words.iter().any(|w| w.what == What::CardAddress) {
        Some("it reads a structure's instance table, whose address no record has")
    } else if views.any(|view| slot_word(plan, view).is_none()) {
        Some("it finds a structure's slot in a table in memory")
    } else {
        None
    }
}

/// The replacements whose two forms came out equal, by the digest of the records module as the driver gets it: a changed module is another one. One a line, `<hash>.<stage> <digest>`.
pub(super) const PROVEN: &str = include_str!("records_proven.txt");

pub(super) fn proven(list: &str, hash: &str, stage: &str, digest: u64) -> bool {
    let (name, digest) = (format!("{hash}.{stage}"), format!("{digest:016x}"));
    list.lines().any(|line| line.split('#').next().unwrap_or_default().split_whitespace().eq([&*name, &*digest]))
}

/// Why a replaced program has no form that runs on a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoForm {
    Missing,
    /// [`no_structure`].
    Structure(&'static str),
    /// Not in [`PROVEN`].
    Unproven,
    /// The card lacks what the module needs.
    Card(&'static str),
}

impl std::fmt::Display for NoForm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => f.write_str("there is none"),
            Self::Structure(why) | Self::Card(why) => f.write_str(why),
            Self::Unproven => f.write_str("nobody compared this module with its other form (records_proven.txt)"),
        }
    }
}

/// The form a card runs: `positions`, which fetches hit positions itself, where the card may (`fetches`) and there is one, else `standard`. What speaks against the one taken is never cured by the other.
pub(super) fn selected<'a, F>(
    [standard, positions]: [Option<&'a F>; 2],
    fetches: bool,
    plan: impl FnOnce(&F) -> &StagePlan,
    views: impl Iterator<Item = (u8, u32)>,
    proven: impl FnOnce(&F) -> bool,
    fits: impl FnOnce(&F) -> Result<(), &'static str>,
) -> Result<&'a F, NoForm> {
    let form = positions.filter(|_| fetches).or(standard).ok_or(NoForm::Missing)?;
    if let Some(why) = no_structure(plan(form), views) {
        return Err(NoForm::Structure(why));
    }
    if !proven(form) {
        return Err(NoForm::Unproven);
    }
    fits(form).map_err(NoForm::Card)?;
    Ok(form)
}

/// The word that holds the slot of the view at `dword` of the table at root parameter `slot`.
pub(super) fn slot_word(plan: &StagePlan, (slot, dword): (u8, u32)) -> Option<u8> {
    plan.words.iter().find(|w| (w.what, w.slot, u32::from(w.entry) * VIEW_DWORDS) == (What::Slot, slot, dword)).map(|w| w.at)
}

fn number<T: std::str::FromStr>(word: Option<&str>, what: &str) -> Result<T, String> {
    word.and_then(|w| w.parse().ok()).ok_or_else(|| format!("no number for {what}"))
}

/// The plan and the digest of its module, from the text `ship.py` writes.
pub(super) fn parse_plan(text: &str) -> Result<(StagePlan, u64), String> {
    let (mut side, mut persistent, mut left, mut far, mut module) = (None, None, None, None, None);
    let (mut roots, mut words) = (Vec::new(), Vec::new());
    for line in text.lines().filter(|line| !line.starts_with('#') && !line.trim().is_empty()) {
        let mut w = line.split_whitespace();
        match w.next().unwrap_or_default() {
            "module" => module = Some(u64::from_str_radix(w.next().unwrap_or_default(), 16).map_err(|e| format!("module: {e}"))?),
            "side" => {
                side = Some(match w.next() {
                    Some("First") => Side::First,
                    Some("Pixel") => Side::Pixel,
                    Some("Compute") => Side::Compute,
                    other => return Err(format!("side {other:?}")),
                });
            }
            "persistent" => {
                persistent = Some(match w.next() {
                    Some("none") => None,
                    slot => Some(number(slot, "the persistent table")?),
                });
            }
            "left-in-memory" => left = Some(number(w.next(), "entries left in memory")?),
            "far-root-reads" => far = Some(number(w.next(), "reads far behind a root view")?),
            "root" => {
                let slot = number(w.next(), "a root slot")?;
                let (kind, count, at) = (w.next(), number::<u8>(w.next(), "a root's words")?, number(w.next(), "a root's place")?);
                let kind = match kind {
                    Some("Table") => RootKind::Table,
                    Some("View") => RootKind::View,
                    Some("Constants") => RootKind::Constants(count),
                    other => return Err(format!("root kind {other:?}")),
                };
                if kind.words() != count {
                    return Err(format!("root {slot}: {count} words of {kind:?}"));
                }
                roots.push(RootWord { slot, kind, at });
            }
            "word" => {
                let (slot, entry, kind) = (number(w.next(), "a word's slot")?, number(w.next(), "a word's entry")?, w.next());
                let (end, at) = (number(w.next(), "a word's end")?, number(w.next(), "a word's place")?);
                let what = match kind {
                    Some("Slot") => What::Slot,
                    Some("Constant") => What::Constant { end },
                    Some("Records") => What::Records,
                    Some("TitleAddress") => What::TitleAddress,
                    Some("CardAddress") => What::CardAddress,
                    Some("Check") => What::Check { end },
                    other => return Err(format!("word kind {other:?}")),
                };
                words.push(PlanWord { slot, entry, what, at });
            }
            other => return Err(format!("a line that begins with {other:?}")),
        }
        if let Some(more) = w.next() {
            return Err(format!("{more:?} behind the end of {line:?}"));
        }
    }
    let missing = |what: &str| format!("it does not say {what}");
    let plan = StagePlan {
        side: side.ok_or_else(|| missing("its side"))?,
        roots,
        words,
        persistent: persistent.ok_or_else(|| missing("its persistent table"))?,
        left_in_memory: left.ok_or_else(|| missing("what is left in memory"))?,
        far_root_reads: far.ok_or_else(|| missing("whether reads through root views have an end"))?,
    };
    if plan.far_root_reads != 0 {
        return Err(format!("{} reads through root views can leave the card's memory", plan.far_root_reads));
    }
    plan.check().map_err(|fault| format!("its plan breaks a rule: {fault:?}"))?;
    Ok((plan, module.ok_or_else(|| missing("its module"))?))
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the bytes): the name of its dumps (`VKD3D_SHADER_DUMP_PATH`).
pub(super) fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b))
}
