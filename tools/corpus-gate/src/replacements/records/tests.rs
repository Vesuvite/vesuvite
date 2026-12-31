use super::super::tests::{clean_cs_native, push_module, root_param, temp_dir, write_records};
use super::*;
use crate::parity::{ParityBaselineConfig, PinnedReplacement, ShaderId};
use vesuvite_shader::RootType;

const HASH: u64 = 0x002e_93a6_cc2a_a355;
const PLAN: &str = "root 0 Table 1 4\nroot 1 Table 1 5\nword 1 3 Slot 0 6\n";

fn view(slot: u8, dword: u32) -> ReplacementView {
    ReplacementView { k: 0, slot, dword, positions: false }
}

fn title() -> NativeProgram {
    clean_cs_native(vec![root_param(4, 1, RootType::Table, 0), root_param(5, 1, RootType::Table, 1)], Vec::new(), 8)
}

/// The codes of what is wrong with a module that reads `words`, under the plan `lines`, for `views`.
fn told(words: &[u32], lines: &str, views: &[ReplacementView], native: &NativeProgram) -> Vec<&'static str> {
    told_of(&push_module(words), lines, views, native)
}

fn told_of(module: &[u32], lines: &str, views: &[ReplacementView], native: &NativeProgram) -> Vec<&'static str> {
    let dir = temp_dir("records");
    write_records(&dir, HASH, module, lines);
    let module = read(&dir.join(FOLDER).join(format!("{HASH:016x}.compute.spv")), HASH, HwStage::Cs, false);
    std::fs::remove_dir_all(&dir).expect("removed");
    faults(&module.expect("a form"), views, Some(native)).into_iter().map(|(code, _)| code).collect()
}

#[test]
fn a_form_reads_what_its_plan_gives_and_its_structures_by_their_slots() {
    let views = [view(1, 24)];
    let none: [&str; 0] = [];
    assert_eq!(told(&[0, 1, 2, 5, 6], PLAN, &views, &title()), none);
    assert_eq!(told(&[6, 7], PLAN, &views, &title()), ["records_push_word_not_planned"]);
    assert_eq!(told(&[5], PLAN, &views, &title()), ["records_structure_not_read"], "planned and never read");
    assert_eq!(told(&[6], PLAN, &[view(1, 16)], &title()), ["records_structure_not_pushed"], "entry 2, not 3");
    assert_eq!(told(&[6], PLAN, &[view(0, 24)], &title()), ["records_structure_not_pushed"], "the other table");
}

#[test]
fn the_roots_of_a_plan_are_the_titles() {
    let one_less = clean_cs_native(vec![root_param(5, 1, RootType::Table, 1)], Vec::new(), 8);
    assert_eq!(told(&[6], PLAN, &[view(1, 24)], &one_less), ["records_roots_differ"]);
}

#[test]
fn a_plan_of_another_module_is_refused() {
    let dir = temp_dir("records-other");
    write_records(&dir, HASH, &push_module(&[6]), PLAN);
    let path = dir.join(FOLDER).join(format!("{HASH:016x}.compute.spv"));
    let bytes: Vec<u8> = push_module(&[5]).into_iter().flat_map(u32::to_le_bytes).collect();
    std::fs::write(&path, bytes).expect("written");
    let said = read(&path, HASH, HwStage::Cs, false);
    std::fs::remove_dir_all(&dir).expect("removed");
    assert!(said.is_err_and(|why| why.contains("another module")));
}

#[test]
fn a_word_of_push_data_lies_where_offset_and_stride_say() {
    use vesuvite_shader::emit_spirv::types::dec;
    let patched = |from: [u32; 3], to: u32| {
        let mut words = push_module(&[6]);
        let at = words.windows(3).position(|w| w == from).expect("the decoration");
        words[at + 2] = to;
        words
    };
    let told = |module: &[u32]| told_of(module, PLAN, &[view(1, 24)], &title());
    // Index 6, but the array begins at word 1, or has every other word.
    let not_planned = ["records_push_word_not_planned", "records_structure_not_read"];
    assert_eq!(told(&patched([0, dec::OFFSET, 0], 4)), not_planned);
    assert_eq!(told(&patched([6, dec::ARRAY_STRIDE, 4], 8)), not_planned);
}

/// A replacement of `title_be` with made-up forms, each `(positions, plan)`.
fn artifact(title_be: u64, forms: &[(bool, &str)]) -> ReplacementArtifact {
    let head = "module 0\nside Compute\npersistent none\nleft-in-memory 0\nfar-root-reads 0\n";
    let form = |&(positions, lines): &(bool, &str)| RecordsModule {
        path: PathBuf::from(if positions { "positions" } else { "standard" }),
        words: push_module(&[6]),
        plan: parse_plan(&format!("{head}{lines}")).expect("a plan").0,
        positions,
        proven: true,
    };
    ReplacementArtifact {
        variant: super::super::PRIMARY_VARIANT.into(),
        title_be,
        stage: HwStage::Cs,
        path: PathBuf::from("made up"),
        raw_words: Vec::new(),
        remapped_words: Vec::new(),
        heap: false,
        views: vec![view(1, 24)],
        interface: None,
        required_static_samplers: Vec::new(),
        view_map: None,
        records: forms.iter().map(form).collect(),
    }
}

/// The codes of what [`check`] says of `art`, and the programs it names as those that need position fetch.
fn judged(art: &ReplacementArtifact) -> (Vec<&'static str>, Vec<u64>) {
    let (mut checked, mut codes) = (Checked::default(), Vec::new());
    check(art, None, &mut checked, |code, _| codes.push(code));
    (codes, checked.only_with_position_fetch.into_iter().collect())
}

/// A form that could be bound, but that no card takes, is none: a card with position fetch takes the form that fetches, and one without takes the other.
#[test]
fn a_program_runs_by_the_form_the_engine_takes_and_by_no_other() {
    const BY_ADDRESS: &str = "root 0 Table 1 4\nroot 1 Table 1 5\nword 1 3 Slot 0 6\nword 1 3 CardAddress 0 7\n";
    let listed = NEED_POSITION_FETCH[0];
    assert_eq!(judged(&artifact(HASH, &[(false, PLAN)])), (vec![], vec![]));
    assert_eq!(judged(&artifact(listed, &[(false, BY_ADDRESS), (true, PLAN)])), (vec![], vec![listed]));
    assert_eq!(judged(&artifact(HASH, &[(false, BY_ADDRESS), (true, PLAN)])).0, ["records_no_form_without_position_fetch"], "one more than is listed");
    assert_eq!(judged(&artifact(listed, &[(false, PLAN), (true, PLAN)])).0, ["records_position_fetch_not_needed"]);
    assert_eq!(judged(&artifact(HASH, &[(false, PLAN), (true, BY_ADDRESS)])).0, ["records_no_form_runs"], "the standard form is not taken in its place");
    assert_eq!(judged(&artifact(HASH, &[(false, PLAN), (true, PLAN)])), (vec![], vec![]));
    assert_eq!(judged(&artifact(listed, &[(true, PLAN)])), (vec![], vec![listed]), "no standard form at all");
    assert_eq!(judged(&artifact(HASH, &[(true, PLAN)])).0, ["records_no_form_without_position_fetch"]);
    assert_eq!(judged(&artifact(listed, &[(false, BY_ADDRESS)])), (vec!["records_no_form_runs"], vec![]));
    let mut unproven = artifact(HASH, &[(false, PLAN)]);
    unproven.records[0].proven = false;
    assert_eq!(judged(&unproven).0, ["records_no_form_runs", "records_no_form_without_position_fetch"]);
}

/// Every pinned replacement of a build: `REPLACEMENT_DIR=<folder shader-replace-spv> TEST_CORPUS=<created-shaders.bin>`.
#[test]
#[ignore = "reads a build's replacements and a local corpus"]
fn every_pinned_replacement_of_a_build_is_held_against_its_plan() {
    let dir = PathBuf::from(std::env::var_os("REPLACEMENT_DIR").expect("set REPLACEMENT_DIR"));
    let corpus = std::fs::read(std::env::var_os("TEST_CORPUS").expect("set TEST_CORPUS")).expect("corpus");
    let config: ParityBaselineConfig = serde_json::from_str(include_str!("../../../baselines/parity-v1.json")).expect("baseline");
    let inventory = super::super::load_inventory(&dir, None, &config).expect("inventory");
    let pinned: BTreeSet<u64> = config.replacements.pinned_active.iter().map(|p: &PinnedReplacement| p.title_be).collect();
    let mut issues: Vec<String> = inventory.issues.iter().filter(|i| i.code.contains("records")).map(|i| i.message.clone()).collect();
    let mut natives = BTreeMap::new();
    for record in &crate::run::parse_corpus_strict(&corpus).expect("corpus").records {
        let ShaderId { title_be, .. } = record.id;
        if pinned.contains(&title_be) {
            natives.insert(title_be, super::super::parse_native_from_container(record.bytes).expect("a program"));
        }
    }
    let mut checked = Checked::default();
    for art in inventory.artifacts.iter().filter(|art| art.variant == super::super::PRIMARY_VARIANT) {
        check(art, natives.get(&art.title_be), &mut checked, |code, why| issues.push(format!("{code}: {why}")));
    }
    let mut interfaces = 0;
    for art in inventory.artifacts.iter().filter(|art| art.variant == super::super::PRIMARY_VARIANT) {
        if !config.replacements.pinned_active.iter().any(|p| p.is_rt_refusal && p.title_be == art.title_be) {
            continue;
        }
        let (iface, native) = (art.interface.as_ref().expect("an interface"), &natives[&art.title_be]);
        let index = ModuleIndex::build(&art.remapped_words).expect("a module");
        let abi = super::super::reflect_replacement_abi(&index, art, "", &mut 0, &mut Vec::new());
        let told = |iface: &super::super::Interface| {
            let mut codes = Vec::new();
            let there = super::super::check_host_interface(&abi, &art.views, iface, native, |code, why| codes.push(format!("{:016x} {code}: {why}", art.title_be)));
            (there, codes)
        };
        let (there, said) = told(iface);
        interfaces += usize::from(there);
        issues.extend(said);
        for at in (0..iface.user.len()).filter(|&at| abi.user_reads.contains(&iface.user[at].index)) {
            let mut less = iface.clone();
            less.user.remove(at);
            assert!(!told(&less).1.is_empty(), "{:016x} without its host word {:?}", art.title_be, iface.user[at]);
        }
    }
    println!("{checked:?} of {} pinned, {interfaces} host interfaces", pinned.len());
    assert!(issues.is_empty(), "{} issues:\n{}", issues.len(), issues.join("\n"));
    assert_eq!(checked.programs, pinned.len() as u64);
    assert_eq!(checked.only_with_position_fetch, BTreeSet::from(NEED_POSITION_FETCH));
    assert_eq!(interfaces, crate::ledger::V2_PINNED_REFUSALS.len());
}
