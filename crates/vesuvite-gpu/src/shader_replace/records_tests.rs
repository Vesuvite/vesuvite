use super::*;
use vesuvite_gpu_abi::push_plan::{PlanWord, RootKind, RootWord, Side, What};

const PLAN: &str = "# a remark\nmodule 00000000deadbeef\nside Compute\npersistent 0\nleft-in-memory 0\nfar-root-reads 0\nroot 0 Table 1 4\nroot 1 Table 1 5\nroot 2 Constants 2 6\nword 0 253 Check 1868 0\nword 1 0 Slot 0 8\nword 1 1 Constant 64 9\n";

#[test]
fn a_plan_reads_back_as_the_script_wrote_it() {
    let (plan, module) = parse_plan(PLAN).expect("a plan");
    assert_eq!(module, 0xDEAD_BEEF);
    assert_eq!((plan.side, plan.persistent, plan.left_in_memory, plan.far_root_reads), (Side::Compute, Some(0), 0, 0));
    assert_eq!(plan.roots[2], RootWord { slot: 2, kind: RootKind::Constants(2), at: 6 });
    assert_eq!(plan.words[0], PlanWord { slot: 0, entry: 253, what: What::Check { end: 1868 }, at: 0 });
    assert_eq!(plan.words[2], PlanWord { slot: 1, entry: 1, what: What::Constant { end: 64 }, at: 9 });
}

#[test]
fn a_plan_with_a_slip_is_refused_with_its_reason() {
    for (from, to, why) in [
        ("side Compute\n", "", "its side"),
        ("module 00000000deadbeef\n", "", "its module"),
        ("persistent 0\n", "", "persistent table"),
        ("left-in-memory 0\n", "", "left in memory"),
        ("far-root-reads 0\n", "", "have an end"),
        ("far-root-reads 0", "far-root-reads 2", "2 reads through root views can leave"),
        ("Slot 0 8", "Slot 0 10", "breaks a rule"),
        ("Slot 0 8", "Slit 0 8", "word kind"),
        ("Constants 2 6", "Constants x 6", "a root's words"),
        ("Table 1 5", "Table 2 5", "2 words"),
        ("side Compute", "side Compute too", "behind the end"),
        ("side Compute", "sight Compute", "begins with"),
    ] {
        let text = PLAN.replacen(from, to, 1);
        assert_ne!(text, PLAN);
        let said = parse_plan(&text).expect_err(why);
        assert!(said.contains(why), "{why}: {said}");
    }
}

#[test]
fn only_the_module_that_was_compared_counts_as_proven() {
    let list = "# remark\n0123456789abcdef.compute 00000000deadbeef # noon\n";
    assert!(proven(list, "0123456789abcdef", "compute", 0xDEAD_BEEF));
    assert!(!proven(list, "0123456789abcdef", "compute", 0xDEAD_BEE0));
    assert!(!proven(list, "0123456789abcdee", "compute", 0xDEAD_BEEF) && !proven(list, "0123456789abcdef", "pixel", 0xDEAD_BEEF));
    for line in PROVEN.lines().filter(|line| !line.starts_with('#')) {
        let words: Vec<_> = line.split('#').next().unwrap_or_default().split_whitespace().collect();
        assert!(matches!(words[..], [name, digest] if name.ends_with(".compute") && name.len() == 24 && digest.len() == 16), "{line:?}");
    }
}

#[test]
fn a_module_without_its_own_plan_is_no_form() {
    let dir = std::env::temp_dir().join(format!("vesuvite-records-form-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let module = dir.join("0123456789abcdef.compute.spv");
    assert!(read_form(&module).expect("none").is_none());
    let code = super::super::tests::minimal_compute_spv(&[]);
    std::fs::write(&module, &code).expect("written");
    assert!(read_form(&module).is_err_and(|why| why.contains("without its push plan")));
    let plan = module.with_extension("plan");
    std::fs::write(&plan, PLAN).expect("written");
    assert!(read_form(&module).is_err_and(|why| why.contains("another module")));
    std::fs::write(&plan, PLAN.replace("00000000deadbeef", &format!("{:016x}", fnv1(&code)))).expect("written");
    let form = read_form(&module).expect("a form").expect("there");
    let (_, today) = load(&module).expect("the loader takes it for lists");
    assert_eq!((&form.code, form.plan.words.len()), (&today.bytes, 3), "the loader's step is the same for both forms");
    assert!(form.code != code && form.digest == fnv1(&form.code), "named by what the driver gets");
    std::fs::remove_dir_all(&dir).expect("removed");
}

/// A bind sees to the structures whose slots it pushes, and to no others; those picked from the view heap are seen to as the list is sent.
#[test]
fn a_form_runs_only_if_every_structure_it_traces_comes_with_its_push_data() {
    let form = |text: &str| RecordsForm { code: Vec::new(), plan: parse_plan(text).expect("a plan").0, digest: 0 };
    // Entry 0 of table 1 is also read as `kind`, behind its slot.
    let with = |kind: &str| form(&PLAN.replacen("word 1 1 Constant 64 9\n", &format!("word 1 0 {kind} 0 9\nword 1 1 Constant 64 11\n"), 1));
    let view = |dword| View { k: 0, slot: 1, dword, positions: false };
    let pushed = form(PLAN);
    assert_eq!((pushed.no_structure(&[]), pushed.no_structure(&[view(0)])), (None, None));
    assert!(pushed.no_structure(&[view(0), view(8)]).is_some_and(|why| why.contains("in a table in memory")), "entry 1 is pushed as constants alone");
    let told = with("TitleAddress");
    assert_eq!(told.no_structure(&[view(0)]), None, "which scene it is, a bind says");
    let instances = with("CardAddress");
    assert!(instances.no_structure(&[view(0)]).is_some_and(|why| why.contains("instance table")));
}

/// The converted shaders have the interface compiled in from a header of their own: every number of it is the engine's.
#[test]
fn the_header_of_the_converted_shaders_has_the_engines_numbers() {
    use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES, host_block};
    use vesuvite_gpu_abi::{push_plan, view_record as v};
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/replacement_interface/include/records/replacement_interface.hlsli");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let number = |name: &str| {
        let word = text.lines().find_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' ')?.split_whitespace().next()).unwrap_or_else(|| panic!("no {name}"));
        let word = word.trim_end_matches('u');
        word.strip_prefix("0x").map_or_else(|| word.parse(), |hex| u32::from_str_radix(hex, 16)).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    for (name, ours) in [
        ("LI_SLOT_BITS", v::SLOT_MASK),
        ("LI_START_SHIFT", v::START_SHIFT),
        ("LI_STRIDE_BITS", v::STRIDE_MASK),
        ("LI_NUMBERED", v::NUMBERED),
        ("LI_WORD_SIZE", v::WORD_SIZE as u32),
        ("LI_WORD_SHAPE", v::WORD_SHAPE as u32),
        ("LI_WORD_SLOT", v::WORD_SLOT as u32),
        ("LI_HEAP_VIEWS", VIEW_HEAP_PLACES),
        ("LI_NULL_PLACE", NULL_PLACE),
        ("LI_HOST_VIEW_HEAP", host_block::VIEW_HEAP),
        ("LI_HOST_RAY_COUNTS", host_block::RT_COUNTS),
        ("LI_HOST_POSITIONS", host_block::POSITIONS),
        ("LI_PUSH_HOST_BLOCK", push_plan::HOST_BLOCK_AT as u32),
        ("LI_PUSH_QUAD_MASK", push_plan::QUAD_MASK_AT as u32),
        ("LI_K_HIGH", 0),
        ("LI_BINDING_RaytracingAccelerationStructure", vesuvite_gpu_abi::BIND_TLAS),
    ] {
        assert_eq!(number(name), ours, "{name}");
    }
    assert_eq!(vesuvite_gpu_abi::interface::INTERFACE_REVISION, 1, "a new revision: look through the header and the converter, then write it down here");
}

#[test]
fn a_start_whose_replaced_programs_have_no_form_is_refused_and_one_that_lacks_a_few_says_so() {
    let names = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<Vec<_>>();
    assert_eq!((judge(71, &[]), judge(0, &[])), (Ok(()), Ok(())), "all have theirs, or VSV_SHADER_REPLACE=0");
    assert_eq!(judge(71, &names(&["002e93a6cc2aa355.compute"])), Ok(()), "a hole in the picture, said");
    // As every Windows build was: none has its form.
    let none: Vec<String> = (0..84).map(|n| format!("{n:016x}.compute")).collect();
    let why = judge(84, &none).unwrap_err();
    assert!(why.starts_with("Cannot start: 84 of 84 shaders") && why.contains(FOLDER_NAME) && why.lines().count() == 1, "{why}");
    let why = judge(71, &names(&["002e93a6cc2aa355.compute", "7c649c422f6208e4.pixel"])).unwrap_err();
    assert!(why.starts_with("Cannot start: 2 of 71 shaders"), "the final pass is one of them: {why}");
    assert!(super::super::interface::retired::is_retired("7c649c422f6208e4", "pixel"), "the name is the title's final pass");
}
