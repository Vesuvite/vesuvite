//! The ray programs that pick structures from the view heap say so with their records forms alone.

use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};

use super::*;

/// Today's `.views` files of the five, each with its `heap` line.
const RAY: [(&str, &str); 5] = [
    ("07c93bfb77fecebb", include_str!("../../../../shaders/replace/07c93bfb77fecebb.compute.views")),
    ("002e93a6cc2aa355", include_str!("../../../../shaders/replace/002e93a6cc2aa355.compute.views")),
    ("0e64f14fae060d04", include_str!("../../../../shaders/replace/0e64f14fae060d04.compute.views")),
    ("96ccb14ef981fd85", include_str!("../../../../shaders/replace/96ccb14ef981fd85.compute.views")),
    ("dbdbf36298727135", include_str!("../../../../shaders/replace/dbdbf36298727135.compute.views")),
];

#[test]
fn the_records_forms_of_the_ray_programs_say_that_they_pick_structures() {
    let name = "shader_replace::heap_tests::the_records_forms_of_the_ray_programs_say_that_they_pick_structures";
    let in_child = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_HEAP", name, |command| {
        let folder = crate::shader_cache::test_support::TempDir::new("records-heap");
        std::fs::create_dir_all(folder.0.join("records")).unwrap();
        let code = super::tests::minimal_compute_spv(&[]);
        // The structure of every `.views` file: entry 3 of the table at root 1, placed as the compiler places it.
        let roots = place_roots([(1, RootKind::Table)]).unwrap();
        let sealed = StagePlan::seal(Side::Compute, roots, vec![Wanted { slot: 1, entry: 3, what: What::Slot }], None, 0).unwrap();
        let (root, word) = (sealed.roots[0].at, sealed.words[0].at);
        let plan = format!("module {:016x}\nside Compute\npersistent none\nleft-in-memory 0\nfar-root-reads 0\nroot 1 Table 1 {root}\nword 1 3 Slot 0 {word}\n", records_decl::fnv1(&code));
        for (hash, views) in RAY {
            std::fs::write(folder.0.join(format!("{hash}.compute.spv")), &code).unwrap();
            std::fs::write(folder.0.join(format!("{hash}.compute.views")), views).unwrap();
            std::fs::write(folder.0.join(format!("records/{hash}.compute.spv")), &code).unwrap();
            std::fs::write(folder.0.join(format!("records/{hash}.compute.plan")), &plan).unwrap();
        }
        command.env("VSV_SHADER_REPLACE", &folder.0).env("VSV_RECORDS_REPLACEMENTS", "all");
        folder
    });
    if !in_child {
        return;
    }
    open().expect("the replacements folder");
    let said = RAY.map(|(hash, _)| {
        let form = records_form(hash, "compute");
        let form = form.unwrap_or_else(|why| panic!("{hash}: no records form: {why:?}"));
        crate::pipeline::interface::tests::a_request_key_names_the_form(hash, form.digest);
        (hash, heap_structures(hash))
    });
    assert_eq!(said, RAY.map(|(hash, _)| (hash, true)));
}
