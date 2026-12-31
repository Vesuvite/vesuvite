//! What is kept of shaders under the records interface: entries with a plan, and refusals with their reason.
use super::*;
use crate::pipeline::native_meta_from_container;
use vesuvite_gpu_abi::push_plan::{Side, place_roots};
use vesuvite_shader::SelectFailure;

const RECORDS: ShaderInterface = ShaderInterface::Records { k_high: 0 };

fn records() -> SpirvProfile {
    p(0).under(RECORDS)
}

/// The same for a card whose addresses lie elsewhere.
fn records_elsewhere() -> SpirvProfile {
    p(0).under(ShaderInterface::Records { k_high: 0x2d5b })
}

fn plan_of(container: &[u8]) -> StagePlan {
    let roots = place_roots(native_meta_from_container(container).unwrap().roots).unwrap();
    StagePlan::seal(Side::Compute, roots, Vec::new(), None, 0).unwrap()
}

/// The fixture with the push plan of `container`.
fn planned(container: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
    let mut made = planless(container, opts)?;
    made.translated.shader.push_plan = Some(plan_of(container));
    Ok(made)
}

fn planless(_: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
    test_support::count();
    test_support::fixture_v2(opts, |made| made.translated.shader.push_plan = None)
}

fn failing(_: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
    test_support::count();
    Err(SelectError { compiler: opts.compiler, error: SelectFailure::Invalid("a value used before it is made".into()) })
}

fn ask(store: &ProfileCacheStore, profile: SpirvProfile, translate: Translator) -> Result<CachedSpirv, String> {
    store.spirv_shader_split(&cs(), false, false, profile, native_meta_from_container, translate)
}

#[test]
fn a_refusal_is_kept_with_its_reason_and_not_translated_again_at_the_next_start() {
    let dir = TempDir::new("refusals");
    let before = calls();
    let first = rooted(&dir, host(3));
    assert_eq!(first.kept(&cs(), false, false, records()), Kept::Nothing);
    assert!(ask(&first, records(), test_support::refusing).is_err_and(|e| e.contains("test refusal")));
    assert_eq!(calls(), before + 1);
    let next = rooted(&dir, host(3));
    for store in [&first, &next] {
        assert_eq!(store.kept(&cs(), false, false, records()), Kept::Refused("test refusal"));
        assert!(ask(store, records(), planned).is_err_and(|e| e.contains("test refusal")));
    }
    assert_eq!(calls(), before + 1, "nobody asked the compiler again");

    assert_eq!(next.kept(&cs(), true, false, records()), Kept::Nothing, "another variant");
    assert_eq!(next.refused(&cs(), false, false, records_elsewhere()), None, "another K");
    assert!(ask(&next, records_elsewhere(), planned).is_ok());
    let other = rooted(&dir, host(4));
    assert_eq!(other.kept(&cs(), false, false, records()), Kept::Nothing, "another host has its own compiler");
}

#[test]
fn a_store_without_a_folder_keeps_refusals_for_the_run() {
    let store = ProfileCacheStore::with_host(host(3));
    let before = calls();
    for _ in 0..2 {
        assert!(ask(&store, records(), test_support::refusing).is_err());
    }
    assert_eq!((calls(), store.refused(&cs(), false, false, records())), (before + 1, Some("test refusal")));
}

#[test]
fn a_failure_that_names_no_reason_is_not_kept() {
    let dir = TempDir::new("refusals-faults");
    let store = rooted(&dir, host(3));
    let before = calls();
    for translate in [failing as Translator, planless] {
        for _ in 0..2 {
            assert!(ask(&store, records(), translate).is_err());
            assert_eq!(store.kept(&cs(), false, false, records()), Kept::Nothing);
        }
    }
    assert_eq!(calls(), before + 4, "each was asked again");
    assert_eq!(rooted(&dir, host(3)).refused(&cs(), false, false, records()), None);
}

#[test]
fn the_entries_of_two_ks_lie_side_by_side() {
    let dir = TempDir::new("two-ks");
    let store = rooted(&dir, host(3));
    let elsewhere = ask(&store, records_elsewhere(), planned).unwrap();
    let with_records = ask(&store, records(), planned).unwrap();
    assert_ne!(elsewhere.cache_path, with_records.cache_path);
    let before = calls();
    let next = rooted(&dir, host(3));
    let (elsewhere, with_records) = (ask(&next, records_elsewhere(), planned).unwrap(), ask(&next, records(), planned).unwrap());
    assert_eq!(calls(), before, "both are served from the folder");
    assert_eq!([elsewhere.shader.push_plan, with_records.shader.push_plan], [(); 2].map(|()| Some(plan_of(&cs()))));
    assert_eq!([&elsewhere.identity, &with_records.identity].map(|id| id.translation.options.k_high), [0x2d5b, 0]);
    assert_eq!(with_records.native.roots, native_meta_from_container(&cs()).unwrap().roots);
    let kept = next.kept(&cs(), false, false, records());
    assert_eq!(kept, Kept::Entry { stage: HwStage::Cs, plan: Some(plan_of(&cs())), roots: with_records.native.roots });
}

#[test]
fn an_entry_that_lost_its_plan_is_not_served() {
    let dir = TempDir::new("lost-plan");
    let store = rooted(&dir, host(3));
    let path = ask(&store, records(), planned).unwrap().cache_path.unwrap();
    rewrite_v2(&path, |s| s.push_plan = None);
    let next = rooted(&dir, host(3));
    assert_eq!(next.kept(&cs(), false, false, records()), Kept::Nothing);
    let before = calls();
    assert!(ask(&next, records(), planless).is_err(), "nor is a translation without one");
    assert_eq!(calls(), before + 1);
}

#[test]
fn the_interface_stands_behind_the_header_of_every_key() {
    let h = host(3);
    let unnamed = key_header(SpirvProfile::new(false, false, false, false, false, false), &h);
    assert_eq!(unnamed.len(), KEYED_V2);
    let with_records = key_header(records(), &h);
    assert_eq!(with_records[..KEYED_V2], unnamed[..]);
    assert!(with_records.len() > KEYED_V2);
    assert_ne!(key_header(records_elsewhere(), &h), with_records);
}
