//! The push plan of a stage in its cache entry.
use super::*;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, Wanted, What, place_roots};

fn plan() -> StagePlan {
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (3, RootKind::Constants(4))]).unwrap();
    let wanted = vec![
        Wanted { slot: 1, entry: 7, what: What::Constant { end: 256 } },
        Wanted { slot: 1, entry: 2, what: What::Slot },
    ];
    StagePlan::seal(Side::First, roots, wanted, Some(0), 0).unwrap()
}

#[test]
fn a_plan_comes_back_from_the_entry_whole_or_not_at_all() {
    let bare = SpirvShader { spirv: Vec::new(), ..sample() };
    let shader = SpirvShader { push_plan: Some(plan()), ..bare.clone() };
    let (without, with) = (encode_spirv(&bare, &native()), encode_spirv(&shader, &native()));
    assert_eq!(decode_spirv_split(&with).expect("an entry with a plan").0, shader);
    assert!(with.starts_with(&without), "an entry without a plan is as it was");
    for len in without.len() + 1..with.len() {
        assert!(decode_spirv_split(&with[..len]).is_none(), "cut to {len}");
    }
    let mut damaged = with.clone();
    *damaged.last_mut().unwrap() ^= 0xff;
    assert!(decode_spirv_split(&damaged).is_none());
}

/// The fixture as a compiler with plans makes it.
fn planned(container: &[u8], opts: &SpirvOptions) -> Result<Selected, SelectError> {
    let mut made = test_support::fixture(container, opts)?;
    made.translated.shader.push_plan = Some(plan());
    Ok(made)
}

#[test]
fn an_entry_without_a_plan_is_not_served() {
    let dir = TempDir::new("push-plan");
    let container = cs();
    let h = host(9);
    let profile = p(0).under(ShaderInterface::Records { k_high: 0 });
    let store = rooted(&dir, h);
    let cold = split(&store, &container, false, false, profile, planned).unwrap();
    let path = cold.cache_path.clone().unwrap();
    let (_, opts) = store.options(false, false, profile);
    let expect = expect_v2(&container, &opts, &h, Validation::Required).unwrap();
    assert!(read_spirv_bytes_from_path(&path, &expect).is_some(), "an entry with its plan");
    rewrite_v2(&path, |s| s.push_plan = None);
    assert!(read_spirv_bytes_from_path(&path, &expect).is_none(), "an entry without a plan");

    let words = words_of(&cold.bytes).unwrap();
    let [with, without] = [Some(plan()), None].map(|push_plan| SpirvShader { push_plan, ..cold.shader.clone() });
    assert!(verify_payload(&words, &without, &cold.identity, expect.features).is_err());
    assert_eq!(verify_payload(&words, &with, &cold.identity, expect.features), Ok(()));
}
