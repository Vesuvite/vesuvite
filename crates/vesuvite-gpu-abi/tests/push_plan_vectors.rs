//! The cases the replacements' converter is tested with (`scripts/replacement_interface/push_plan.py`): both sides must place every word alike.
use vesuvite_gpu_abi::push_plan::{PlanFault, RootKind, Side, StagePlan, Wanted, What, place_roots, tables_left_in_memory};
use serde_json::{Value, json};

const VECTORS: &str = include_str!("../../../scripts/replacement_interface/tests/push_plan_vectors.json");

fn number<T: TryFrom<u64>>(v: &Value) -> T {
    let n = v.as_u64().unwrap_or_else(|| panic!("{v} is no number"));
    T::try_from(n).ok().unwrap_or_else(|| panic!("{v} is too large"))
}

fn array(v: &Value) -> &[Value] {
    v.as_array().unwrap_or_else(|| panic!("{v} is no list"))
}

fn root((slot, kind, words): (&Value, &Value, &Value)) -> (u8, RootKind) {
    let kind = match kind.as_str() {
        Some("Table") => RootKind::Table,
        Some("View") => RootKind::View,
        Some("Constants") => RootKind::Constants(number(words)),
        _ => panic!("root kind {kind}"),
    };
    assert_eq!(kind.words(), number::<u8>(words));
    (number(slot), kind)
}

fn roots(params: &Value) -> Vec<(u8, RootKind)> {
    array(params).iter().map(|p| root((&p[0], &p[1], &p[2]))).collect()
}

fn wanted(case: &Value) -> Vec<Wanted> {
    let one = |w: &Value| {
        let end = number(&w[3]);
        let what = match w[2].as_str() {
            Some("Slot") => What::Slot,
            Some("Constant") => What::Constant { end },
            Some("Records") => What::Records,
            Some("TitleAddress") => What::TitleAddress,
            Some("CardAddress") => What::CardAddress,
            Some("Check") => What::Check { end },
            _ => panic!("kind {}", w[2]),
        };
        Wanted { slot: number(&w[0]), entry: number(&w[1]), what }
    };
    array(&case["wanted"]).iter().map(one).collect()
}

fn side(case: &Value) -> Side {
    match case["side"].as_str() {
        Some("First") => Side::First,
        Some("Pixel") => Side::Pixel,
        Some("Compute") => Side::Compute,
        _ => panic!("side {}", case["side"]),
    }
}

/// The name of a fault, as the vectors have it.
fn fault(fault: PlanFault) -> Value {
    let text = format!("{fault:?}");
    json!(text.split(' ').next())
}

fn expected<'a>(case: &'a Value, what: &str) -> &'a Value {
    case.get(what).or_else(|| case.get("fault")).unwrap_or_else(|| panic!("{} expects nothing", case["name"]))
}

#[test]
fn every_place_is_the_one_the_converter_gives() {
    let vectors: Value = serde_json::from_str(VECTORS).unwrap();
    let mut ran = 0;
    for case in array(&vectors["roots"]) {
        let got = place_roots(roots(&case["params"])).map_or_else(fault, |r| r.iter().map(|r| json!([r.slot, r.at])).collect());
        assert_eq!(got, *expected(case, "places"), "{}", case["name"]);
        ran += 1;
    }
    for case in array(&vectors["plans"]) {
        let (side, roots, mut wanted) = (side(case), place_roots(roots(&case["roots"])).unwrap(), wanted(case));
        let persistent = (!case["persistent"].is_null()).then(|| number(&case["persistent"]));
        for order in ["given", "reversed"] {
            let left = tables_left_in_memory(side, &roots, &wanted).map_or_else(fault, |left| json!(left));
            assert_eq!(left, case["left"], "{}, {order}", case["name"]);
            let got = StagePlan::seal(side, roots.clone(), wanted.clone(), persistent, 0).map_or_else(fault, |plan| {
                let word = |w: &vesuvite_gpu_abi::push_plan::PlanWord| {
                    json!([w.slot, w.entry, format!("{:?}", w.what.kind()), w.what.end().unwrap_or(0), w.at])
                };
                plan.words.iter().map(word).collect()
            });
            assert_eq!(got, *expected(case, "words"), "{}, {order}", case["name"]);
            wanted.reverse();
            ran += 1;
        }
    }
    assert_eq!(ran, 58, "8 root layouts and 25 plans in two orders");
}
