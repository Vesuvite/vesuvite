use vesuvite_shader::RootType;
use vesuvite_shader::emit::{USER_GROUP_BASE, UserData};
use vesuvite_perf_format::v1::BindingSourceKind::TableSrv;
use vesuvite_perf_format::v1::{RecordsBindSnapshot, RootParameterSnapshot};

use super::super::super::abi::tests::requirements;
use super::*;

const CS: StageRole = StageRole::Compute;

fn root(slot: u32, kind: RootParameterKind, title_address: u64, constants: Vec<u32>) -> RootParameterSnapshot {
    RootParameterSnapshot { slot, kind: kind as i32, title_address, constants }
}

#[test]
fn the_lists_words_come_from_the_roots() {
    let words = |wanted: &[(u8, RootType, u32)], roots: Vec<RootParameterSnapshot>| {
        let mut r = requirements(CS, Vec::new());
        r.user_data = wanted.iter().enumerate().map(|(i, &(slot, root, dword))| UserData { index: i as u32, slot, root, dword }).collect();
        r.user_data_dwords = wanted.len() as u32;
        let sample = v1::PipelineInputSample { records: Some(RecordsBindSnapshot { roots, ..Default::default() }), ..Default::default() };
        stage_words(CS, &r, &sample, &v1::StageInputSnapshot::default()).map(|s| (s.user_data.clone(), s.inline_dwords))
    };
    let constants = || vec![root(3, RootParameterKind::Constants, 0, vec![5, 77]), root(4, RootParameterKind::Unset, 0, vec![])];
    let wanted = [(1, RootType::Table, 0), (3, RootType::Constants, 1), (0, RootType::Other(USER_GROUP_BASE), 0), (4, RootType::Constants, 6)];
    assert_eq!(words(&wanted, constants()), Ok((vec![0, 77, 0, 0], 4)));
    for (slot, dword, says) in [(3, 2, "holds 2"), (5, 0, "says nothing of root parameter 5")] {
        assert!(words(&[(slot, RootType::Constants, dword)], constants()).unwrap_err().contains(says));
    }
    assert!(words(&[(1, RootType::Constants, 0)], vec![root(1, RootParameterKind::Table, 64, vec![])]).unwrap_err().contains("is Table in the recording"));
}

#[test]
fn a_recording_of_the_lists_stays_as_it_is() {
    let r = requirements(CS, Vec::new());
    let lists = v1::StageInputSnapshot { user_data: vec![1, 2], inline_dwords: 2, ..Default::default() };
    assert!(matches!(stage_words(CS, &r, &v1::PipelineInputSample::default(), &lists), Ok(Cow::Borrowed(same)) if same == &lists));
    let mixed = v1::PipelineInputSample { records: Some(RecordsBindSnapshot::default()), ..Default::default() };
    assert!(stage_words(CS, &r, &mixed, &lists).unwrap_err().contains("holds words of the lists"));
}

#[test]
fn a_missing_entry_is_empty_only_where_the_recording_names_it() {
    use super::super::super::admit::table_slot_allows_null_substitution;
    use super::super::super::types::ReplayMode;
    let null = v1::RecordsNull { stage: role_proto(CS) as i32, source: TableSrv as i32, root_slot: 1, entry: 4 };
    let sample = v1::PipelineInputSample { records: Some(RecordsBindSnapshot { nulls: vec![null], ..Default::default() }), ..Default::default() };
    let empty = |sample: &_, entry| table_slot_allows_null_substitution(sample, CS, 1, entry, ReplayMode::Diff, None);
    assert!(empty(&sample, 4) && !empty(&sample, 5));
    assert!(empty(&v1::PipelineInputSample::default(), 5), "a recording of the lists names none");
}
