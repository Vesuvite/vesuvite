use super::*;

const A: u64 = 0x43ae_a611_1ec2_7d05;
const B: u64 = 0xedef_484a_f6e0_6ecd;

fn pipeline(stages: &[(StageRole, u64)], gpu_ms: f64) -> SessionPipeline {
    SessionPipeline { tuple: tuple_of(stages), stages: stages.to_vec(), gpu_ms }
}

#[test]
fn session_names_parse_as_the_recorder_prints_them() {
    let gfx = parse_session_name("draws: vertex 43aea6111ec27d05 + pixel edef484af6e06ecd").unwrap();
    assert_eq!(gfx, [(StageRole::Vertex, A), (StageRole::Pixel, B)]);
    assert_eq!(tuple_of(&gfx), "vs.43aea6111ec27d05+ps.edef484af6e06ecd");
    assert_eq!(parse_session_name("compute 43aea6111ec27d05").unwrap(), [(StageRole::Compute, A)]);
    for other in ["layer: the present's composite", "list start, before a draw or dispatch", "compute 43aea611", "draws: hull 43aea6111ec27d05"] {
        assert_eq!(parse_session_name(other), None, "{other}");
    }
}

#[test]
fn a_case_id_names_the_tuple_of_the_session_row() {
    let id = CaseId::new("sweep0", &[(ShaderStageKind::Vertex, A), (ShaderStageKind::Pixel, B)], 3);
    assert_eq!(tuple_of_case(&id), pipeline(&[(StageRole::Vertex, A), (StageRole::Pixel, B)], 0.0).tuple);
}

#[test]
fn every_session_pipeline_gets_one_verdict_and_a_reason() {
    let cs = |h| pipeline(&[(StageRole::Compute, h)], 1.0);
    let session = SessionPipelines { pipelines: vec![cs(1), cs(2), cs(3), cs(4)], not_pipelines: vec!["layer: x".into()] };
    let tuple = |h: u64| tuple_of(&[(StageRole::Compute, h)]);
    let excluded = |k: &str, n| BTreeMap::from([(k.to_owned(), n)]);
    let evidence = Evidence::from([
        (tuple(1), TupleEvidence { admitted: 2, excluded: excluded("truncated_by_pass_cap", 5), ..Default::default() }),
        (tuple(2), TupleEvidence { excluded: excluded("has_unsupported_bindings", 1), blocking_bindings: excluded("resource_heap X y", 4), ..Default::default() }),
        (tuple(9), TupleEvidence { admitted: 1, ..Default::default() }),
    ]);
    let blocked = StaticNeeds { blocker: Some("reads an acceleration structure".into()), ..Default::default() };
    let needs = BTreeMap::from([(tuple(2), blocked.clone()), (tuple(3), blocked)]);
    let cov = session_coverage(&session, &evidence, &needs, |h| (h == 1).then(|| "CS_One".to_owned()));
    let verdicts: Vec<&Verdict> = cov.rows.iter().map(|r| &r.verdict).collect();
    assert_eq!(verdicts[0], &Verdict::Replayable { samples: 2 });
    assert_eq!(verdicts[1], &Verdict::Recorded { reason: "has_unsupported_bindings".into(), blocking_bindings: vec!["resource_heap X y x4".into()] });
    assert_eq!(verdicts[2], &Verdict::HarnessRefuses { reason: "reads an acceleration structure".into() });
    assert_eq!(verdicts[3], &Verdict::NotRecorded);
    assert_eq!((cov.outside_session, cov.not_pipelines), (1, 1));
    let text = cov.format_report(|r| r.names.contains("CS_One"));
    assert!(text.contains("1 / 4") && text.contains("[CS_One]  replayable (2 sample(s))"), "{text}");
    assert!(!text.contains(&tuple(2)), "{text}");
}
