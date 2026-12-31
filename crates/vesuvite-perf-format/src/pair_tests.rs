use super::*;

fn id(hash: u64, name: &str) -> StageId<'_> {
    StageId { hash, name: Some(name) }
}

const PED_DEPTH: &str = "MS_VS_PedTransformPreSkinD_PositionOnly_80bda104";
const PED: &str = "MS_VS_PedTransformPreSkinD_b1a27fc2";
const PED_PIXEL: &str = "PS_DeferredPedTexturedNC_b1a27fc2";

#[test]
fn a_draw_is_classified_by_its_shader_names() {
    let sel = PairSelection::parse("characters").unwrap();
    assert_eq!(sel.classify(id(1, PED_DEPTH), None), Some((PairRole::Prepass, MeshFamily::Characters)));
    assert_eq!(sel.classify(id(2, PED), Some(id(3, PED_PIXEL))), Some((PairRole::Gbuffer, MeshFamily::Characters)));
    assert_eq!(sel.classify(id(2, PED), Some(id(3, "PS_PedTextured_Eight_Alpha_d215f36c"))), None, "forward shading");
    assert_eq!(sel.classify(id(2, PED), None), None);
    for other in ["MS_VS_CascadeShadows_PedTransformPreSkinD_00000000", "MS_VS_MirrorReflectionPedTransformD_00000000", "MS_VS_LinearDepthPreSkin_7282923b"] {
        assert_eq!(sel.classify(id(4, other), Some(id(3, PED_PIXEL))), None, "{other} is another view");
    }
    let skinned = "MSNC_VS_TransformSkin_PositionOnly_8d8b5e7b";
    assert_eq!(sel.classify(id(5, skinned), None), None, "not asked for");
    assert_eq!(PairSelection::parse("all").unwrap().classify(id(5, skinned), None), Some((PairRole::Prepass, MeshFamily::Skinned)));
    assert_eq!(sel.classify(StageId { hash: 1, name: None }, None), None, "a shader without a name");
}

#[test]
fn a_wrong_selection_is_an_error() {
    for raw in ["", " , ", "people", "characters,x", "/no/such/file"] {
        assert!(PairSelection::parse(raw).is_err(), "{raw:?}");
    }
    assert_eq!(PairSelection::parse(" Characters, objects ").unwrap().label(), "characters,objects");
}

#[test]
fn a_written_list_selects_the_same_draws_by_hash_alone() {
    let names = [(1u64, PED_DEPTH), (2, PED), (3, PED_PIXEL), (4, "MS_VS_Transform_4dbafe93"), (5, "CS_Texture_9f0a3c71")];
    let list = PairList::from_names(names, &PairSelection::parse("characters").unwrap());
    assert_eq!(list.len(), 3);
    let text = list.render();
    assert_eq!(PairList::parse(&text).unwrap(), list);
    let sel = PairSelection::parse_with("/tmp/list", |_| Ok(text)).unwrap();
    let bare = |hash| StageId { hash, name: None };
    assert!(sel.is_list() && !PairSelection::parse("characters").unwrap().is_list());
    assert_eq!(sel.classify(bare(1), None), Some((PairRole::Prepass, MeshFamily::Characters)));
    assert_eq!(sel.classify(bare(2), Some(bare(3))), Some((PairRole::Gbuffer, MeshFamily::Characters)));
    assert_eq!(sel.classify(bare(2), None), None);
    assert_eq!(sel.classify(bare(4), Some(bare(3))), None);
    for bad in ["", "vesuvite-capture-pairs 1\n", "vesuvite-capture-pairs 1\n12 pixel", "vesuvite-capture-pairs 1\n0000000000000001 prepass people"] {
        assert!(PairList::parse(bad).is_err(), "{bad:?}");
    }
}

fn side(role: PairRole, view: u8, args: u8) -> v1::PipelineInputSample {
    let mesh = v1::ShaderStageKind::Mesh as i32;
    let bound = |source: v1::BindingSourceKind, fill: u8| v1::BoundResourceInput {
        stage: mesh,
        source: source as i32,
        byte_len: 4,
        blob_sha256: vec![fill; 32],
        ..Default::default()
    };
    v1::PipelineInputSample {
        bindings: vec![bound(v1::BindingSourceKind::TableCbv, view), bound(v1::BindingSourceKind::IndirectArgs, args)],
        graphics_state: Some(Default::default()),
        raster_area: Some(Default::default()),
        pair: Some(v1::PairLink { pair_id: 9, role: role as i32, mesh_gpu_va: 0x10, title_frame: 5, ..Default::default() }),
        ..Default::default()
    }
}

#[test]
fn a_pair_is_good_only_with_both_draws_of_one_frame_and_all_geometry() {
    let (p, g) = (side(PairRole::Prepass, 1, 2), side(PairRole::Gbuffer, 1, 2));
    let good = judge_pairs(&[p.clone(), Default::default(), g.clone()]);
    assert_eq!((good.len(), good[0].prepass, good[0].gbuffer), (1, Some(0), Some(2)));
    assert!(good[0].problems.is_empty(), "{:?}", good[0].problems);

    let problem = |samples: &[v1::PipelineInputSample]| judge_pairs(samples)[0].problems.join("; ");
    assert!(problem(std::slice::from_ref(&p)).contains("one draw is missing"));
    let other_work = |kind: v1::DispatchKind| {
        let mut draws = [p.clone(), side(PairRole::Gbuffer, 1, 3)];
        draws.iter_mut().for_each(|d| d.dispatch_kind = kind as i32);
        judge_pairs(&draws).remove(0)
    };
    assert!(other_work(v1::DispatchKind::DrawIndirect).problems[0].contains("different work"));
    let culled = other_work(v1::DispatchKind::DispatchMeshIndirect);
    assert!(culled.problems.is_empty() && culled.other_meshlets, "each pass culls into its own list");
    assert!(problem(&[p.clone(), side(PairRole::Gbuffer, 7, 2)]).contains("camera"));
    let of_frame = |title_frame| {
        let mut g = g.clone();
        g.pair.as_mut().unwrap().title_frame = title_frame;
        problem(&[p.clone(), g])
    };
    assert!(of_frame(6).contains("different frames") && of_frame(0).contains("does not say which frame"));
    let instances = |theirs: &[u8]| {
        let small = |fill: u8| v1::BoundResourceInput {
            stage: v1::ShaderStageKind::Mesh as i32,
            source: v1::BindingSourceKind::TableSrv as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            root_slot: 1,
            byte_len: 128,
            blob_sha256: vec![fill; 32],
            ..Default::default()
        };
        let mut draws = [p.clone(), g.clone()];
        draws[0].bindings.extend([small(40), small(41)]);
        draws[1].bindings.extend(theirs.iter().map(|&f| small(f)));
        problem(&draws)
    };
    assert_eq!((instances(&[41, 50]), instances(&[])), (String::new(), String::new()));
    assert!(instances(&[50]).contains("different instance data"));
    let lose = |stage: v1::ShaderStageKind, source: v1::BindingSourceKind| {
        let mut g = g.clone();
        g.unsupported_bindings.push(v1::UnsupportedBinding { stage: stage as i32, source: source as i32, ..Default::default() });
        problem(&[p.clone(), g])
    };
    assert!(lose(v1::ShaderStageKind::Mesh, v1::BindingSourceKind::TableSrv).contains("lost 1 geometry"));
    assert_eq!(lose(v1::ShaderStageKind::Pixel, v1::BindingSourceKind::TableSrv), "");
}
