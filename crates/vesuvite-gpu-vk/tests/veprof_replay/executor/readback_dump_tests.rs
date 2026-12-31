use super::super::super::abi::tests::{module, requirements};
use super::super::super::diff::OutputClass;
use super::super::super::types::{
    BufferUploadPlan, ObservableOutputSpec, ReplayDispatch, StageCombo, StageRole, TextureSubresourceUpload, TextureUploadPlan,
};
use super::super::TempDirGuard;
use super::super::tests::plan as empty_plan;
use super::*;

fn plan() -> ReplayPlan {
    let mut p = empty_plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1, 1, 1] }, Vec::new());
    let mip = |mip_level, width, bytes: &[u8]| TextureSubresourceUpload { mip_level, array_slice: 0, width, height: 1, depth: 1, bytes: bytes.to_vec() };
    p.textures = vec![TextureUploadPlan {
        key: "tex000".into(),
        vk_format_raw: vk::Format::R8_UNORM.as_raw(),
        image_type_dim: 2,
        view_type_raw: vk::ImageViewType::TYPE_2D.as_raw(),
        base_width: 2,
        base_height: 1,
        base_depth: 1,
        mip_levels: 2,
        array_layers: 1,
        cube_compatible: false,
        writable_uav: true,
        sampled_twin: false,
        mutable_view_formats: Vec::new(),
        d24_unorm_to_f32: false,
        subresources: vec![mip(0, 2, &[1, 2]), mip(1, 1, &[3])],
    }];
    p.buffers = vec![BufferUploadPlan { key: "b".into(), bytes: vec![4; 8], writable: false, usage_flags: 0, title_gpu_va: 0 }];
    p.stages = vec![module(StageRole::Compute, requirements(StageRole::Compute, Vec::new()), vec![0x0723_0203, 7])];
    p.observable_outputs = vec![ObservableOutputSpec { key: "image/0".into(), kind: ObservableOutputKind::StorageImage { tex_idx: 0 } }];
    p
}

fn output(bytes: &[u8]) -> TypedOutput {
    TypedOutput {
        key: "image/0".into(),
        class: OutputClass::StorageImage,
        format: vk::Format::R8_UNORM,
        aspect: vk::ImageAspectFlags::COLOR,
        bytes: bytes.to_vec(),
    }
}

#[test]
fn dump_holds_inputs_modules_and_every_repeat_and_never_mixes_runs() {
    let tmp = TempDirGuard::new("dump").unwrap();
    let (dump, p) = (ReadbackDump::new(tmp.path()), plan());
    dump.write_plan(&p).unwrap();
    dump.write_repeat(&p, 0, &[output(&[9, 9, 9])]).unwrap();
    dump.write_repeat(&p, 1, &[output(&[8, 9, 9])]).unwrap();
    let dir = plan_dir(tmp.path(), &p);
    let read = |name: &str| fs::read(dir.join(name)).unwrap();
    assert_eq!(read("inputs/tex0.bin"), [1, 2, 3]);
    assert_eq!(read("inputs/buf0.bin"), [4; 8]);
    assert_eq!(read("stage0.spv"), [0x03, 0x02, 0x23, 0x07, 7, 0, 0, 0]);
    assert_eq!((read("repeat0/out0.bin"), read("repeat1/out0.bin")), (vec![9, 9, 9], vec![8, 9, 9]));
    let json: Value = serde_json::from_slice(&read("plan.json")).unwrap();
    assert_eq!(json["textures"][0]["format"], "R8_UNORM");
    assert_eq!(json["textures"][0]["subresources"][1]["bytes"], 1);
    assert_eq!(json["outputs"][0]["tex"], 0);
    assert!(dump.write_plan(&p).unwrap_err().contains("already exists"));
    assert!(dump.write_repeat(&p, 1, &[]).is_err());
}

#[test]
fn override_replays_an_edited_dump_and_leaves_the_rest_captured() {
    let tmp = TempDirGuard::new("override").unwrap();
    let p = plan();
    ReadbackDump::new(tmp.path()).write_plan(&p).unwrap();
    let dir = plan_dir(tmp.path(), &p);
    let over = ReplayOverride::new(tmp.path());
    let mut same = p.clone();
    over.apply(&mut same).unwrap();
    assert_eq!(same, p);

    fs::write(dir.join("inputs/tex0.bin"), [5, 6, 7]).unwrap();
    fs::remove_file(dir.join("inputs/buf0.bin")).unwrap();
    // A header and OpLoopMerge %1 %2: the edited module has a loop, whatever the plan's own had.
    let module = [0x0723_0203u32, 0x0001_0600, 0, 9, 0, 4 << 16 | 246, 1, 2, 0];
    fs::write(dir.join("stage0.spv"), module.map(u32::to_le_bytes).concat()).unwrap();
    let mut edited = p.clone();
    over.apply(&mut edited).unwrap();
    let mips: Vec<&[u8]> = edited.textures[0].subresources.iter().map(|s| &s.bytes[..]).collect();
    assert_eq!(mips, [&[5u8, 6][..], &[7]]);
    assert_eq!((&edited.buffers, &edited.stages[0].spirv_words), (&p.buffers, &module.to_vec()));
    assert!(p.loops_watched() && !edited.loops_watched());
}

#[test]
fn override_rejects_files_that_do_not_fit_the_plan() {
    let tmp = TempDirGuard::new("override-bad").unwrap();
    let p = plan();
    let dir = plan_dir(tmp.path(), &p);
    let err = || ReplayOverride::new(tmp.path()).apply(&mut p.clone()).unwrap_err();
    assert!(err().contains("replaces nothing"));
    fs::create_dir_all(dir.join("inputs")).unwrap();
    for (file, bytes, why) in [
        ("inputs/tex0.bin", 2, "the plan seeds 3"),
        ("inputs/buf0.bin", 9, "the plan seeds 8"),
        ("stage0.spv", 3, "not whole words"),
        ("inputs/tex1.bin", 3, "names nothing in the plan"),
        ("stage1.spv", 4, "names nothing in the plan"),
    ] {
        fs::write(dir.join(file), vec![0u8; bytes]).unwrap();
        let e = err();
        assert!(e.contains(why), "{file}: {e}");
        fs::remove_file(dir.join(file)).unwrap();
    }
}
