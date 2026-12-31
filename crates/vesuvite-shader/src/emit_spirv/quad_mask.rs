use crate::ShaderError;
use crate::dxbc::{Container, FourCC};
use crate::native::HwStage;
use crate::v2::contracts::{Phase, V2Error};
use crate::{SelectFailure, ShaderInterface};
use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, QUAD_MASK_AT, RootWord, Side, StagePlan, place_roots};

use super::spv_emit::{Section, SpvModule};
use super::types::{
    ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN,
    SPIRV_GENERATOR_MAGIC, SPIRV_VERSION_1_6, builtin, cap, dec, exec_mode, exec_model, op,
    sel_ctrl, storage,
};
use super::{IoSemantic, SpirvShader, validate};

const NO_POSITION: &str = "a first stage that writes no position";

/// The position a first stage hands to the pixel stage, if it writes one.
fn position_of(c: &Container<'_>) -> Result<Option<IoSemantic>, V2Error> {
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => crate::v2::parse_signature(part.data, false)?,
        None => Vec::new(),
    };
    Ok(outputs.into_iter().map(IoSemantic::from).find(|e| e.kind == 3))
}

/// The pixel stage of a pipeline that has a quad mask and no pixel stage of its own, behind the first stage `first`. It has the push
/// plan of a stage that reads no table, with the root words of `first`, so it joins that stage's plan like any other. Only
/// [`SelectFailure::Refused`] is no fault of ours.
pub fn quad_mask_ps_under(first: &[u8], interface: Option<ShaderInterface>) -> Result<SpirvShader, SelectFailure> {
    if interface.is_none() {
        return Err(SelectFailure::Options(crate::NO_INTERFACE));
    }
    let refused = |obligation| SelectFailure::Refused { phase: Phase::Bind, offset: None, obligation };
    let c = Container::parse(first).map_err(SelectFailure::Input)?;
    let position = position_of(&c)?.ok_or_else(|| refused(NO_POSITION))?;
    let layout = crate::v2_program(&c).map_err(SelectFailure::Input)?.layout;
    let roots = place_roots(crate::root_params(&layout)).map_err(|fault| refused(crate::v2::plan_refusal(fault)))?;
    under_records(position, roots)
}

fn under_records(position: IoSemantic, roots: Vec<RootWord>) -> Result<SpirvShader, SelectFailure> {
    let plan = StagePlan::seal(Side::Pixel, roots, Vec::new(), None, 0).map_err(|fault| SelectFailure::Refused {
        phase: Phase::Bind,
        offset: None,
        obligation: crate::v2::plan_refusal(fault),
    })?;
    stage(position, plan).map_err(SelectFailure::Input)
}

/// Demotes the lanes whose bit of the mask is clear.
fn stage(position: IoSemantic, push_plan: StagePlan) -> Result<SpirvShader, ShaderError> {
    let mut m = SpvModule::new();
    for c in [
        cap::SHADER,
        cap::VULKAN_MEMORY_MODEL,
        cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
        cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        cap::DEMOTE_TO_HELPER_INVOCATION,
    ] {
        m.capability(c);
    }
    m.inst(
        Section::MemoryModel,
        op::MEMORY_MODEL,
        &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
    );

    let u32_ty = m.ty(op::TYPE_INT, &[32, 0]);
    let f32_ty = m.ty(op::TYPE_FLOAT, &[32]);
    let bool_ty = m.ty(op::TYPE_BOOL, &[]);
    let v4_f32 = m.ty(op::TYPE_VECTOR, &[f32_ty, 4]);

    let pc_len = m.const_u32(PUSH_WORDS.into());
    let arr_ty = m.ty(op::TYPE_ARRAY, &[u32_ty, pc_len]);
    m.decorate(arr_ty, dec::ARRAY_STRIDE, &[4]);
    let st_ty = m.ty(op::TYPE_STRUCT, &[arr_ty]);
    m.decorate(st_ty, dec::BLOCK, &[]);
    m.inst(Section::Decorations, op::MEMBER_DECORATE, &[st_ty, 0, dec::OFFSET, 0]);
    let pc_ptr_ty = m.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st_ty]);
    let pc_var = m.global_var(pc_ptr_ty, storage::PUSH_CONSTANT);

    let fc_ptr_ty = m.ty(op::TYPE_POINTER, &[storage::INPUT, v4_f32]);
    let fc_var = m.global_var(fc_ptr_ty, storage::INPUT);
    m.decorate(fc_var, dec::BUILTIN, &[builtin::FRAG_COORD]);

    let ptr_pc_u32 = m.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, u32_ty]);
    let c0 = m.const_u32(0);
    let c1 = m.const_u32(1);
    let ud_idx = m.const_u32(QUAD_MASK_AT.into());

    let main = m.begin_void_function();
    m.exec_mode(main, exec_mode::ORIGIN_UPPER_LEFT, &[]);
    let (entry, then_blk, merge_blk) = (m.next_id(), m.next_id(), m.next_id());
    m.inst(Section::FunctionBody, op::LABEL, &[entry]);
    let mask_ptr = m.op(op::ACCESS_CHAIN, ptr_pc_u32, &[pc_var, c0, ud_idx]);
    let mask = m.op(op::LOAD, u32_ty, &[mask_ptr]);
    let fc = m.op(op::LOAD, v4_f32, &[fc_var]);
    let fx = m.op(op::COMPOSITE_EXTRACT, f32_ty, &[fc, 0]);
    let fy = m.op(op::COMPOSITE_EXTRACT, f32_ty, &[fc, 1]);
    let ix = m.op(op::CONVERT_F_TO_U, u32_ty, &[fx]);
    let iy = m.op(op::CONVERT_F_TO_U, u32_ty, &[fy]);
    let px = m.op(op::BITWISE_AND, u32_ty, &[ix, c1]);
    let py = m.op(op::BITWISE_AND, u32_ty, &[iy, c1]);
    let py_sh = m.op(op::SHIFT_LEFT_LOGICAL, u32_ty, &[py, c1]);
    let bit = m.op(op::BITWISE_OR, u32_ty, &[px, py_sh]);
    let shifted = m.op(op::SHIFT_RIGHT_LOGICAL, u32_ty, &[mask, bit]);
    let keep = m.op(op::BITWISE_AND, u32_ty, &[shifted, c1]);
    let kill = m.op(op::I_EQUAL, bool_ty, &[keep, c0]);
    m.inst(Section::FunctionBody, op::SELECTION_MERGE, &[merge_blk, sel_ctrl::NONE]);
    m.inst(Section::FunctionBody, op::BRANCH_CONDITIONAL, &[kill, then_blk, merge_blk]);
    m.inst(Section::FunctionBody, op::LABEL, &[then_blk]);
    m.inst(Section::FunctionBody, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
    m.inst(Section::FunctionBody, op::BRANCH, &[merge_blk]);
    m.inst(Section::FunctionBody, op::LABEL, &[merge_blk]);
    m.inst(Section::FunctionBody, op::RETURN, &[]);
    m.end_function();

    let capabilities = m.capabilities();
    let spirv = m.finish(
        SPIRV_VERSION_1_6,
        SPIRV_GENERATOR_MAGIC,
        (exec_model::FRAGMENT, main, "main"),
    );
    validate::validate_spirv(&spirv)
        .map_err(|_| ShaderError::Malformed("quad mask stage self-validation failed"))?;

    // A system-placed position (register u32::MAX) reflects as row 0, as the wire row does.
    let row = if position.row == u32::MAX { 0 } else { position.row };
    let pos_sem = IoSemantic {
        row,
        location: row,
        component: position.col,
        per_primitive: false,
        var_id: fc_var,
        ..position
    };

    Ok(SpirvShader {
        stage: HwStage::Ps,
        spirv,
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        capabilities,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        input_semantics: vec![pos_sem],
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        push_plan: Some(push_plan),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn osg1_dxbc(rows: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        let mut osg1 = Vec::new();
        osg1.extend((rows.len() as u32).to_le_bytes());
        osg1.extend(8u32.to_le_bytes());
        let names_at = 8 + 32 * rows.len();
        let mut names = Vec::new();
        for &(name, index, sv, ty, register, mask) in rows {
            for w in [0, (names_at + names.len()) as u32, index, sv, ty, register] {
                osg1.extend(w.to_le_bytes());
            }
            osg1.extend([mask, mask, 0, 0]);
            osg1.extend(0u32.to_le_bytes());
            names.extend(name.as_bytes());
            names.push(0);
        }
        osg1.extend(names);
        let mut dxbc = b"DXBC".to_vec();
        dxbc.extend([0u8; 16]);
        dxbc.extend(1u32.to_le_bytes());
        dxbc.extend((36 + 8 + osg1.len() as u32).to_le_bytes());
        dxbc.extend(1u32.to_le_bytes());
        dxbc.extend(36u32.to_le_bytes());
        dxbc.extend(b"OSG1");
        dxbc.extend((osg1.len() as u32).to_le_bytes());
        dxbc.extend(osg1);
        dxbc
    }

    fn run_spirv_val(words: &[u32]) {
        if crate::spirv_val::is_available_for("vulkan1.3") {
            if let Err(err) = crate::spirv_val::validate_words(words, "vulkan1.3") {
                panic!("spirv-val failed:\n{err}");
            }
        }
    }

    /// The stage behind a first stage of this signature and no root words.
    fn behind(dxbc: &[u8]) -> Option<SpirvShader> {
        let position = position_of(&Container::parse(dxbc).unwrap()).unwrap()?;
        Some(under_records(position, Vec::new()).unwrap())
    }

    #[test]
    fn the_quad_mask_stage_passes_spirv_val() {
        let dxbc = osg1_dxbc(&[("TEXCOORD", 0, 0, 3, 0, 0x3), ("SV_Position", 0, 1, 3, 1, 0xF)]);
        let shader = behind(&dxbc).expect("a stage with a position");
        assert_eq!(shader.stage, HwStage::Ps);
        assert_eq!(shader.entry_point, "main");
        assert!(shader.user_data.is_empty() && shader.push_plan.is_some());
        assert_eq!(shader.capabilities.0, super::super::SpirvCapabilities::DEMOTE_HELPER);
        let [pos] = shader.input_semantics.as_slice() else {
            panic!("one position input expected");
        };
        assert_eq!(
            (pos.name.as_str(), pos.index, pos.kind, pos.comp),
            ("SV_Position", 0, 3, 9)
        );
        assert_eq!((pos.row, pos.col, pos.cols, pos.location, pos.component), (1, 0, 4, 1, 0));
        assert!(!pos.per_primitive);
        assert_ne!(pos.var_id, 0);
        assert!(shader.output_semantics.is_empty());
        validate::validate_spirv(&shader.spirv).expect("self-validate the quad mask stage");
        run_spirv_val(&shader.spirv);
    }

    #[test]
    fn quad_mask_system_placed_position_reflects_row_zero() {
        let dxbc = osg1_dxbc(&[("SV_Position", 0, 1, 3, u32::MAX, 0xF)]);
        let pos = &behind(&dxbc).expect("a stage with a position").input_semantics[0];
        assert_eq!((pos.row, pos.location), (0, 0));
    }

    #[test]
    fn a_first_stage_without_position_has_none() {
        let dxbc = osg1_dxbc(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
        assert!(behind(&dxbc).is_none());
    }

    /// Our own pixel stage finds the mask at word 2, keeps the pixels whose bit is set, and joins any first stage of the same layout.
    #[test]
    fn our_quad_mask_stage_reads_its_push_word() {
        use vesuvite_gpu_abi::push_plan::{PushPlan, RootKind, Wanted, What};
        let position = IoSemantic {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            row: 1,
            col: 0,
            cols: 4,
            location: 1,
            component: 0,
            per_primitive: false,
            var_id: 0,
        };
        let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (3, RootKind::Constants(2))]).unwrap();
        let wanted = vec![Wanted { slot: 1, entry: 5, what: What::Slot }];
        let first = StagePlan::seal(Side::First, roots.clone(), wanted, None, 0).unwrap();
        let records = under_records(position.clone(), roots).unwrap();
        for mask in 0..16u32 {
            let demoted = crate::v2::demoted_pixels(&records.spirv, &|word| if word == u64::from(QUAD_MASK_AT) { mask } else { !mask });
            let gone: Vec<u64> = (0..4).filter(|pixel| mask >> pixel & 1 == 0).collect();
            assert_eq!(demoted, gone, "mask {mask:#x}");
        }
        run_spirv_val(&records.spirv);
        assert_eq!(records.input_semantics.len(), 1);
        assert!(records.user_data.is_empty());
        let pixel = records.push_plan.unwrap();
        assert_eq!((pixel.side, pixel.words.len(), pixel.persistent), (Side::Pixel, 0, None));
        assert!(PushPlan::join(Some(first), Some(pixel)).is_ok());

        // Root words behind the pixel stage's half are a refusal of the layout, no fault.
        let long = place_roots([(0, RootKind::Constants(29))]).unwrap();
        let refused = under_records(position, long);
        assert!(matches!(refused, Err(crate::SelectFailure::Refused { obligation: "push plan: more words than the stage has", .. })), "{refused:?}");
    }
}
