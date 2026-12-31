//! Unit and GPU regression tests for paired split-draw synchronization, single-execution VS side
//! effects, `VertexId` preservation, `PrimitiveId` guard, and binding/alias-scoped RMW detection.

use crate::capture::VERTICES;
use crate::device::Probe;
use crate::draw::{
    SIDE, run_paired_job, split_triangle_indices, spirv_has_storage_image_rmw,
    spirv_reads_primitive_id,
};
use crate::gpu::{CorpusJob, JobImage, Set0Binding, Set0Desc};
use ash::vk;
use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::SpirvShader;
use vesuvite_shader::emit_spirv::types::{builtin, cap, dec, op, storage};

fn emit(words: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let len = (operands.len() + 1) as u32;
    words.push((len << 16) | u32::from(opcode));
    words.extend_from_slice(operands);
}

fn push_str(words: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let mut chunk = [0u8; 4];
    let mut k = 0;
    for &b in bytes {
        chunk[k] = b;
        k += 1;
        if k == 4 {
            words.push(u32::from_le_bytes(chunk));
            chunk = [0; 4];
            k = 0;
        }
    }
    words.push(u32::from_le_bytes(chunk));
}

fn finish_spirv(bound: u32, body: Vec<u32>) -> Vec<u32> {
    let mut out = Vec::with_capacity(body.len() + 5);
    out.extend_from_slice(&[0x0723_0203, 0x0001_0600, 0, bound, 0]);
    out.extend_from_slice(&body);
    out
}

/// Minimal SPIR-V fragment module performing `OpImageRead` on `(read_binding, read_slot)` and
/// `OpImageWrite` on `(write_binding, write_slot)` (`None` = dynamic index).
fn synthetic_rmw_probe(
    read_binding: u32,
    read_slot: Option<u32>,
    write_binding: u32,
    write_slot: Option<u32>,
) -> Vec<u32> {
    const ID_VAR_R: u32 = 10;
    const ID_VAR_W: u32 = 11;
    const ID_CONST_R: u32 = 12;
    const ID_CONST_W: u32 = 13;
    const ID_DYN: u32 = 14;
    const ID_PTR_R: u32 = 15;
    const ID_PTR_W: u32 = 16;
    const ID_IMG_R: u32 = 17;
    const ID_IMG_W: u32 = 18;
    const ID_VAL: u32 = 19;
    let mut w = Vec::new();
    emit(&mut w, op::DECORATE, &[ID_VAR_R, dec::DESCRIPTOR_SET, 0]);
    emit(&mut w, op::DECORATE, &[ID_VAR_R, dec::BINDING, read_binding]);
    let w_var = if write_binding == read_binding {
        ID_VAR_R
    } else {
        emit(&mut w, op::DECORATE, &[ID_VAR_W, dec::DESCRIPTOR_SET, 0]);
        emit(&mut w, op::DECORATE, &[ID_VAR_W, dec::BINDING, write_binding]);
        ID_VAR_W
    };
    if let Some(rs) = read_slot {
        emit(&mut w, op::CONSTANT, &[1, ID_CONST_R, rs]);
    }
    if let Some(ws) = write_slot {
        emit(&mut w, op::CONSTANT, &[1, ID_CONST_W, ws]);
    }
    let r_idx = read_slot.map_or(ID_DYN, |_| ID_CONST_R);
    let w_idx = write_slot.map_or(ID_DYN, |_| ID_CONST_W);
    emit(&mut w, op::ACCESS_CHAIN, &[2, ID_PTR_R, ID_VAR_R, r_idx]);
    emit(&mut w, op::LOAD, &[3, ID_IMG_R, ID_PTR_R]);
    emit(&mut w, op::IMAGE_READ, &[4, ID_VAL, ID_IMG_R, 5]);
    emit(&mut w, op::ACCESS_CHAIN, &[2, ID_PTR_W, w_var, w_idx]);
    emit(&mut w, op::LOAD, &[3, ID_IMG_W, ID_PTR_W]);
    emit(&mut w, op::IMAGE_WRITE, &[ID_IMG_W, 5, ID_VAL]);
    finish_spirv(32, w)
}

#[test]
fn split_triangle_indices_are_non_repeating_one_to_one() {
    let triangles = VERTICES / 3;
    let (indices, ranges) = split_triangle_indices(triangles);
    assert_eq!(indices.len(), (triangles * 3) as usize);
    assert_eq!(ranges.len(), triangles as usize);
    for (tri, &(first, count)) in ranges.iter().enumerate() {
        let tri = tri as u32;
        assert_eq!(first, tri * 3);
        assert_eq!(count, 3);
        assert_eq!(
            &indices[first as usize..(first + count) as usize],
            &[tri * 3, tri * 3 + 1, tri * 3 + 2]
        );
    }
}

#[test]
fn storage_image_rmw_and_primitive_id_detection() {
    let set0_img1 = vec![Set0Binding {
        binding: 1,
        ty: vk::DescriptorType::STORAGE_IMAGE,
        slots: vec![Set0Desc::Image { image: 0 }],
    }];
    let set0_img1_and_texel6 = vec![
        Set0Binding {
            binding: 1,
            ty: vk::DescriptorType::STORAGE_IMAGE,
            slots: vec![Set0Desc::Image { image: 0 }],
        },
        Set0Binding {
            binding: 6,
            ty: vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            slots: vec![Set0Desc::Texel {
                buf: 0,
                offset: 0,
                range: 16,
                format: vk::Format::R32G32B32A32_UINT,
            }],
        },
    ];
    let set0_aliased = vec![
        Set0Binding {
            binding: 1,
            ty: vk::DescriptorType::STORAGE_IMAGE,
            slots: vec![Set0Desc::Image { image: 0 }],
        },
        Set0Binding {
            binding: 2,
            ty: vk::DescriptorType::STORAGE_IMAGE,
            slots: vec![Set0Desc::Image { image: 0 }],
        },
    ];

    let same_dyn = synthetic_rmw_probe(1, None, 1, None);
    assert!(spirv_has_storage_image_rmw(&same_dyn, &set0_img1));
    assert!(
        !spirv_has_storage_image_rmw(&same_dyn, &[]),
        "unbound storage image binding must not trigger split RMW"
    );
    let same_const = synthetic_rmw_probe(1, Some(0), 1, Some(0));
    assert!(spirv_has_storage_image_rmw(&same_const, &set0_img1));
    let diff_const_slots = synthetic_rmw_probe(1, Some(0), 1, Some(1));
    assert!(
        !spirv_has_storage_image_rmw(&diff_const_slots, &set0_img1),
        "distinct non-aliasing constant storage image slots must not trigger split RMW"
    );
    let diff_bindings = synthetic_rmw_probe(1, None, 6, None);
    assert!(
        !spirv_has_storage_image_rmw(&diff_bindings, &set0_img1_and_texel6),
        "unrelated OpImageRead on binding 1 and OpImageWrite on binding 6 must not trigger split RMW"
    );
    let aliased_bindings = synthetic_rmw_probe(1, Some(0), 2, Some(0));
    assert!(
        spirv_has_storage_image_rmw(&aliased_bindings, &set0_aliased),
        "distinct bindings aliasing the same backing storage image must trigger split RMW"
    );

    // Unresolved image origin (e.g. from OpPhi / function parameter) is conservatively treated as RMW.
    let mut unresolved = Vec::new();
    emit(&mut unresolved, op::IMAGE_READ, &[4, 19, 25, 5]);
    emit(&mut unresolved, op::IMAGE_WRITE, &[26, 5, 19]);
    let unresolved = finish_spirv(32, unresolved);
    assert!(
        spirv_has_storage_image_rmw(&unresolved, &set0_img1),
        "unresolved read+write image origins must conservatively trigger split RMW when storage images are bound"
    );
    assert!(!spirv_has_storage_image_rmw(&unresolved, &[]));

    assert!(!spirv_reads_primitive_id(&build_split_test_ps(false)));
    assert!(spirv_reads_primitive_id(&build_split_test_ps(true)));
}

/// Vertex shader:
/// - `guest_vid = VertexIndex - BaseVertex`, `corner = guest_vid % 3`, `base_vid = guest_vid - corner` (`tri * 3`).
/// - Performs an observable storage-image RMW side effect on `(set 0, binding 1)[1]` at texel
///   `(guest_vid % 16, guest_vid / 16)`, incrementing `.x` on every invocation (so any repeated
///   execution of vertex 0 or any other vertex immediately shows `.x > 1`).
/// - Emits a full-screen triangle for every triangle `(0..32)` and passes `base_vid` flat to PS.
fn build_split_test_vs() -> Vec<u32> {
    const CAP_RUNTIME_DESC_ARRAY: u32 = 5302;
    const IMG_FMT_RGBA32UI: u32 = 30;

    let mut w = Vec::new();
    let mut id = 1u32;
    let mut next = || {
        let v = id;
        id += 1;
        v
    };
    let main_fn = next();
    let t_void = next();
    let t_fn = next();
    let t_bool = next();
    let t_i32 = next();
    let t_u32 = next();
    let t_f32 = next();
    let t_v2i = next();
    let t_v4u = next();
    let t_v4f = next();
    let t_img = next();
    let t_img_arr = next();
    let p_uc_arr = next();
    let p_uc_img = next();
    let p_in_i32 = next();
    let p_out_i32 = next();
    let p_out_v4f = next();
    let v_uav = next();
    let v_vi = next();
    let v_bv = next();
    let v_pos = next();
    let v_out_vid = next();
    let c_u1 = next();
    let c_vs_magic = next();
    let c_i1 = next();
    let c_i2 = next();
    let c_i3 = next();
    let c_i16 = next();
    let c_neg1 = next();
    let c_3 = next();
    let c_half = next();
    let c_1 = next();
    let lbl = next();
    let r_vi = next();
    let r_bv = next();
    let r_vid = next();
    let r_corner = next();
    let r_base = next();
    let r_vx = next();
    let r_vy = next();
    let r_vcoord = next();
    let r_uav_ptr = next();
    let r_img = next();
    let r_old = next();
    let r_old_x = next();
    let r_next = next();
    let r_vid_u = next();
    let r_base_u = next();
    let r_vs_u4 = next();
    let r_is1 = next();
    let r_is2 = next();
    let r_x = next();
    let r_y = next();
    let r_pos = next();

    emit(&mut w, op::CAPABILITY, &[cap::SHADER]);
    emit(&mut w, op::CAPABILITY, &[cap::DRAW_PARAMETERS]);
    emit(&mut w, op::CAPABILITY, &[CAP_RUNTIME_DESC_ARRAY]);
    emit(&mut w, op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![0, main_fn];
    push_str(&mut ep, "main");
    ep.extend_from_slice(&[v_uav, v_vi, v_bv, v_pos, v_out_vid]);
    emit(&mut w, op::ENTRY_POINT, &ep);

    emit(&mut w, op::DECORATE, &[v_uav, dec::DESCRIPTOR_SET, 0]);
    emit(&mut w, op::DECORATE, &[v_uav, dec::BINDING, 1]);
    emit(&mut w, op::DECORATE, &[v_vi, dec::BUILTIN, builtin::VERTEX_INDEX]);
    emit(&mut w, op::DECORATE, &[v_bv, dec::BUILTIN, builtin::BASE_VERTEX]);
    emit(&mut w, op::DECORATE, &[v_pos, dec::BUILTIN, builtin::POSITION]);
    emit(&mut w, op::DECORATE, &[v_out_vid, dec::LOCATION, 0]);
    emit(&mut w, op::DECORATE, &[v_out_vid, dec::FLAT]);

    emit(&mut w, op::TYPE_VOID, &[t_void]);
    emit(&mut w, op::TYPE_FUNCTION, &[t_fn, t_void]);
    emit(&mut w, op::TYPE_BOOL, &[t_bool]);
    emit(&mut w, op::TYPE_INT, &[t_i32, 32, 1]);
    emit(&mut w, op::TYPE_INT, &[t_u32, 32, 0]);
    emit(&mut w, op::TYPE_FLOAT, &[t_f32, 32]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v2i, t_i32, 2]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v4u, t_u32, 4]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v4f, t_f32, 4]);
    emit(&mut w, op::TYPE_IMAGE, &[t_img, t_u32, 1, 0, 0, 0, 2, IMG_FMT_RGBA32UI]);
    emit(&mut w, op::TYPE_RUNTIME_ARRAY, &[t_img_arr, t_img]);
    emit(&mut w, op::TYPE_POINTER, &[p_uc_arr, storage::UNIFORM_CONSTANT, t_img_arr]);
    emit(&mut w, op::TYPE_POINTER, &[p_uc_img, storage::UNIFORM_CONSTANT, t_img]);
    emit(&mut w, op::TYPE_POINTER, &[p_in_i32, storage::INPUT, t_i32]);
    emit(&mut w, op::TYPE_POINTER, &[p_out_i32, storage::OUTPUT, t_i32]);
    emit(&mut w, op::TYPE_POINTER, &[p_out_v4f, storage::OUTPUT, t_v4f]);

    emit(&mut w, op::CONSTANT, &[t_u32, c_u1, 1]);
    emit(&mut w, op::CONSTANT, &[t_u32, c_vs_magic, 0x1122_3344]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i1, 1]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i2, 2]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i3, 3]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i16, SIDE]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_neg1, (-1.0f32).to_bits()]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_3, (3.0f32).to_bits()]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_half, (0.5f32).to_bits()]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_1, (1.0f32).to_bits()]);

    emit(&mut w, op::VARIABLE, &[p_uc_arr, v_uav, storage::UNIFORM_CONSTANT]);
    emit(&mut w, op::VARIABLE, &[p_in_i32, v_vi, storage::INPUT]);
    emit(&mut w, op::VARIABLE, &[p_in_i32, v_bv, storage::INPUT]);
    emit(&mut w, op::VARIABLE, &[p_out_v4f, v_pos, storage::OUTPUT]);
    emit(&mut w, op::VARIABLE, &[p_out_i32, v_out_vid, storage::OUTPUT]);

    emit(&mut w, op::FUNCTION, &[t_void, main_fn, 0, t_fn]);
    emit(&mut w, op::LABEL, &[lbl]);
    emit(&mut w, op::LOAD, &[t_i32, r_vi, v_vi]);
    emit(&mut w, op::LOAD, &[t_i32, r_bv, v_bv]);
    emit(&mut w, op::I_SUB, &[t_i32, r_vid, r_vi, r_bv]);
    emit(&mut w, op::S_REM, &[t_i32, r_corner, r_vid, c_i3]);
    emit(&mut w, op::I_SUB, &[t_i32, r_base, r_vid, r_corner]);

    // VS storage side effect: increment uav_vs[(guest_vid % 16, guest_vid / 16)].x.
    emit(&mut w, op::S_REM, &[t_i32, r_vx, r_vid, c_i16]);
    emit(&mut w, op::S_DIV, &[t_i32, r_vy, r_vid, c_i16]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v2i, r_vcoord, r_vx, r_vy]);
    emit(&mut w, op::ACCESS_CHAIN, &[p_uc_img, r_uav_ptr, v_uav, c_u1]);
    emit(&mut w, op::LOAD, &[t_img, r_img, r_uav_ptr]);
    emit(&mut w, op::IMAGE_READ, &[t_v4u, r_old, r_img, r_vcoord]);
    emit(&mut w, op::COMPOSITE_EXTRACT, &[t_u32, r_old_x, r_old, 0]);
    emit(&mut w, op::I_ADD, &[t_u32, r_next, r_old_x, c_u1]);
    emit(&mut w, op::BITCAST, &[t_u32, r_vid_u, r_vid]);
    emit(&mut w, op::BITCAST, &[t_u32, r_base_u, r_base]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4u, r_vs_u4, r_next, r_vid_u, r_base_u, c_vs_magic]);
    emit(&mut w, op::IMAGE_WRITE, &[r_img, r_vcoord, r_vs_u4]);

    emit(&mut w, op::I_EQUAL, &[t_bool, r_is1, r_corner, c_i1]);
    emit(&mut w, op::I_EQUAL, &[t_bool, r_is2, r_corner, c_i2]);
    emit(&mut w, op::SELECT, &[t_f32, r_x, r_is1, c_3, c_neg1]);
    emit(&mut w, op::SELECT, &[t_f32, r_y, r_is2, c_3, c_neg1]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4f, r_pos, r_x, r_y, c_half, c_1]);
    emit(&mut w, op::STORE, &[v_pos, r_pos]);
    emit(&mut w, op::STORE, &[v_out_vid, r_base]);
    emit(&mut w, op::RETURN, &[]);
    emit(&mut w, op::FUNCTION_END, &[]);
    finish_spirv(id, w)
}

/// Fragment shader: reads and writes `(set 0, binding 1)[0]` (RGBA32UI).
/// - When `read_primitive_id == false`: derives `tri = in_vid / 3`, writes `(old.x + 1, in_vid, tri, 0x55aa1234)`
///   to pixel `pix == tri` and accumulates RMW across all 32 split passes at pixel `(15, 15)`.
/// - When `read_primitive_id == true`: reads `BuiltIn PrimitiveId` (keeping a single unsplit draw) and writes
///   `(old.x + 1, in_vid, PrimitiveId, 0x55aa1234)` to non-overlapping pixel `pix == PrimitiveId`.
fn build_split_test_ps(read_primitive_id: bool) -> Vec<u32> {
    const CAP_GEOMETRY: u32 = 2;
    const CAP_RUNTIME_DESC_ARRAY: u32 = 5302;
    const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    const IMG_FMT_RGBA32UI: u32 = 30;
    const OP_TERMINATE_INVOCATION: u16 = 4416;

    let mut w = Vec::new();
    let mut id = 1u32;
    let mut next = || {
        let v = id;
        id += 1;
        v
    };
    let main_fn = next();
    let t_void = next();
    let t_fn = next();
    let t_bool = next();
    let t_i32 = next();
    let t_u32 = next();
    let t_f32 = next();
    let t_v2i = next();
    let t_v4u = next();
    let t_v4f = next();
    let t_img = next();
    let t_img_arr = next();
    let p_uc_arr = next();
    let p_uc_img = next();
    let p_in_v4f = next();
    let p_in_i32 = next();
    let p_out_v4f = next();
    let v_uav = next();
    let v_fc = next();
    let v_prim = read_primitive_id.then(&mut next);
    let v_vid = next();
    let v_out = next();
    let c_u0 = next();
    let c_u1 = next();
    let c_magic = next();
    let c_beef = next();
    let c_i3 = next();
    let c_i16 = next();
    let c_i255 = next();
    let c_f1 = next();
    let c_f2 = next();

    let lbl_entry = next();
    let lbl_tri = next();
    let lbl_not_tri = next();
    let lbl_accum = next();
    let lbl_kill = next();
    let lbl_merge_inner = next();
    let lbl_merge_outer = next();

    let r_fc = next();
    let r_fcx = next();
    let r_fcy = next();
    let r_px = next();
    let r_py = next();
    let r_coord = next();
    let r_py16 = next();
    let r_pix = next();
    let r_tri_id = next();
    let r_vid = next();
    let r_uav_ptr = next();
    let r_img = next();
    let r_old = next();
    let r_old_x = next();
    let r_next = next();
    let r_vid_u = next();
    let r_tri_u = next();
    let r_is_tri = next();
    let r_is_accum = next();
    let r_tri_u4 = next();
    let r_vid_f = next();
    let r_tri_f = next();
    let r_tri_col = next();
    let r_acc_u4 = next();
    let r_next_f = next();
    let r_acc_col = next();

    emit(&mut w, op::CAPABILITY, &[cap::SHADER]);
    if read_primitive_id {
        emit(&mut w, op::CAPABILITY, &[CAP_GEOMETRY]);
    }
    emit(&mut w, op::CAPABILITY, &[CAP_RUNTIME_DESC_ARRAY]);
    emit(&mut w, op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![4, main_fn]; // ExecutionModel::Fragment = 4
    push_str(&mut ep, "main");
    ep.extend_from_slice(&[v_uav, v_fc]);
    if let Some(vp) = v_prim {
        ep.push(vp);
    }
    ep.extend_from_slice(&[v_vid, v_out]);
    emit(&mut w, op::ENTRY_POINT, &ep);
    emit(&mut w, op::EXECUTION_MODE, &[main_fn, MODE_ORIGIN_UPPER_LEFT]);

    emit(&mut w, op::DECORATE, &[v_uav, dec::DESCRIPTOR_SET, 0]);
    emit(&mut w, op::DECORATE, &[v_uav, dec::BINDING, 1]);
    emit(&mut w, op::DECORATE, &[v_fc, dec::BUILTIN, builtin::FRAG_COORD]);
    if let Some(vp) = v_prim {
        emit(&mut w, op::DECORATE, &[vp, dec::BUILTIN, builtin::PRIMITIVE_ID]);
        emit(&mut w, op::DECORATE, &[vp, dec::FLAT]);
    }
    emit(&mut w, op::DECORATE, &[v_vid, dec::LOCATION, 0]);
    emit(&mut w, op::DECORATE, &[v_vid, dec::FLAT]);
    emit(&mut w, op::DECORATE, &[v_out, dec::LOCATION, 0]);

    emit(&mut w, op::TYPE_VOID, &[t_void]);
    emit(&mut w, op::TYPE_FUNCTION, &[t_fn, t_void]);
    emit(&mut w, op::TYPE_BOOL, &[t_bool]);
    emit(&mut w, op::TYPE_INT, &[t_i32, 32, 1]);
    emit(&mut w, op::TYPE_INT, &[t_u32, 32, 0]);
    emit(&mut w, op::TYPE_FLOAT, &[t_f32, 32]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v2i, t_i32, 2]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v4u, t_u32, 4]);
    emit(&mut w, op::TYPE_VECTOR, &[t_v4f, t_f32, 4]);
    emit(&mut w, op::TYPE_IMAGE, &[t_img, t_u32, 1, 0, 0, 0, 2, IMG_FMT_RGBA32UI]);
    emit(&mut w, op::TYPE_RUNTIME_ARRAY, &[t_img_arr, t_img]);
    emit(&mut w, op::TYPE_POINTER, &[p_uc_arr, storage::UNIFORM_CONSTANT, t_img_arr]);
    emit(&mut w, op::TYPE_POINTER, &[p_uc_img, storage::UNIFORM_CONSTANT, t_img]);
    emit(&mut w, op::TYPE_POINTER, &[p_in_v4f, storage::INPUT, t_v4f]);
    emit(&mut w, op::TYPE_POINTER, &[p_in_i32, storage::INPUT, t_i32]);
    emit(&mut w, op::TYPE_POINTER, &[p_out_v4f, storage::OUTPUT, t_v4f]);

    emit(&mut w, op::CONSTANT, &[t_u32, c_u0, 0]);
    emit(&mut w, op::CONSTANT, &[t_u32, c_u1, 1]);
    emit(&mut w, op::CONSTANT, &[t_u32, c_magic, 0x55aa_1234]);
    emit(&mut w, op::CONSTANT, &[t_u32, c_beef, 0x0000_beef]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i3, 3]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i16, SIDE]);
    emit(&mut w, op::CONSTANT, &[t_i32, c_i255, SIDE * SIDE - 1]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    emit(&mut w, op::CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);

    emit(&mut w, op::VARIABLE, &[p_uc_arr, v_uav, storage::UNIFORM_CONSTANT]);
    emit(&mut w, op::VARIABLE, &[p_in_v4f, v_fc, storage::INPUT]);
    if let Some(vp) = v_prim {
        emit(&mut w, op::VARIABLE, &[p_in_i32, vp, storage::INPUT]);
    }
    emit(&mut w, op::VARIABLE, &[p_in_i32, v_vid, storage::INPUT]);
    emit(&mut w, op::VARIABLE, &[p_out_v4f, v_out, storage::OUTPUT]);

    emit(&mut w, op::FUNCTION, &[t_void, main_fn, 0, t_fn]);
    emit(&mut w, op::LABEL, &[lbl_entry]);
    emit(&mut w, op::LOAD, &[t_v4f, r_fc, v_fc]);
    emit(&mut w, op::COMPOSITE_EXTRACT, &[t_f32, r_fcx, r_fc, 0]);
    emit(&mut w, op::COMPOSITE_EXTRACT, &[t_f32, r_fcy, r_fc, 1]);
    emit(&mut w, op::CONVERT_F_TO_S, &[t_i32, r_px, r_fcx]);
    emit(&mut w, op::CONVERT_F_TO_S, &[t_i32, r_py, r_fcy]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v2i, r_coord, r_px, r_py]);
    emit(&mut w, op::I_MUL, &[t_i32, r_py16, r_py, c_i16]);
    emit(&mut w, op::I_ADD, &[t_i32, r_pix, r_py16, r_px]);
    emit(&mut w, op::LOAD, &[t_i32, r_vid, v_vid]);
    if let Some(vp) = v_prim {
        emit(&mut w, op::LOAD, &[t_i32, r_tri_id, vp]);
    } else {
        emit(&mut w, op::S_DIV, &[t_i32, r_tri_id, r_vid, c_i3]);
    }
    emit(&mut w, op::ACCESS_CHAIN, &[p_uc_img, r_uav_ptr, v_uav, c_u0]);
    emit(&mut w, op::LOAD, &[t_img, r_img, r_uav_ptr]);
    emit(&mut w, op::IMAGE_READ, &[t_v4u, r_old, r_img, r_coord]);
    emit(&mut w, op::COMPOSITE_EXTRACT, &[t_u32, r_old_x, r_old, 0]);
    emit(&mut w, op::I_ADD, &[t_u32, r_next, r_old_x, c_u1]);
    emit(&mut w, op::BITCAST, &[t_u32, r_vid_u, r_vid]);
    emit(&mut w, op::BITCAST, &[t_u32, r_tri_u, r_tri_id]);
    emit(&mut w, op::CONVERT_S_TO_F, &[t_f32, r_tri_f, r_tri_id]);
    emit(&mut w, op::I_EQUAL, &[t_bool, r_is_tri, r_pix, r_tri_id]);
    emit(&mut w, op::SELECTION_MERGE, &[lbl_merge_outer, 0]);
    emit(&mut w, op::BRANCH_CONDITIONAL, &[r_is_tri, lbl_tri, lbl_not_tri]);

    emit(&mut w, op::LABEL, &[lbl_tri]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4u, r_tri_u4, r_next, r_vid_u, r_tri_u, c_magic]);
    emit(&mut w, op::IMAGE_WRITE, &[r_img, r_coord, r_tri_u4]);
    emit(&mut w, op::CONVERT_S_TO_F, &[t_f32, r_vid_f, r_vid]);
    emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4f, r_tri_col, r_vid_f, r_tri_f, c_f1, c_f1]);
    emit(&mut w, op::STORE, &[v_out, r_tri_col]);
    emit(&mut w, op::BRANCH, &[lbl_merge_outer]);

    emit(&mut w, op::LABEL, &[lbl_not_tri]);
    if read_primitive_id {
        emit(&mut w, OP_TERMINATE_INVOCATION, &[]);
    } else {
        emit(&mut w, op::I_EQUAL, &[t_bool, r_is_accum, r_pix, c_i255]);
        emit(&mut w, op::SELECTION_MERGE, &[lbl_merge_inner, 0]);
        emit(&mut w, op::BRANCH_CONDITIONAL, &[r_is_accum, lbl_accum, lbl_kill]);

        emit(&mut w, op::LABEL, &[lbl_accum]);
        emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4u, r_acc_u4, r_next, r_vid_u, r_tri_u, c_beef]);
        emit(&mut w, op::IMAGE_WRITE, &[r_img, r_coord, r_acc_u4]);
        emit(&mut w, op::CONVERT_U_TO_F, &[t_f32, r_next_f, r_next]);
        emit(&mut w, op::COMPOSITE_CONSTRUCT, &[t_v4f, r_acc_col, r_next_f, r_tri_f, c_f2, c_f1]);
        emit(&mut w, op::STORE, &[v_out, r_acc_col]);
        emit(&mut w, op::BRANCH, &[lbl_merge_inner]);

        emit(&mut w, op::LABEL, &[lbl_kill]);
        emit(&mut w, OP_TERMINATE_INVOCATION, &[]);

        emit(&mut w, op::LABEL, &[lbl_merge_inner]);
        emit(&mut w, op::BRANCH, &[lbl_merge_outer]);
    }

    emit(&mut w, op::LABEL, &[lbl_merge_outer]);
    emit(&mut w, op::RETURN, &[]);
    emit(&mut w, op::FUNCTION_END, &[]);
    finish_spirv(id, w)
}

fn minimal_shader(stage: HwStage, spirv: Vec<u32>) -> SpirvShader {
    SpirvShader {
        stage,
        spirv,
        entry_point: "main",
        workgroup_size: None,
        required_subgroup_size: None,
        mesh_info: None,
        capabilities: Default::default(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_bindings: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        input_semantics: Vec::new(),
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        push_plan: None,
    }
}

fn read_u4(bytes: &[u8], pix: usize) -> [u32; 4] {
    let off = pix * 16;
    [
        u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
    ]
}

fn read_f4(bytes: &[u8], pix: usize) -> [f32; 4] {
    read_u4(bytes, pix).map(f32::from_bits)
}

fn make_uav() -> JobImage {
    JobImage {
        view_type: vk::ImageViewType::TYPE_2D,
        format: vk::Format::R32G32B32A32_UINT,
        extent: [SIDE, SIDE, 1],
        mips: 1,
        layers: 1,
        storage: true,
        texels: vec![0u8; (SIDE * SIDE * 16) as usize],
    }
}

#[test]
fn split_rmw_preserves_guest_vertex_id_and_single_vs_side_effects_for_later_triangles() {
    let vs_words = build_split_test_vs();
    let ps_words = build_split_test_ps(false);
    if vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
        vesuvite_shader::spirv_val::validate_words(&vs_words, "vulkan1.3").expect("valid VS");
        vesuvite_shader::spirv_val::validate_words(&ps_words, "vulkan1.3").expect("valid PS");
    }
    let set0 = vec![Set0Binding {
        binding: 1,
        ty: vk::DescriptorType::STORAGE_IMAGE,
        slots: vec![Set0Desc::Image { image: 0 }, Set0Desc::Image { image: 1 }],
    }];
    assert!(spirv_has_storage_image_rmw(&ps_words, &set0));
    assert!(!spirv_reads_primitive_id(&ps_words));

    let vs = minimal_shader(HwStage::Vs, vs_words);
    let ps = minimal_shader(HwStage::Ps, ps_words);
    let probe = Probe::open().expect("open Vulkan");
    let pair = probe.pair().expect("open dual GPUs");

    let triangles = VERTICES / 3;
    for gpu in &pair {
        let job = CorpusJob {
            spirv: &[],
            required_subgroup_size: None,
            groups: [1, 1, 1],
            push: [0; crate::gpu::PUSH_BYTES as usize],
            push_ptrs: Vec::new(),
            buffers: Vec::new(),
            ptrs: Vec::new(),
            set0: set0.clone(),
            images: vec![make_uav(), make_uav()],
            samplers: Vec::new(),
            records: None,
        };
        let readbacks = run_paired_job(
            gpu,
            &vs,
            &ps,
            job,
            vec![vk::Format::R32G32B32A32_SFLOAT],
            true,
        )
        .unwrap_or_else(|e| panic!("{}: split paired draw failed: {e:?}", gpu.id.name));
        assert!(readbacks.len() >= 3, "{}: expected PS UAV + VS UAV + color target", gpu.id.name);

        let ps_uav = &readbacks[0];
        let vs_uav = &readbacks[1];
        let color_bytes = &readbacks[2];

        // Every vertex 0..96 — specifically vertex 0 — must execute strictly ONCE (zero degenerate replays).
        for v in 0..VERTICES {
            let u = read_u4(vs_uav, v as usize);
            assert_eq!(
                u,
                [1, v, v - (v % 3), 0x1122_3344],
                "{}: VS side effect at guest_vid={v} must run strictly once",
                gpu.id.name
            );
        }

        // Every triangle 0..32 (including later triangles tri > 0) produces observable output with
        // preserved guest VertexId = tri * 3 in both UAV and color attachment.
        for tri in 0..triangles {
            let u = read_u4(ps_uav, tri as usize);
            assert_eq!(
                u,
                [1, tri * 3, tri, 0x55aa_1234],
                "{}: UAV pixel for tri={tri} must record count=1, VertexId={}, tri={tri}",
                gpu.id.name,
                tri * 3
            );
            let c = read_f4(color_bytes, tri as usize);
            assert_eq!(
                c,
                [(tri * 3) as f32, tri as f32, 1.0, 1.0],
                "{}: color attachment pixel for tri={tri} must survive later split passes",
                gpu.id.name
            );
        }

        // Pixel (15, 15) accumulates serialized RMW across all 32 split draws.
        let accum_pix = (SIDE * SIDE - 1) as usize;
        assert_eq!(
            read_u4(ps_uav, accum_pix),
            [triangles, (triangles - 1) * 3, triangles - 1, 0x0000_beef],
            "{}: RMW accumulator at (15,15) must see exactly {triangles} serialized passes",
            gpu.id.name
        );
        assert_eq!(
            read_f4(color_bytes, accum_pix),
            [triangles as f32, (triangles - 1) as f32, 2.0, 1.0],
            "{}: color attachment at (15,15) must reflect the final split pass",
            gpu.id.name
        );
    }
}

#[test]
fn ps_reading_primitive_id_keeps_single_draw_with_exact_primitive_id_and_single_vs_exec() {
    let vs_words = build_split_test_vs();
    let ps_words = build_split_test_ps(true);
    if vesuvite_shader::spirv_val::is_available_for("vulkan1.3") {
        vesuvite_shader::spirv_val::validate_words(&vs_words, "vulkan1.3").expect("valid VS");
        vesuvite_shader::spirv_val::validate_words(&ps_words, "vulkan1.3").expect("valid PS");
    }
    let set0 = vec![Set0Binding {
        binding: 1,
        ty: vk::DescriptorType::STORAGE_IMAGE,
        slots: vec![Set0Desc::Image { image: 0 }, Set0Desc::Image { image: 1 }],
    }];
    assert!(spirv_has_storage_image_rmw(&ps_words, &set0));
    assert!(spirv_reads_primitive_id(&ps_words));

    let vs = minimal_shader(HwStage::Vs, vs_words);
    let ps = minimal_shader(HwStage::Ps, ps_words);
    let probe = Probe::open().expect("open Vulkan");
    let pair = probe.pair().expect("open dual GPUs");

    let triangles = VERTICES / 3;
    for gpu in &pair {
        let job = CorpusJob {
            spirv: &[],
            required_subgroup_size: None,
            groups: [1, 1, 1],
            push: [0; crate::gpu::PUSH_BYTES as usize],
            push_ptrs: Vec::new(),
            buffers: Vec::new(),
            ptrs: Vec::new(),
            set0: set0.clone(),
            images: vec![make_uav(), make_uav()],
            samplers: Vec::new(),
            records: None,
        };
        let readbacks = run_paired_job(
            gpu,
            &vs,
            &ps,
            job,
            vec![vk::Format::R32G32B32A32_SFLOAT],
            true,
        )
        .unwrap_or_else(|e| panic!("{}: unsplit PrimitiveId draw failed: {e:?}", gpu.id.name));
        let ps_uav = &readbacks[0];
        let vs_uav = &readbacks[1];
        let color_bytes = &readbacks[2];

        for v in 0..VERTICES {
            assert_eq!(
                read_u4(vs_uav, v as usize),
                [1, v, v - (v % 3), 0x1122_3344],
                "{}: VS side effect at guest_vid={v} must run strictly once",
                gpu.id.name
            );
        }
        for tri in 0..triangles {
            assert_eq!(
                read_u4(ps_uav, tri as usize),
                [1, tri * 3, tri, 0x55aa_1234],
                "{}: PrimitiveId-reading PS must preserve exact PrimitiveId={tri} and VertexId={}",
                gpu.id.name,
                tri * 3
            );
            assert_eq!(
                read_f4(color_bytes, tri as usize),
                [(tri * 3) as f32, tri as f32, 1.0, 1.0],
                "{}: PrimitiveId-reading PS color output for tri={tri}",
                gpu.id.name
            );
        }
    }
}
