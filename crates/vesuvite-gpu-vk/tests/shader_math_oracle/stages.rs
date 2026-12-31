//! Wave64 mesh, vertex and pixel oracles translate console-style shaders at each GPU's own wave width and validate graphics readback.

use ash::vk;
use vesuvite_shader::emit_spirv::SpirvShader;

use super::asm::op::*;
use super::asm::*;
use super::container::{ms_container, ps_container};
use super::gpu::{Gpu, GpuInfo, host};
use super::gpu_gfx::{GfxOutput, MeshJob, PixelJob, ms_line_record_frag_spv, ms_noop_frag_spv, ps_lower_right_tri_vert_spv};
use super::oracle::{assert_dual_gpu_if_required, device_float_contract, spirv_val, spirv_val_strict, translate_container_in_heap_with};

const SHOWN: usize = 12;
const CLEARED: [u32; 4] = [0xDEAD_BEEF; 4];
const SOFFSET_ZERO: u32 = int(0);
const LINE_RECORD_UAV_BYTES: usize = 12288;
const LINE_TABLE_PRIMS: usize = 4096;
const LINE_TABLE_VERTS: usize = 8192;
const LINE_RECORD_BYTES: usize = 32;
const LINES: usize = 128;
const TICKET_UAV_BYTES: usize = 4096;
const TICKETS: usize = 128;
const PS_RECORD_BASE: u32 = 16;
const PS_RECORDS: usize = 256;
const PS_UAV_BYTES: usize = PS_RECORD_BASE as usize + 16 * PS_RECORDS;
const PS_EDGE: u32 = 8;
const PS_TAG_MASK: u32 = 0xffff_ffc0;

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn shown(mut lines: Vec<String>) -> Vec<String> {
    if lines.len() > SHOWN {
        let all = lines.len();
        lines.truncate(SHOWN);
        lines.push(format!("... {all} failures in all"));
    }
    lines
}

fn uav_view(a: &mut Asm, root: u32, view: u32, bytes: u32) {
    a.push(sop1(S_MOV_B32, view, root));
    a.push(sop1(S_MOV_B32, view + 1, root + 1));
    a.s_mov_lit(view + 2, bytes);
    a.s_mov_lit(view + 3, VIEW_DWORD3_OOB3);
}

fn store4(a: &mut Asm, data: [u32; 4], vaddr: u32, view: u32, base: u32) {
    for (i, vdata) in data.into_iter().enumerate() {
        a.push2(mubuf(BUFFER_STORE_DWORD, vdata, vaddr, view, SOFFSET_ZERO, base + 4 * i as u32, true, false));
    }
}

fn wave_id_into(a: &mut Asm, vdst: u32) {
    a.push(sop2(S_LSHR_B32, 20, 3, int(24)));
    a.push(sop2(S_AND_B32, 20, 20, int(15)));
    a.push(vop1(V_MOV_B32, vdst, 20));
}

fn atomic_ticket(a: &mut Asm, view: u32, ticket: u32, zero: u32) {
    a.push(vop1(V_MOV_B32, ticket, int(1)));
    a.push(vop1(V_MOV_B32, zero, int(0)));
    a.push2(mubuf(BUFFER_ATOMIC_ADD, ticket, zero, view, SOFFSET_ZERO, 0, true, true));
    a.wait();
}

fn translate_validated(name: &str, container: &[u8], info: &GpuInfo) -> Result<SpirvShader, String> {
    let shader = translate_container_in_heap_with(name, container, info.host_wave(), None, info.spirv_caps(), device_float_contract(info))?;
    spirv_val(shader.spirv_bytes()).map_err(|e| format!("spirv-val: {e}"))?;
    Ok(shader)
}

struct StageRun {
    executed: bool,
    failures: Vec<String>,
}

impl StageRun {
    fn ran(failures: Vec<String>) -> Self {
        StageRun { executed: true, failures }
    }

    fn not_run(failures: Vec<String>) -> Self {
        StageRun { executed: false, failures }
    }
}

fn run_on_gpus(name: &str, mesh: bool, mut per_gpu: impl FnMut(&mut Gpu) -> Result<StageRun, String>) {
    let host = host();
    let mut executed_infos: Vec<GpuInfo> = Vec::new();
    let mut failures = Vec::new();
    for g in &host.gpus {
        let mut gpu = g.lock().unwrap_or_else(|e| e.into_inner());
        let info = gpu.info.clone();
        let capable = if mesh { info.has_mesh_shader } else { info.has_graphics };
        if !capable {
            eprintln!("oracle {name}: skipped {} (no {} pipeline)", info.label(), if mesh { "mesh" } else { "graphics" });
            continue;
        }
        let run = per_gpu(&mut gpu).unwrap_or_else(|e| StageRun::not_run(vec![e]));
        if run.executed {
            executed_infos.push(info.clone());
        } else if run.failures.is_empty() {
            failures.push(format!("{name} on {}: the stage did not execute", info.label()));
        }
        failures.extend(run.failures.into_iter().map(|m| format!("{name} on {}: {m}", info.label())));
    }
    assert!(failures.is_empty(), "{name} failed:\n{}", failures.join("\n"));
    assert!(!executed_infos.is_empty(), "{name}: no hardware Vulkan GPU ran the stage ({:?})", host.skipped);
    let infos: Vec<&GpuInfo> = executed_infos.iter().collect();
    assert_dual_gpu_if_required(&infos, name);
}

fn mesh_job<'a>(shader: &'a SpirvShader, fs: &'a [u8], memory: &'a [u8], width: u32, height: u32, subgroup: Option<u32>, full: bool, k_high: u32) -> MeshJob<'a> {
    MeshJob {
        ms_spirv: shader.spirv_bytes(),
        ms_required_subgroup_size: subgroup,
        ms_require_full_subgroups: full,
        fs_spirv: fs,
        width,
        height,
        user: [0; 4],
        memory,
        root_bindings: shader.root_bindings.len(),
        clear: CLEARED,
        plan: shader.push_plan.as_ref().map(|plan| (plan, k_high)),
    }
}

fn ps_run(gpu: &mut Gpu, shader: &SpirvShader, vs: &[u8], memory: &[u8], wave: u32) -> Result<GfxOutput, String> {
    let k_high = gpu.info.k_high();
    gpu.run_pixel(&PixelJob {
        vs_spirv: vs,
        ps_spirv: shader.spirv_bytes(),
        ps_required_subgroup_size: Some(wave),
        width: PS_EDGE,
        height: PS_EDGE,
        user: [0; 4],
        memory,
        root_bindings: shader.root_bindings.len(),
        clear: CLEARED,
        plan: shader.push_plan.as_ref().map(|plan| (plan, k_high)),
    })
}

pub fn run_companion_spirv_self_check() {
    for (name, spirv) in [
        ("ms_noop_frag", ms_noop_frag_spv()),
        ("vs_flat_frag", super::gpu_gfx::flat_frag_spv(false)),
        ("ms_line_record_frag", ms_line_record_frag_spv()),
        ("ps_lower_right_tri_vert", ps_lower_right_tri_vert_spv()),
    ] {
        if let Err(e) = spirv_val_strict(&spirv) {
            panic!("companion SPIR-V {name} fails spirv-val: {e}");
        }
    }
}

fn ms_lines_code(dynamic: bool) -> Vec<u32> {
    let mut a = Asm::new();
    if dynamic {
        a.push(sop1(S_MOV_B32, M0, 8));
    } else {
        a.s_mov_lit(M0, 128 | (128 << 12));
    }
    a.push(s_sendmsg(GS_ALLOC_REQ));
    a.push2(vop3(V3_MBCNT_LO, 0, neg(1), int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 0, neg(1), v(0), 0));
    wave_id_into(&mut a, 1);
    a.push(vop2(V_LSHLREV_B32, 2, int(6), 1));
    a.push(vop2(V_ADD_NC_U32, 2, v(2), 0));
    uav_view(&mut a, 12, 16, LINE_RECORD_UAV_BYTES as u32);
    atomic_ticket(&mut a, 16, 10, 9);
    a.push(vop2(V_LSHLREV_B32, 11, int(4), 10));
    store4(&mut a, [2, 0, 1, 10], 11, 16, 16);
    a.push(vop2(V_AND_B32, 3, int(15), 2));
    a.push(vop2(V_LSHRREV_B32, 4, int(4), 2));
    a.push(vop1(V_CVT_F32_U32, 5, v(3)));
    a.lit(vop2(V_MUL_F32, 5, LITERAL, 5), 0.125f32.to_bits());
    a.lit(vop2(V_ADD_F32, 5, LITERAL, 5), (-0.9375f32).to_bits());
    a.push(vop1(V_CVT_F32_U32, 6, v(4)));
    a.lit(vop2(V_MUL_F32, 6, LITERAL, 6), 0.25f32.to_bits());
    a.lit(vop2(V_ADD_F32, 6, LITERAL, 6), (-0.875f32).to_bits());
    a.push(vop1(V_MOV_B32, 7, int(0)));
    a.push(vop1(V_MOV_B32, 8, INLINE_ONE_F));
    a.push2(exp(EXP_POS0, [5, 6, 7, 8], 0xf, false, false));
    let tag = if dynamic {
        a.push(vop2(V_LSHLREV_B32, 22, int(2), 2));
        a.lit(vop2(V_XOR_B32, 23, LITERAL, 2), 0x55aa);
        a.push2(ds(DS_WRITE_B32, 0, 22, 23, 0)).wait();
        a.push(sopp(S_BARRIER, 0));
        a.lit(vop2(V_XOR_B32, 22, LITERAL, 22), 32 * 4);
        a.push2(ds(DS_READ_B32, 24, 22, 0, 0)).wait();
        24
    } else {
        2
    };
    a.lit(vop2(V_OR_B32, 12, LITERAL, tag), 0x5A5A_0000);
    a.push2(exp(EXP_PARAM1, [2, 0, 1, 12], 0xf, false, false));
    a.lit(vop2(V_OR_B32, 13, LITERAL, tag), 0xA5A5_0000);
    a.push2(exp(EXP_PARAM0, [2, 0, 1, 13], 0xf, false, false));
    a.push(vop2(V_ADD_NC_U32, 14, int(1), 2));
    a.lit(vop2(V_AND_B32, 14, LITERAL, 14), 127);
    a.push(vop2(V_LSHLREV_B32, 14, int(10), 14));
    a.push(vop2(V_OR_B32, 14, v(2), 14));
    if dynamic {
        a.push(vop2(V_LSHLREV_B32, 25, int(31), 2));
        a.push(vop2(V_OR_B32, 14, v(25), 14));
    }
    a.push2(exp(EXP_PRIM, [14, 0, 0, 0], 0x1, true, false));
    a.finish()
}

fn check_ticket_records(uav: &[u32]) -> Vec<String> {
    let mut failures = Vec::new();
    if uav[0] != TICKETS as u32 {
        failures.push(format!("UAV[0] ticket counter {} != {TICKETS}", uav[0]));
    }
    let mut seen_tid = [0u32; TICKETS];
    for r in 0..TICKETS {
        let at = 4 + 4 * r;
        let [tid, lane, wave, idx] = [uav[at], uav[at + 1], uav[at + 2], uav[at + 3]];
        if idx != r as u32 || wave >= 2 || lane >= 64 || tid != wave * 64 + lane {
            failures.push(format!("record {r}: tid={tid} lane={lane} wave_id={wave} idx={idx}"));
        }
        if let Some(n) = seen_tid.get_mut(tid as usize) {
            *n += 1;
        }
    }
    let missing: Vec<usize> = (0..TICKETS).filter(|&t| seen_tid[t] == 0).collect();
    let repeated: Vec<(usize, u32)> = (0..TICKETS).filter(|&t| seen_tid[t] > 1).map(|t| (t, seen_tid[t])).collect();
    if !missing.is_empty() || !repeated.is_empty() {
        failures.push(format!("tid is not a bijection onto 0..{TICKETS}: missing {missing:?}, repeated (tid, count) {repeated:?}, seen_tid histogram {seen_tid:?}"));
    }
    shown(failures)
}

fn check_line_tables(uav: &[u32], counts: Option<(u32, u32)>) -> Vec<String> {
    let mut failures = Vec::new();
    for k in 0..LINES as u32 {
        let visible = counts.is_none_or(|(verts, prims)| k < prims && k + 1 < verts && k % 2 == 0);
        let tag = if counts.is_some() { (k ^ 32) ^ 0x55aa } else { k };
        let want = [
            ("prim", LINE_TABLE_PRIMS, [k, k & 63, k >> 6, 0xA5A5_0000 | tag]),
            ("vert", LINE_TABLE_VERTS, [k, k & 63, k >> 6, 0x5A5A_0000 | tag]),
        ];
        for (table, base, payload) in want {
            let at = (base + LINE_RECORD_BYTES * k as usize) / 4;
            let (claim, got) = (uav[at], [uav[at + 1], uav[at + 2], uav[at + 3], uav[at + 4]]);
            let expected = if visible { (1, payload) } else { (0, [0; 4]) };
            if (claim, got) != expected {
                failures.push(format!("{table} out [{k}]: claim={claim} payload={got:x?}, want {expected:x?}"));
            }
        }
    }
    shown(failures)
}

pub fn run_ms_wave64_mbcnt_all_ones_console_lanes() {
    let name = "ms_wave64_mbcnt_all_ones_console_lanes";
    let container = ms_container(&ms_lines_code(false), 128, 128, 128, 0, 1, true, true);
    let fs = ms_line_record_frag_spv();
    run_on_gpus(name, true, |gpu| {
        let shader = translate_validated(name, &container, &gpu.info)?;
        let memory = vec![0u8; LINE_RECORD_UAV_BYTES];
        let out = gpu.run_mesh(&mesh_job(&shader, &fs, &memory, 64, 32, shader.required_subgroup_size, false, gpu.info.k_high()))?;
        let uav = words(&out.memory);
        let phase_a = check_ticket_records(&uav);
        if !phase_a.is_empty() {
            return Ok(StageRun::ran(phase_a.into_iter().map(|m| format!("phase A (UAV tickets): {m}")).collect()));
        }
        Ok(StageRun::ran(check_line_tables(&uav, None).into_iter().map(|m| format!("phase B (OutputLinesEXT claims): {m}")).collect()))
    });
}

fn ms_ballot_code() -> Vec<u32> {
    let mut a = Asm::new();
    a.push(sop1(S_MOV_B32, M0, int(0)));
    a.push(s_sendmsg(GS_ALLOC_REQ));
    uav_view(&mut a, 12, 16, TICKET_UAV_BYTES as u32);
    atomic_ticket(&mut a, 16, 10, 9);
    a.lit(vopc(V_CMP_GT_U32, LITERAL, 10), 128);
    a.push2(vop3(V3_MBCNT_LO, 11, VCC_LO, int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 11, VCC_HI, v(11), 0));
    a.push(vop2(V_ADD_NC_U32, 14, int(1), 11));
    a.push(vop1(V_MOV_B32, 15, int(4)));
    a.push2(mubuf(BUFFER_ATOMIC_UMAX, 14, 15, 16, SOFFSET_ZERO, 0, true, false));
    a.push(vop2(V_AND_B32, 12, int(1), 11));
    a.push(vopc(V_CMP_EQ_U32, int(0), 12));
    a.push2(vop3(V3_MBCNT_LO, 13, VCC_LO, int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 13, VCC_HI, v(13), 0));
    wave_id_into(&mut a, 16);
    a.push(vop2(V_LSHLREV_B32, 17, int(4), 10));
    store4(&mut a, [10, 11, 13, 16], 17, 16, 16);
    a.push(vop1(V_MOV_B32, 19, int(0)));
    a.push(vop1(V_MOV_B32, 20, INLINE_ONE_F));
    a.push2(exp(EXP_POS0, [19, 19, 19, 20], 0xf, false, false));
    a.v_mov_lit(21, 0xBEEF_0001);
    a.push(vop1(V_MOV_B32, 22, int(1)));
    a.push2(exp(EXP_PARAM0, [21, 19, 19, 22], 0xf, false, false));
    a.v_mov_lit(23, 0x0020_0400);
    a.push2(exp(EXP_PRIM, [23, 19, 19, 19], 0x1, true, false));
    a.finish()
}

fn check_ballot_records(uav: &[u32], width: u32) -> Vec<String> {
    let mut failures = Vec::new();
    if uav[0] != TICKETS as u32 {
        failures.push(format!("UAV[0] ticket counter {} != {TICKETS}", uav[0]));
    }
    if uav[1] != width {
        failures.push(format!("UAV[1] runtime width {} != expected wave {width}", uav[1]));
    }
    let mut ranks = vec![0u32; width as usize];
    for r in 0..TICKETS {
        let at = 4 + 4 * r;
        let [ticket, full, even] = [uav[at], uav[at + 1], uav[at + 2]];
        if ticket != r as u32 || full >= width || even != (full + 1) >> 1 {
            failures.push(format!("record {r}: ticket={ticket} full_rank={full} even_rank={even} wave_id={}", uav[at + 3]));
        }
        if let Some(n) = ranks.get_mut(full as usize) {
            *n += 1;
        }
    }
    let each = TICKETS as u32 / width;
    if ranks.iter().any(|&n| n != each) {
        failures.push(format!("full-ballot rank histogram is not uniform at {each} per rank: {ranks:?}"));
    }
    shown(failures)
}

/// V2 ranks ballots in the guest's wave64 on every host.
const GUEST_BALLOT_WIDTH: u32 = 64;

pub fn run_ms_wave64_mbcnt_ballot_host_ranks() {
    let name = "ms_wave64_mbcnt_ballot_host_ranks";
    let container = ms_container(&ms_ballot_code(), 128, 3, 1, 0, 2, false, true);
    let fs = ms_noop_frag_spv();
    run_on_gpus(name, true, |gpu| {
        let width = gpu.info.host_wave();
        let shader = translate_validated(name, &container, &gpu.info)?;
        if shader.required_subgroup_size.is_some_and(|pin| pin != width) {
            return Ok(StageRun::not_run(vec![format!("translated with mismatched subgroup pin {:?}; host width is {width}", shader.required_subgroup_size)]));
        }
        let memory = vec![0u8; TICKET_UAV_BYTES];
        let out = gpu.run_mesh(&mesh_job(&shader, &fs, &memory, 16, 16, Some(width), true, gpu.info.k_high()))?;
        let mut failures = check_ballot_records(&words(&out.memory), GUEST_BALLOT_WIDTH);
        if let Some(at) = out.pixels.iter().position(|p| *p != CLEARED) {
            failures.push(format!("render target pixel {at} changed to {:x?}; the culled mesh must draw nothing", out.pixels[at]));
        }
        Ok(StageRun::ran(failures))
    });
}

fn ps_prologue(a: &mut Asm, tag_base: u32, tag_reg: u32) {
    a.push(sop1(S_MOV_B64, 18, EXEC_LO));
    a.push(sop1(S_WQM_B64, EXEC_LO, EXEC_LO));
    a.push(vop1(V_CVT_U32_F32, 2, v(0)));
    a.push(vop1(V_CVT_U32_F32, 3, v(1)));
    a.push(vop2(V_LSHLREV_B32, 4, int(3), 3));
    a.push(vop2(V_OR_B32, 4, v(2), 4));
    a.v_mov_lit(tag_reg, tag_base);
    a.push(vop2(V_OR_B32, tag_reg, v(tag_reg), 4));
}

fn ps_epilogue_stores(a: &mut Asm, data: [u32; 4], max_records: u32) {
    uav_view(a, 4, 12, PS_RECORD_BASE + 16 * max_records);
    atomic_ticket(a, 12, 11, 12);
    a.lit(vopc(V_CMP_GT_U32, LITERAL, 11), max_records);
    a.push(sop1(S_AND_SAVEEXEC_B64, 24, VCC_LO));
    let skip = a.label();
    a.branch(S_CBRANCH_EXECZ, skip);
    a.push(vop2(V_LSHLREV_B32, 10, int(4), 11));
    store4(a, data, 10, 12, PS_RECORD_BASE);
    a.bind(skip);
    a.push(sop1(S_MOV_B64, EXEC_LO, 24));
    a.push2(exp(EXP_MRT0, data, 0xf, true, true));
}

fn ps_wide_latch_code_cap(max_records: u32) -> Vec<u32> {
    let mut a = Asm::new();
    ps_prologue(&mut a, 0x5000, 5);
    a.push(vop2(V_ADD_NC_U32, 6, v(2), 3));
    a.push(vopc(V_CMP_LT_U32, int(7), 6));
    a.push(vop2(V_SUBREV_NC_U32, 7, int(7), 6));
    a.push(vop2(V_CNDMASK_B32, 6, int(0), 7));
    a.push(sop1(S_MOV_B32, 20, int(0)));
    let header = a.here();
    a.push(sop2(S_AND_B64, 10, 18, EXEC_LO));
    a.push(sop1(S_FF1_I32_B64, 21, 10));
    a.push2(vop3(V3_READLANE_B32, 22, v(5), 21, 0));
    a.push(vop1(V_MOV_B32, 8, 22));
    a.push(sop2(S_ADD_U32, 20, 20, int(1)));
    a.push(vopc(V_CMP_LT_U32, 20, 6));
    a.branch(S_CBRANCH_VCCNZ, header);
    a.push(sop1(S_MOV_B64, EXEC_LO, 18));
    a.push(vop1(V_MOV_B32, 9, 20));
    ps_epilogue_stores(&mut a, [2, 3, 9, 8], max_records);
    a.finish()
}

fn ps_wide_latch_code() -> Vec<u32> {
    ps_wide_latch_code_cap(PS_RECORDS as u32)
}

fn ps_readfirstlane_demote_code() -> Vec<u32> {
    let mut a = Asm::new();
    ps_prologue(&mut a, 0x6000, 5);
    a.v_mov_lit(6, 0x7000);
    a.push(vop2(V_OR_B32, 6, v(6), 4));
    a.push(vopc(V_CMPX_EQ_U32, int(7), 2));
    a.push(sop2(S_ANDN2_B64, 18, 18, EXEC_LO));
    let kill = a.label();
    a.branch(S_CBRANCH_SCC0, kill);
    a.push(sop1(S_WQM_B64, EXEC_LO, 18));
    a.push(sop2(S_AND_B64, 10, 18, EXEC_LO));
    a.push(sop1(S_FF1_I32_B64, 21, 10));
    a.push2(vop3(V3_READLANE_B32, 22, v(5), 21, 0));
    a.push(vop1(V_MOV_B32, 8, 22));
    a.push(vop1(V_READFIRSTLANE_B32, 23, v(6)));
    a.push(vop1(V_MOV_B32, 9, 23));
    a.push(sop1(S_MOV_B64, EXEC_LO, 18));
    ps_epilogue_stores(&mut a, [2, 3, 8, 9], PS_RECORDS as u32);
    a.push(sopp(S_ENDPGM, 0));
    a.bind(kill);
    a.push2(exp(EXP_NULL, [0, 0, 0, 0], 0x0, true, true));
    a.finish()
}

fn decoded(tag: u32, prefix: u32) -> Option<(u32, u32)> {
    (tag & PS_TAG_MASK == prefix).then_some(((tag & 7), (tag >> 3) & 7))
}

struct PsRule {
    live: fn(u32, u32) -> bool,
    record: fn(u32, u32, [u32; 4]) -> bool,
    want: &'static str,
}

fn check_ps_records(out: &GfxOutput, rule: &PsRule) -> Vec<String> {
    let mut failures = Vec::new();
    let uav = words(&out.memory);
    let count = uav[0] as usize;
    let live_pixels: Vec<(u32, u32)> = (0..PS_EDGE).flat_map(|y| (0..PS_EDGE).map(move |x| (x, y))).filter(|&(x, y)| (rule.live)(x, y)).collect();
    if count < live_pixels.len() || count > PS_RECORDS {
        failures.push(format!("UAV[0] record count {count}, want {}..={PS_RECORDS}", live_pixels.len()));
    }
    if uav[1..4] != [0; 3] {
        failures.push(format!("UAV header words 1..4 hold {:x?}, want zero", &uav[1..4]));
    }
    let base = PS_RECORD_BASE as usize / 4;
    let recorded = count.min(PS_RECORDS);
    let records: Vec<[u32; 4]> = (0..recorded).map(|r| std::array::from_fn(|i| uav[base + 4 * r + i])).collect();
    if let Some(at) = (base + 4 * recorded..uav.len()).find(|&w| uav[w] != 0) {
        failures.push(format!("UAV word {at} = {:#010x} lies past the {recorded} claimed records", uav[at]));
    }
    for (r, rec) in records.iter().enumerate() {
        let [x, y, ..] = *rec;
        if x >= PS_EDGE || y >= PS_EDGE || !(rule.live)(x, y) {
            failures.push(format!("record {r} {rec:x?} was written by a pixel that is uncovered or killed"));
        } else if !(rule.record)(x, y, *rec) {
            failures.push(format!("record {r} {rec:x?} for ({x},{y}): want {}", rule.want));
        }
    }
    for y in 0..PS_EDGE {
        for x in 0..PS_EDGE {
            let rt = out.pixels[(y * PS_EDGE + x) as usize];
            if !(rule.live)(x, y) {
                if rt != CLEARED {
                    failures.push(format!("({x},{y}) is uncovered or killed yet rt={rt:x?}, want the clear colour"));
                }
            } else if !records.contains(&rt) || rt[..2] != [x, y] {
                failures.push(format!("({x},{y}) rt={rt:x?} matches no UAV record of its own pixel"));
            }
        }
    }
    shown(failures)
}

fn covered(x: u32, y: u32) -> bool {
    x + y >= PS_EDGE
}

fn survives(x: u32, y: u32) -> bool {
    covered(x, y) && x != 7
}

const WIDE_LATCH: PsRule = PsRule {
    live: covered,
    record: |x, y, [_, _, iters, tag]| {
        let first_ok = decoded(tag, 0x5000).is_some_and(|(fx, fy)| covered(fx, fy));
        let quad_ok = (x, y) != (4, 4) || iters >= 3;
        (x + y - 7..=7).contains(&iters) && first_ok && quad_ok
    },
    want: "iters in (x+y-7)..=7 (at least 3 at (4,4), whose quad shares the loop with (5,5)), first-of tag 0x5000|id of a covered pixel",
};

fn in_covered_quad(x: u32, y: u32) -> bool {
    x < PS_EDGE && y < PS_EDGE && (0..4).any(|i| covered((x & !1) | (i & 1), (y & !1) | (i >> 1)))
}

// v2 runs v_readfirstlane at 0x54 under Wqm(live), so a raster-helper lane of a partially covered quad can be the first active lane.
const READFIRSTLANE_DEMOTE: PsRule = PsRule {
    live: survives,
    record: |_, _, [_, _, first, rfl]| {
        decoded(first, 0x6000).is_some_and(|(fx, fy)| survives(fx, fy)) && decoded(rfl, 0x7000).is_some_and(|(fx, fy)| in_covered_quad(fx, fy))
    },
    want: "first tag naming a surviving pixel, rfl tag naming a pixel of a partially covered quad",
};

fn ps_stage_run(name: &str, code: &[u32], rule: &PsRule) {
    let container = ps_container(code, 0x0300, 0);
    let vs = ps_lower_right_tri_vert_spv();
    run_on_gpus(name, false, |gpu| {
        let wave = gpu.info.host_wave();
        let shader = translate_validated(name, &container, &gpu.info)?;
        let mut failures = Vec::new();
        if shader.required_subgroup_size.is_some_and(|pin| pin != wave) {
            failures.push(format!("translated with mismatched subgroup pin {:?}; host width is {wave}", shader.required_subgroup_size));
        }
        let plan = gpu.caps.resolve_stage(vk::ShaderStageFlags::FRAGMENT, Some(wave), None, false);
        if plan.required_subgroup_size != Some(wave) {
            failures.push(format!(
                "cannot pin the fragment subgroup size to the host wave {wave} (requiredSubgroupSizeStages {:?})",
                gpu.info.required_subgroup_size_stages
            ));
        }
        if !failures.is_empty() {
            return Ok(StageRun::not_run(failures));
        }
        let out = ps_run(gpu, &shader, &vs, &[0u8; PS_UAV_BYTES], wave)?;
        Ok(StageRun::ran(check_ps_records(&out, rule)))
    });
}

pub fn run_ps_wave64_wide_latch_firstof_helper() {
    ps_stage_run("ps_wave64_wide_latch_firstof_helper", &ps_wide_latch_code(), &WIDE_LATCH);
}

pub fn run_ps_wave64_readfirstlane_helper_demote() {
    ps_stage_run("ps_wave64_readfirstlane_helper_demote", &ps_readfirstlane_demote_code(), &READFIRSTLANE_DEMOTE);
}

pub fn run_ps_wave64_overflow_guard_skips_excess_stores() {
    let cap: usize = 4;
    let name = "ps_wave64_overflow_guard_skips_excess_stores";
    let container = ps_container(&ps_wide_latch_code_cap(cap as u32), 0x0300, 0);
    let vs = ps_lower_right_tri_vert_spv();
    spirv_val_strict(&vs).expect("lower-right triangle VS must validate");
    let guard_bytes = PS_RECORD_BASE as usize + 16 * (cap + 8);
    run_on_gpus(name, false, |gpu| {
        let wave = gpu.info.host_wave();
        let shader = translate_validated(name, &container, &gpu.info)?;
        if shader.required_subgroup_size.is_some_and(|pin| pin != wave) {
            return Ok(StageRun::not_run(vec![format!("translated with mismatched subgroup pin {:?}; host width is {wave}", shader.required_subgroup_size)]));
        }
        let out = ps_run(gpu, &shader, &vs, &vec![0u8; guard_bytes], wave)?;
        let uav = words(&out.memory);
        let mut failures = Vec::new();
        let count = uav[0] as usize;
        if count < 28 {
            failures.push(format!("UAV[0] overflow counter {count}, want >= 28"));
        }
        if uav[1..4] != [0; 3] {
            failures.push(format!("UAV header words 1..4 hold {:x?}, want zero", &uav[1..4]));
        }
        let base = PS_RECORD_BASE as usize / 4;
        for r in 0..cap {
            let rec: [u32; 4] = std::array::from_fn(|i| uav[base + 4 * r + i]);
            if !(WIDE_LATCH.live)(rec[0], rec[1]) || !(WIDE_LATCH.record)(rec[0], rec[1], rec) {
                failures.push(format!("overflow record {r} invalid: {rec:x?}"));
            }
        }
        let guard_start = base + 4 * cap;
        if let Some(at) = (guard_start..uav.len()).find(|&w| uav[w] != 0) {
            failures.push(format!("excess store escaped capacity {cap}: UAV word {at} = {:#010x}", uav[at]));
        }
        Ok(StageRun::ran(failures))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_tags_reject_reserved_bits_6_and_7() {
        assert_eq!(decoded(0x5000 | (3 << 3) | 5, 0x5000), Some((5, 3)));
        assert_eq!(decoded(0x503f, 0x5000), Some((7, 7)));
        for reserved in [0x40, 0x80, 0xc0] {
            assert_eq!(decoded(0x5000 | reserved | 9, 0x5000), None, "tag {:#x}", 0x5000 | reserved | 9);
        }
        assert_eq!(decoded(0x6005, 0x5000), None);
    }

    fn rt_and_uav(records: &[[u32; 4]], pixels: &[((u32, u32), [u32; 4])]) -> GfxOutput {
        let mut uav = vec![0u32; PS_UAV_BYTES / 4];
        uav[0] = records.len() as u32;
        for (r, rec) in records.iter().enumerate() {
            uav[PS_RECORD_BASE as usize / 4 + 4 * r..][..4].copy_from_slice(rec);
        }
        let mut rt = vec![CLEARED; (PS_EDGE * PS_EDGE) as usize];
        for &((x, y), p) in pixels {
            rt[(y * PS_EDGE + x) as usize] = p;
        }
        GfxOutput { memory: uav.iter().flat_map(|w| w.to_le_bytes()).collect(), pixels: rt }
    }

    fn surviving_records() -> Vec<[u32; 4]> {
        (0..PS_EDGE).flat_map(|y| (0..PS_EDGE).map(move |x| (x, y))).filter(|&(x, y)| survives(x, y)).map(|(x, y)| [x, y, 0x6000 | (7 << 3) | 1, 0x7000 | (7 << 3) | 1]).collect()
    }

    fn ballot_uav(width: u32) -> Vec<u32> {
        let mut uav = vec![0u32; 4 + 4 * TICKETS];
        uav[0] = TICKETS as u32;
        uav[1] = width;
        for r in 0..TICKETS {
            let full = r as u32 % width;
            uav[4 + 4 * r..][..4].copy_from_slice(&[r as u32, full, (full + 1) >> 1, 0]);
        }
        uav
    }

    #[test]
    fn ballot_ranks_are_guest_wave64_on_every_host() {
        assert_eq!(check_ballot_records(&ballot_uav(64), GUEST_BALLOT_WIDTH), Vec::<String>::new());
        let host_ranks = check_ballot_records(&ballot_uav(32), GUEST_BALLOT_WIDTH);
        assert!(host_ranks.iter().any(|f| f.contains("UAV[1] runtime width 32 != expected wave 64")), "{host_ranks:?}");
    }

    #[test]
    fn readfirstlane_rule_admits_helper_lanes_of_covered_quads_only_for_rfl() {
        assert!(!covered(6, 0) && covered(7, 1) && in_covered_quad(6, 0));
        assert!(!in_covered_quad(0, 0));
        let rec = |first: (u32, u32), rfl: (u32, u32)| [7, 7, 0x6000 | (first.1 << 3) | first.0, 0x7000 | (rfl.1 << 3) | rfl.0];
        let accepts = |rule: &PsRule, r: [u32; 4]| (rule.record)(r[0], r[1], r);
        assert!(accepts(&READFIRSTLANE_DEMOTE, rec((6, 7), (6, 0))));
        assert!(!accepts(&READFIRSTLANE_DEMOTE, rec((6, 7), (0, 0))));
        assert!(!accepts(&READFIRSTLANE_DEMOTE, rec((6, 0), (6, 7))));
        assert!(!accepts(&READFIRSTLANE_DEMOTE, rec((7, 7), (6, 7))));
        assert!(accepts(&READFIRSTLANE_DEMOTE, rec((6, 7), (6, 7))));
    }

    #[test]
    fn ps_records_accept_duplicates_and_reject_killed_writers() {
        let mut records = surviving_records();
        let pixels: Vec<_> = records.iter().map(|r| ((r[0], r[1]), *r)).collect();
        assert_eq!(check_ps_records(&rt_and_uav(&records, &pixels), &READFIRSTLANE_DEMOTE), Vec::<String>::new());
        records.push(records[0]);
        assert_eq!(check_ps_records(&rt_and_uav(&records, &pixels), &READFIRSTLANE_DEMOTE), Vec::<String>::new());
        records.push([7, 5, 0x6000 | (7 << 3) | 1, 0x7000 | (7 << 3) | 1]);
        let failures = check_ps_records(&rt_and_uav(&records, &pixels), &READFIRSTLANE_DEMOTE);
        assert!(failures.len() == 1 && failures[0].contains("uncovered or killed"), "{failures:?}");
        records.pop();
        records[1][3] = 0x7000 | 0x40 | (7 << 3) | 1;
        let failures = check_ps_records(&rt_and_uav(&records, &pixels), &READFIRSTLANE_DEMOTE);
        assert!(failures.iter().any(|f| f.contains("record 1")), "{failures:?}");
    }
}

#[test]
fn oracle_ms_wave64_dynamic_lds_exports() {
    let name = "ms_wave64_dynamic_lds_exports";
    let container = ms_container(&ms_lines_code(true), 128, 128, 128, 512, 1, true, true);
    let fs = ms_line_record_frag_spv();
    run_on_gpus(name, true, |gpu| {
        let shader = translate_validated(name, &container, &gpu.info)?;
        let memory = vec![0; LINE_RECORD_UAV_BYTES];
        let mut failures = Vec::new();
        for (verts, prims) in [(128, 128), (128, 33), (33, 64), (64, 63), (65, 65), (128, 0), (0, 128)] {
            let mut job = mesh_job(&shader, &fs, &memory, 64, 32, shader.required_subgroup_size, false, gpu.info.k_high());
            job.user[0] = verts | (prims << 12);
            let out = gpu.run_mesh(&job)?;
            let uav = words(&out.memory);
            failures.extend(check_ticket_records(&uav));
            failures.extend(check_line_tables(&uav, Some((verts, prims))).into_iter().map(|s| format!("alloc=({verts},{prims}) {s}")));
            if (verts == 0 || prims == 0) && out.pixels.iter().any(|&p| p != CLEARED) {
                failures.push(format!("alloc=({verts},{prims}) drew pixels"));
            }
        }
        Ok(StageRun::ran(shown(failures)))
    });
}

#[derive(Clone, Copy, Debug)]
enum WaveCase {
    ReadLane,
    First,
    Ballot,
    Reduce,
}

fn wave_body(case: WaveCase, root: u32) -> Vec<u32> {
    let mut a = Asm::new();
    uav_view(&mut a, root, 16, 4096);
    a.push(vop2(V_AND_B32, 1, int(63), 0));
    a.push(vop2(V_LSHLREV_B32, 2, int(5), 0));
    a.v_mov_lit(4, 0x00fd_7a3b);
    a.push2(vop3(V3_MAD_U32_U24, 3, v(0), v(4), int(0)));
    a.lit(vop2(V_ADD_NC_U32, 3, LITERAL, 3), 0x9e37_79b9);
    let mut regs = Vec::new();
    match case {
        WaveCase::ReadLane => {
            for lane in [0, 31, 32, 63] {
                a.push2(vop3(V3_READLANE_B32, 22, v(3), int(lane), 0));
                let dst = 32 + regs.len() as u32;
                a.push(vop1(V_MOV_B32, dst, 22));
                regs.push(dst);
            }
        }
        WaveCase::First => {
            for first in [32, 40, 63] {
                a.push(vopc(V_CMP_LE_U32, int(first), 1));
                a.push(sop1(S_AND_SAVEEXEC_B64, 20, VCC_LO));
                a.push(vop1(V_READFIRSTLANE_B32, 22, v(3)));
                a.push(sop1(S_MOV_B64, EXEC_LO, 20));
                let dst = 32 + regs.len() as u32;
                a.push(vop1(V_MOV_B32, dst, 22));
                regs.push(dst);
            }
        }
        WaveCase::Ballot => {
            a.push(vop2(V_AND_B32, 5, int(7), 1));
            a.push(vopc(V_CMP_NE_U32, int(4), 5));
            a.push(sop1(S_AND_SAVEEXEC_B64, 20, VCC_LO));
            for end in [33, 61] {
                a.push(vopc(V_CMP_GT_U32, int(end), 1));
                for op in [S_BCNT1_I32_B64, S_FF1_I32_B64, S_FLBIT_I32_B64] {
                    let dst = 32 + regs.len() as u32;
                    a.push(sop1(op, dst, VCC_LO));
                    regs.push(dst);
                }
            }
            a.push(sop1(S_MOV_B64, EXEC_LO, 20));
            for &dst in &regs {
                a.push(vop1(V_MOV_B32, dst, dst));
            }
        }
        WaveCase::Reduce => {
            a.s_mov_lit(30, 0x7654_3210);
            a.s_mov_lit(31, 0xfedc_ba98);
            for op in [V_MIN_U32, V_MAX_U32, V_ADD_NC_U32, V_AND_B32, V_OR_B32, V_XOR_B32] {
                a.push(vop1(V_MOV_B32, 6, v(3)));
                for step in [1, 2, 4, 8] {
                    a.push(vop2(op, 6, 0xfa, 6));
                    a.push(dpp_word(6, 0x160 + step, false, 0xf, 0xf));
                }
                a.push2(vop3(V3_PERMLANEX16, 7, v(6), 30, 31));
                a.push(vop2(op, 6, v(7), 6));
                a.push2(vop3(V3_READLANE_B32, 22, v(6), int(0), 0));
                a.push2(vop3(V3_READLANE_B32, 23, v(6), int(32), 0));
                a.push(vop1(V_MOV_B32, 7, 22));
                let dst = 32 + regs.len() as u32;
                a.push(vop2(op, dst, 23, 7));
                regs.push(dst);
            }
        }
    }
    for (j, r) in regs.into_iter().chain([0, 3]).enumerate() {
        a.push2(mubuf(BUFFER_STORE_DWORD, r, 2, 16, int(0), j as u32 * 4, true, false));
    }
    a.code
}

fn wave_reference(body: &[u32], root: usize) -> Vec<u8> {
    let mut user = vec![0; root];
    let base = super::oracle::FAKE_BASE;
    user.extend([base as u32, (base >> 32) as u32]);
    let mut memory = vec![0xcd; 4096];
    let mut code = body.to_vec();
    code.push(sopp(S_ENDPGM, 0));
    let launch = super::ref_eval::Launch { threads: 128, user_sgprs: user, lds_bytes: 0, base };
    super::ref_eval::run(&code, &launch, &mut memory).unwrap();
    memory
}

fn position(a: &mut Asm) {
    a.push(vop1(V_MOV_B32, 8, int(0)));
    a.push(vop1(V_MOV_B32, 9, INLINE_ONE_F));
    a.push2(exp(EXP_POS0, [8, 8, 8, 9], 0xf, true, false));
}

fn mesh_wave(case: WaveCase) {
    let name = format!("ms_wave64_{case:?}");
    let body = wave_body(case, 12);
    let want = words(&wave_reference(&body, 12));
    let mut a = Asm::new();
    a.push(sop1(S_MOV_B32, M0, int(0)));
    a.push(s_sendmsg(GS_ALLOC_REQ));
    a.push2(vop3(V3_MBCNT_LO, 0, neg(1), int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 0, neg(1), v(0), 0));
    wave_id_into(&mut a, 1);
    a.push(vop2(V_LSHLREV_B32, 1, int(6), 1));
    a.push(vop2(V_ADD_NC_U32, 0, v(1), 0));
    a.code.extend(body);
    position(&mut a);
    a.push2(exp(EXP_PARAM0, [8; 4], 0xf, false, false));
    a.push2(exp(EXP_PRIM, [8; 4], 1, true, false));
    let container = ms_container(&a.finish(), 128, 3, 1, 0, 2, false, true);
    let fs = ms_noop_frag_spv();
    run_on_gpus(&name, true, |gpu| {
        let shader = translate_validated(&name, &container, &gpu.info)?;
        let memory = vec![0xcd; 4096];
        let out = gpu.run_mesh(&mesh_job(&shader, &fs, &memory, 8, 8, shader.required_subgroup_size, false, gpu.info.k_high()))?;
        let got = words(&out.memory);
        let mut failures = Vec::new();
        for field in 0..8 {
            if let Some(i) = (field..want.len()).step_by(8).find(|&i| got[i] != want[i]) {
                failures.push(format!("tid={} field={field} got={:#010x} want={:#010x}", i / 8, got[i], want[i]));
            }
        }
        if out.pixels.iter().any(|&p| p != CLEARED) {
            failures.push("zero allocation drew pixels".into());
        }
        Ok(StageRun::ran(failures))
    });
}

#[test]
fn oracle_ms_wave64_readlane() {
    mesh_wave(WaveCase::ReadLane);
}

#[test]
fn oracle_ms_wave64_upper_first() {
    mesh_wave(WaveCase::First);
}

#[test]
fn oracle_ms_wave64_ballot_holes() {
    mesh_wave(WaveCase::Ballot);
}

#[test]
fn oracle_ms_wave64_reductions() {
    mesh_wave(WaveCase::Reduce);
}

#[test]
fn oracle_vs_wave64_contracts() {
    let mut failures = Vec::new();
    let mut infos = Vec::new();
    for gpu in &host().gpus {
        let info = gpu.lock().unwrap_or_else(|e| e.into_inner()).info.clone();
        if !info.has_graphics {
            continue;
        }
        for case in [WaveCase::ReadLane, WaveCase::First, WaveCase::Ballot, WaveCase::Reduce] {
            let mut a = Asm::new();
            a.code.extend(wave_body(case, 4));
            position(&mut a);
            let container = super::container::vs_container(&a.finish(), false);
            let name = format!("vs_wave64_{case:?}");
            let can_pin = info.required_subgroup_size_stages.contains(vk::ShaderStageFlags::VERTEX);
            match translate_validated(&name, &container, &info) {
                Err(e) if matches!(case, WaveCase::ReadLane | WaveCase::Reduce) && info.max_subgroup_size < 64 && e.contains("wave64 shader requires 64-lane subgroups on wave32 host") => {}
                Err(e) if matches!(case, WaveCase::ReadLane | WaveCase::Reduce) && !can_pin && e.contains("lane-indexed VS on a device that cannot pin its subgroup size") => {}
                Err(e) => failures.push(format!("{} {name}: {e}", info.label())),
                Ok(s) => {
                    eprintln!("{} {name} requires {:?}", info.label(), s.required_subgroup_size);
                    if let Some(n) = s.required_subgroup_size {
                        if !can_pin || !(info.min_subgroup_size..=info.max_subgroup_size).contains(&n) {
                            failures.push(format!("{} {name} requires {n}, max={} pinnable={can_pin}", info.label(), info.max_subgroup_size));
                        }
                    }
                }
            }
        }
        infos.push(info);
    }
    assert!(!infos.is_empty());
    assert_dual_gpu_if_required(&infos.iter().collect::<Vec<_>>(), "vs_wave64_contracts");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const VS_VERTICES: u32 = 64;
const VS_RANK_BASE: usize = VS_VERTICES as usize * 32;
const VS_RANK_WORDS: std::ops::Range<usize> = VS_RANK_BASE / 4..VS_RANK_BASE / 4 + 2 * VS_VERTICES as usize;
const VS_INPUT: usize = 4096;

fn vertex_draw(case: Option<WaveCase>) {
    let name = format!("vs_wave64_draw_{case:?}");
    let mut a = Asm::new();
    a.push(vop1(V_READFIRSTLANE_B32, 22, v(0)));
    a.push(vop1(V_MOV_B32, 26, 22));
    a.push2(vop3(V3_MBCNT_LO, 27, neg(1), int(0), 0));
    a.push2(vop3(V3_MBCNT_HI, 27, neg(1), v(27), 0));
    if let Some(case) = case {
        // A line's endpoints may run in either order, so key the wave records by physical rank within each half.
        a.push(vop1(V_MOV_B32, 28, v(0)));
        a.push(vop2(V_AND_B32, 0, int(32), 0));
        a.push(vop2(V_OR_B32, 0, v(27), 0));
        a.code.extend(wave_body(case, 4));
        a.push(vop1(V_MOV_B32, 0, v(28)));
    }
    const OUTPUT: usize = VS_INPUT + 16 * VS_VERTICES as usize;
    uav_view(&mut a, 4, 16, (OUTPUT + 16 * VS_VERTICES as usize) as u32);
    a.push(vop2(V_LSHLREV_B32, 10, int(4), 0));
    a.lit(vop2(V_ADD_NC_U32, 10, LITERAL, 10), VS_INPUT as u32);
    a.push2(mubuf(0x0e, 12, 10, 16, int(0), 0, true, false)).wait();
    a.push(vop1(V_MOV_B32, 8, int(0)));
    a.push(vop1(V_MOV_B32, 9, INLINE_ONE_F));
    a.push(vop2(V_XOR_B32, 14, v(0), 14));
    a.push(vop2(V_LSHLREV_B32, 11, int(3), 0));
    a.push2(mubuf(0x1d, 26, 11, 16, int(0), VS_RANK_BASE as u32, true, false));
    let mut reference = Asm::new();
    reference.code.extend_from_slice(&a.code);
    reference.push(vop2(V_LSHLREV_B32, 11, int(4), 0));
    reference.lit(vop2(V_ADD_NC_U32, 11, LITERAL, 11), OUTPUT as u32);
    reference.push2(mubuf(BUFFER_STORE_DWORDX4, 12, 11, 16, int(0), 0, true, false));
    a.push2(exp(EXP_POS0, [12, 13, 8, 9], 0xf, true, false));
    a.push2(exp(EXP_PARAM0, [12, 13, 14, 15], 0xf, false, false));
    let container = super::container::vs_container(&a.finish(), true);
    let fs = super::gpu_gfx::flat_frag_spv(false);
    spirv_val(&fs).unwrap();
    let mut memory = vec![0xcd; VS_INPUT];
    for vertex in 0..VS_VERTICES {
        let pos = ((vertex / 2 + vertex % 2) as f32 / 16. - 1.).to_bits();
        let attr = [pos, 0, super::kernels::val(vertex), 0xa55a_0000 | vertex];
        memory.extend(attr.into_iter().flat_map(u32::to_le_bytes));
    }
    let reference = reference.finish();
    run_on_gpus(&name, false, |gpu| {
        let shader = translate_validated(&name, &container, &gpu.info)?;
        let job = PixelJob {
            vs_spirv: shader.spirv_bytes(), ps_spirv: &fs, ps_required_subgroup_size: None, width: 32, height: 1, user: [0; 4],
            memory: &memory, root_bindings: shader.root_bindings.len(), clear: CLEARED, plan: shader.push_plan.as_ref().map(|plan| (plan, gpu.info.k_high())),
        };
        let out = gpu.run_vertices(&job, VS_VERTICES, vk::PrimitiveTopology::LINE_LIST, shader.required_subgroup_size)?;
        let mut failures = Vec::new();
        let got = words(&out.memory);
        let width = gpu.info.host_wave() as usize;
        assert!(matches!(width, 32 | 64));
        let mut expected = memory.clone();
        expected.resize(OUTPUT + VS_VERTICES as usize * 16, 0xcd);
        let base = super::oracle::FAKE_BASE;
        let launch = super::ref_eval::Launch { threads: width as u32, user_sgprs: vec![0, 0, 0, 0, base as u32, (base >> 32) as u32], lds_bytes: 0, base };
        for (group, records) in got[VS_RANK_WORDS].chunks_exact(2 * width).enumerate() {
            let leader = records[0] as usize;
            let mut ranks = 0u64;
            for pair in records.chunks_exact(2) {
                if pair[0] as usize != leader || pair[1] as usize >= width {
                    failures.push(format!("group={group} invalid leader/rank {pair:?}"));
                } else {
                    ranks |= 1 << pair[1];
                }
            }
            if ranks.count_ones() as usize != width || leader / width != group || records[2 * (leader % width) + 1] != 0 {
                failures.push(format!("group={group} leader={leader} ranks={ranks:#018x}"));
            }
            // An unpinned VS starts a fresh EXEC mask for each group, but vertex IDs span the draw.
            let mut code = vec![vop2(V_ADD_NC_U32, 0, int((group * width) as u32), 0)];
            code.extend_from_slice(&reference);
            super::ref_eval::run(&code, &launch, &mut expected).unwrap();
        }
        let pixels = words(&expected.split_off(OUTPUT));
        assert_eq!(out.pixels.len() * 8, pixels.len());
        for (x, pixel) in out.pixels.iter().enumerate() {
            let want = &pixels[x * 8..x * 8 + 4];
            if pixel != want {
                failures.push(format!("pixel {x} got {pixel:x?} want {want:x?}"));
            }
        }
        let want = words(&expected);
        assert_eq!(got.len(), want.len());
        for field in 0..8 {
            if let Some(i) = (field..want.len()).step_by(8).find(|&i| !VS_RANK_WORDS.contains(&i) && got[i] != want[i]) {
                failures.push(format!("vertex={} field={field} got={:#010x} want={:#010x}", i / 8, got[i], want[i]));
            }
        }
        Ok(StageRun::ran(shown(failures)))
    });
}

#[test]
fn oracle_vs_wave64_vertex_exports() {
    vertex_draw(None);
}

#[test]
fn oracle_vs_wave64_upper_first() {
    vertex_draw(Some(WaveCase::First));
}

#[test]
fn oracle_vs_wave64_ballot_holes() {
    vertex_draw(Some(WaveCase::Ballot));
}
