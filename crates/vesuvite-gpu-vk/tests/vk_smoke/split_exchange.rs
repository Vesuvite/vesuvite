//! F433: a guest Wave64 split into two full Wave32 subgroups that meet through workgroup scratch (`SplitExchange`).
use super::*;

use crate::subgroups::{
    Asm, EXEC_LO, Expect, LITERAL, OP_WAITCNT, Path, STRIDE, V_ADDR, V_DATA, V_LANE, V_VAL, VCC_LO, assert_decodes_to, assert_matches,
    cpu_w32_options, ds_head, imm, run_on_gpu, run_on_gpu_seeded, sop1, sop2, sopp, translate_at, val, vgpr, vop1, vop2, vopc,
};

const HASH_BASE: u64 = 0xA433_0000;
const OP_CBRANCH_EXECNZ: u32 = 9;
const V_KEY: u32 = 10;
const V_ITER: u32 = 11;
const V_PERM: u32 = 13;
const S_FIRST: u32 = 42;
const S_SAVED: u32 = 40;
const S_HIT: u32 = 44;
const S_ROUND: u32 = 46;
const BPERMUTE_SHIFT: u32 = 37;

/// Waterfall key of guest lane `lane`: first seen at lanes 0, 16, 32, 48, so each half alone would order the rounds differently.
const fn key(lane: u32) -> u32 {
    ((lane >> 4) + 1) & 3
}

/// Waterfall `do { k = readfirstlane(key); round++; iter = round where key == k } while (exec)`, then `ds_bpermute` by `lane + 37`.
fn waterfall_program() -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    a.push(vop2(0x16, V_KEY, V_LANE, imm(4)));
    a.push(vop2(0x25, V_KEY, V_KEY, imm(1)));
    a.push(vop2(0x1b, V_KEY, V_KEY, imm(3)));
    a.push(vop1(1, V_ITER, imm(0)));
    a.push(sop1(3, S_ROUND, imm(0)));
    a.push(sop1(4, S_SAVED, EXEC_LO));
    let head = a.code.len();
    a.push(vop1(2, S_FIRST, vgpr(V_KEY)));
    a.push(sop2(0, S_ROUND, imm(1), S_ROUND));
    a.push(vopc(0xc2, V_KEY, S_FIRST));
    a.push(sop1(0x24, S_HIT, VCC_LO));
    a.push(vop1(1, V_ITER, S_ROUND));
    a.push(sop2(0x13, EXEC_LO, EXEC_LO, S_HIT));
    let back = head as i64 - (a.code.len() as i64 + 1);
    a.push(sopp(OP_CBRANCH_EXECNZ, back as u16 as u32));
    a.push(sop1(4, EXEC_LO, S_SAVED));
    a.store(V_ITER);
    a.push(vop2(0x25, 12, V_LANE, imm(BPERMUTE_SHIFT)));
    a.push(vop2(0x1a, 12, 12, imm(2)));
    a.push(ds_head(0xb3));
    a.push((V_PERM << 24) | (V_VAL << 8) | 12);
    a.push(sopp(OP_WAITCNT, 0xc07f));
    a.store(V_PERM);
    a.finish()
}

fn waterfall_expect(threads: u32) -> Expect {
    let mut rounds = [0u32; 4];
    let mut next = 0;
    for lane in 0..64 {
        if rounds[key(lane) as usize] == 0 {
            next += 1;
            rounds[key(lane) as usize] = next;
        }
    }
    let mut x = Expect::default();
    x.slot("waterfall_round", threads, |t| Some(rounds[key(t % 64) as usize]));
    x.slot("bpermute_own_half", threads, |t| {
        let me = t % 64;
        Some(val(t / 64 * 64 + ((me & 32) | ((me + BPERMUTE_SHIFT) & 31))))
    });
    x
}

/// Each lane reads the other half's fresh LDS dword without `s_barrier`: disjoint lanes, so the split only fences the halves.
fn lds_order_program() -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    a.push(ds_head(0x0d));
    a.push((V_VAL << 8) | V_ADDR);
    a.push(sopp(OP_WAITCNT, 0xc07f));
    a.push(vop2(0x1d, 5, V_ADDR, LITERAL));
    a.push(128);
    a.push(ds_head(0x36));
    a.push((V_DATA << 24) | 5);
    a.push(sopp(OP_WAITCNT, 0xc07f));
    a.store(V_DATA);
    a.finish()
}

fn lds_order_expect(threads: u32) -> Expect {
    let mut x = Expect::default();
    x.slot("other_half_lds", threads, |t| Some(val(t ^ 32)));
    x
}

/// Every lane of a wave stores its lane id to one LDS dword (lane 63 lands last), then reads it back.
fn lds_last_lane_program() -> (Vec<u32>, usize) {
    let mut a = Asm::new();
    a.push(vop2(0x16, 6, 0, imm(6)));
    a.push(vop2(0x1a, 6, 6, imm(8)));
    a.push(ds_head(0x0d));
    a.push((V_LANE << 8) | 6);
    a.push(sopp(OP_WAITCNT, 0xc07f));
    a.push(ds_head(0x36));
    a.push((8 << 24) | 6);
    a.push(sopp(OP_WAITCNT, 0xc07f));
    a.store(8);
    a.finish()
}

/// Translate for a 32-wide host on the default Wave32 path and validate SPIR-V.
fn translate_split(code: &[u32], threads: u32, lds: bool, options: vesuvite_shader::emit_spirv::SpirvOptions, label: &str) -> vesuvite_shader::emit_spirv::SpirvShader {
    translate_at(code, threads, lds, Path::Exchange, 32, options, label)
}

type Program = (&'static str, (Vec<u32>, usize), bool, fn(u32) -> Expect, &'static [u32]);

/// Each program with the guest wave counts it splits at (Wave 7A RendezvousLoop unlocks multi-wave waterfalls).
fn programs() -> [Program; 2] {
    [
        ("waterfall_bpermute", waterfall_program(), false, waterfall_expect, &[1, 2]),
        ("lds_order", lds_order_program(), true, lds_order_expect, &[1, 2]),
    ]
}

#[test]
fn split_exchange_programs_decode_and_validate_wave32() {
    let (code, _) = waterfall_program();
    assert_decodes_to(&code, &["v_readfirstlane_b32", "s_and_saveexec_b64", "s_xor_b64", "s_cbranch_execnz", "ds_bpermute_b32"]);
    let (code, _) = lds_order_program();
    assert_decodes_to(&code, &["ds_write_b32", "ds_read_b32", "v_xor_b32"]);
    for (name, (code, slots), lds, expect, waves) in programs() {
        assert_eq!(slots, expect(64).slots.len(), "{name}");
        for &w in waves {
            let threads = w * 64;
            translate_split(&code, threads, lds, cpu_w32_options(), &format!("{name} threads {threads}"));
        }
    }
}

fn lds_last_lane_expect(threads: u32) -> Expect {
    let mut x = Expect::default();
    x.slot("lds_last_lane", threads, |_| Some(63));
    x
}

fn translate_last_lane_split(code: &[u32], threads: u32, options: vesuvite_shader::emit_spirv::SpirvOptions) -> vesuvite_shader::emit_spirv::SpirvShader {
    translate_at(code, threads, true, Path::Exchange, 32, options, &format!("lds_last_lane split threads {threads}"))
}

fn translate_last_lane_pairs(code: &[u32], threads: u32, options: vesuvite_shader::emit_spirv::SpirvOptions) -> vesuvite_shader::emit_spirv::SpirvShader {
    translate_at(code, threads, true, Path::Pairs, 32, options, &format!("lds_last_lane pairs threads {threads}"))
}

#[test]
fn split_exchange_same_address_lds_decodes_validates_and_enforces_f510() {
    let (code, _) = lds_last_lane_program();
    assert_decodes_to(&code, &["v_lshrrev_b32", "v_lshlrev_b32", "ds_write_b32", "ds_read_b32"]);
    for threads in [64, 128] {
        translate_last_lane_split(&code, threads, cpu_w32_options());
        translate_last_lane_pairs(&code, threads, cpu_w32_options());
    }
    let no_reconvergence = vesuvite_shader::emit_spirv::SpirvOptions { maximal_reconvergence: false, quad_control: false, ..cpu_w32_options() };
    let c = crate::subgroups::container(&crate::subgroups::fssm(&code, 64, true));
    let refused = {
        let _wave = crate::HostMaxWave::set(32);
        crate::selector::translate(&c, records::options(no_reconvergence), 32)
            .err()
            .expect("the elected-store waterfall needs maximal reconvergence on both Wave32 routes")
    };
    assert!(refused.contains("split halves cannot keep lane order within one LDS access"), "F510: {refused}");
}

/// Lane 63 of every guest wave (guest lanes 63 and 127) lands last on its wave's shared LDS dword on both Wave32 routes.
#[test]
fn vk_same_address_lds_store_keeps_the_last_guest_lane_on_both_routes() {
    let Some(backend) = gated::wave32_backend() else { return };
    let options = crate::device_spirv_options(backend, 32);
    let (code, slots) = lds_last_lane_program();
    for (k, threads) in [64u32, 128].into_iter().enumerate() {
        let want = lds_last_lane_expect(threads);
        assert_eq!(slots, want.slots.len());
        let routes = [("split", translate_last_lane_split(&code, threads, options)), ("pairs", translate_last_lane_pairs(&code, threads, options))];
        for (route, (name, shader)) in routes.iter().enumerate() {
            for run in 0..4u64 {
                let hash = HASH_BASE + 0x100 + k as u64 * 0x10 + route as u64 * 0x8 + run;
                let got = run_on_gpu(backend, shader, hash, want.slots.len() * STRIDE);
                assert_matches(&got, &want, &format!("lds_last_lane {name} threads {threads} run {run}"));
            }
        }
    }
}

/// F509/F511: a host without full subgroups, or whose shared memory cannot hold the guest LDS plus scratch, never splits.
#[test]
fn split_exchange_needs_device_full_subgroups_and_shared_memory() {
    use vesuvite_shader::ComputeLimits;
    let (code, _) = waterfall_program();
    let c = crate::subgroups::container(&crate::subgroups::fssm(&code, 64, false));
    for (compute, split) in [
        (cpu_w32_options().compute, true),
        (ComputeLimits { full_subgroups: false, ..cpu_w32_options().compute }, false),
        (ComputeLimits::UNKNOWN, false),
    ] {
        let options = vesuvite_shader::emit_spirv::SpirvOptions { compute, ..cpu_w32_options() };
        let form = {
            let _wave = crate::HostMaxWave::set(32);
            crate::selector::translate(&c, records::options(options), 32).expect("waterfall translation").translated.form
        };
        assert_eq!(form.wave_wide, split, "{compute:?}: {form:?}");
    }
}

#[test]
fn vk_split_exchange_matches_wave64_reference() {
    let Some(backend) = gated::wave32_backend() else { return };
    for (program, (name, (code, _), lds, expect, waves)) in programs().into_iter().enumerate() {
        for &w in waves {
            let threads = w * 64;
            let label = format!("{name} threads {threads}");
            let shader = translate_split(&code, threads, lds, crate::device_spirv_options(backend, 32), &label);
            let want = expect(threads);
            let hash = HASH_BASE + program as u64 * 0x10 + u64::from(w);
            let got = run_on_gpu(backend, &shader, hash, want.slots.len() * STRIDE);
            assert_matches(&got, &want, &label);
        }
    }
}

fn device_stage_options(backend: &VulkanBackend, wave: u32) -> vesuvite_shader::emit_spirv::SpirvOptions {
    let caps = backend.capabilities();
    let mut opts = crate::device_spirv_options(backend, wave);
    opts.compute = vesuvite_shader::ComputeLimits::stage_limits(
        caps.compute_full_subgroups,
        caps.max_compute_shared_memory_size,
        caps.max_compute_work_group_size[0],
        caps.max_compute_work_group_invocations,
        caps.mesh_full_subgroups,
        caps.max_mesh_shared_memory_size,
        caps.max_mesh_work_group_size[0],
        caps.max_mesh_work_group_invocations,
    );
    opts
}

fn cpu_w32_stage_options() -> vesuvite_shader::emit_spirv::SpirvOptions {
    let mut opts = cpu_w32_options();
    opts.compute = vesuvite_shader::ComputeLimits::stage_limits(true, 48 * 1024, 1024, 1024, true, 28 * 1024, 128, 128);
    opts
}

fn put32_le(v: &mut [u8], at: usize, x: u32) {
    v[at..at + 4].copy_from_slice(&x.to_le_bytes());
}

fn put64_le(v: &mut [u8], at: usize, x: u64) {
    v[at..at + 8].copy_from_slice(&x.to_le_bytes());
}

fn fssm_2d(code: &[u32], dims: [u32; 3], lds: bool) -> Vec<u8> {
    let mut fssm = crate::subgroups::fssm(code, dims[0], lds);
    // Patch FSSM payload (starts at byte 16 after 16-byte header): rsrc2 |= tidig_comp_cnt(1) and threads = dims.
    const PAYLOAD: usize = 16;
    const STAGE: usize = PAYLOAD + 0x80 + 0x54;
    let rsrc2 = u32::from_le_bytes(fssm[STAGE + 0x24..STAGE + 0x28].try_into().unwrap()) | (1 << 11);
    put32_le(&mut fssm, STAGE + 0x24, rsrc2);
    for (i, &d) in dims.iter().enumerate() {
        put32_le(&mut fssm, STAGE + 0x28 + 4 * i, d);
    }
    fssm
}

/// Flattened 2D `[8, dy, 1]` compute shader: `flat = v0 + (v1 << 3)`, cross-half LDS + `readfirstlane(flat * 61 + 37)`.
fn compute_2d_program() -> (Vec<u32>, usize) {
    const FLAT: u32 = 20;
    const FLAT_ADDR: u32 = 21;
    const OTHER_ADDR: u32 = 22;
    const S_FIRST_2D: u32 = 42;
    const V_FIRST_2D: u32 = 23;
    let mut code = records::OUT_VIEW.to_vec();
    // `flat = v0 + (v1 << 3)` (dx == 8).
    code.push(vop2(0x1a, FLAT, 1, imm(3)));
    code.push(vop2(0x25, FLAT, FLAT, vgpr(0)));
    // `v_val = flat * 61 + 37` (same formula as `val(flat)`).
    code.push((0x35 << 26) | (0x143 << 16) | V_VAL);
    code.push(vgpr(FLAT) | (imm(61) << 9) | (imm(37) << 18));
    // `flat_addr = flat << 2`; write `v_val` to LDS, read `(flat ^ 32) << 2`.
    code.push(vop2(0x1a, FLAT_ADDR, FLAT, imm(2)));
    code.push(ds_head(0x0d));
    code.push((V_VAL << 8) | FLAT_ADDR);
    code.push(sopp(OP_WAITCNT, 0xc07f));
    code.push(vop2(0x1d, OTHER_ADDR, FLAT_ADDR, LITERAL));
    code.push(128);
    code.push(ds_head(0x36));
    code.push((V_DATA << 24) | OTHER_ADDR);
    code.push(sopp(OP_WAITCNT, 0xc07f));
    // `v_first = readfirstlane(v_val)`.
    code.push(vop1(2, S_FIRST_2D, vgpr(V_VAL)));
    code.push(vop1(1, V_FIRST_2D, S_FIRST_2D));
    // Store slot 0 (`v_data`) at `flat * 4` and slot 1 (`v_first`) at `(STRIDE + flat) * 4` in the result buffer.
    let emit_store = |code: &mut Vec<u32>, reg: u32, slot: u32| {
        const V_OFF: u32 = 15;
        code.push(vop2(0x25, V_OFF, FLAT, LITERAL));
        code.push(slot * STRIDE as u32);
        code.push(vop2(0x1a, V_OFF, V_OFF, imm(2)));
        code.extend(records::out_access(records::STORE_1, reg, V_OFF));
    };
    emit_store(&mut code, V_DATA, 0);
    emit_store(&mut code, V_FIRST_2D, 1);
    code.push(sopp(1, 0));
    (code, 2)
}

fn compute_2d_expect(dims: [u32; 3]) -> Expect {
    let threads = dims[0] * dims[1] * dims[2];
    let mut x = Expect::default();
    x.slot("other_half_lds_2d", threads, |t| Some(val(t ^ 32)));
    x.slot("readfirst_2d", threads, |t| Some(val((t / 64) * 64)));
    x
}

/// Multi-wave `size=128` divergent `If` with 3 sequential ping-pong visits in `yes` (wave 0) and a cross-half `readlane` in `no` (wave 1).
fn divergent_ping_pong_program() -> (Vec<u32>, usize) {
    const S_W: u32 = 40;
    const S_A: u32 = 41;
    const S_B: u32 = 42;
    const S_C: u32 = 43;
    const S_NO: u32 = 44;
    const V_TMP: u32 = 16;
    const V_RES: u32 = 17;
    const OP_CBRANCH_SCC0: u32 = 4;
    const OP_BRANCH: u32 = 2;
    let mut a = Asm::new();
    // `s_w = readfirstlane(v_wave)` -> `s_cmp_eq_u32 s_w, 0` (SOPK/SOPC op 0: `0xbf00_0000 | (src1 << 8) | src0`).
    a.push(vop1(2, S_W, vgpr(24)));
    a.push(0xbf00_0000 | (imm(0) << 8) | S_W);
    let br_no_at = a.code.len();
    a.push(0);
    // `yes` arm (wave 0): 3 sequential cross-half `v_readfirstlane_b32` ping-pong visits chaining through `V_TMP`.
    a.push(vop1(2, S_A, vgpr(V_VAL)));
    a.push(vop2(0x25, V_TMP, V_VAL, S_A));
    a.push(vop1(2, S_B, vgpr(V_TMP)));
    a.push(vop2(0x25, V_TMP, V_LANE, S_B));
    a.push(vop1(2, S_C, vgpr(V_TMP)));
    a.push(vop2(0x25, V_RES, V_LANE, S_C));
    let br_merge_at = a.code.len();
    a.push(0);
    let no_pc = a.code.len();
    // `no` arm (wave 1): cross-half `v_readlane_b32(V_VAL, 45)` + `V_LANE`.
    a.push((0x35 << 26) | (0x360 << 16) | S_NO);
    a.push(vgpr(V_VAL) | (imm(45) << 9));
    a.push(vop2(0x25, V_RES, V_LANE, S_NO));
    let merge_pc = a.code.len();
    a.code[br_no_at] = sopp(OP_CBRANCH_SCC0, (no_pc as i64 - br_no_at as i64 - 1) as u16 as u32);
    a.code[br_merge_at] = sopp(OP_BRANCH, (merge_pc as i64 - br_merge_at as i64 - 1) as u16 as u32);
    a.store(V_RES);
    a.finish()
}

fn divergent_ping_pong_expect() -> Expect {
    let mut x = Expect::default();
    let s_a = val(0);
    let s_b = val(0).wrapping_add(s_a);
    let s_c = s_b;
    let s_no = val(64 + 45);
    x.slot("divergent_ping_pong", 128, move |t| {
        let lane = t % 64;
        if t < 64 {
            Some(lane.wrapping_add(s_c))
        } else {
            Some(lane.wrapping_add(s_no))
        }
    });
    x
}

/// 128-thread `HwStage::Ms` RDNA2 shader: `GsAllocReq(3 verts, 1 prim)` + cross-half `readlane(35)` color + fullscreen triangle.
fn mesh_split_128_code() -> Vec<u32> {
    const M0: u32 = 124;
    const S_RED: u32 = 40;
    const OP_SENDMSG: u32 = 16;
    const OP_BARRIER: u32 = 10;
    const GS_ALLOC_REQ: u32 = 0x09;
    let exp = |target: u32, vsrc: [u32; 4], en: u32, done: bool| -> [u32; 2] {
        [
            0xf800_0000 | ((done as u32) << 11) | (target << 4) | (en & 0xf),
            vsrc[0] | (vsrc[1] << 8) | (vsrc[2] << 16) | (vsrc[3] << 24),
        ]
    };
    let mut code = Vec::new();
    // Allocate 3 vertices and 1 primitive (`0x1003` = `(1 << 12) | 3`).
    code.push(sop1(3, M0, LITERAL));
    code.push(0x1003);
    code.push(sopp(OP_SENDMSG, GS_ALLOC_REQ));
    code.push(sopp(OP_BARRIER, 0));
    // Compute wave lane index 0..63 into v0 via mbcnt (merged-stage MS does not pre-populate v0).
    code.extend_from_slice(&[0xd400_0000 | (0x365 << 16), 193 | (imm(0) << 9)]);
    code.extend_from_slice(&[0xd400_0000 | (0x366 << 16), 193 | (vgpr(0) << 9)]);
    // Lane 35 holds `1.0f`, other lanes hold `0.0f`; `s_red = readlane(v2, 35)` crosses halves.
    code.push(vopc(0xc2, 0, imm(35)));
    code.push(vop1(1, 2, LITERAL));
    code.push(1.0f32.to_bits());
    code.push(vop2(1, 2, 2, imm(0)));
    code.push((0x35 << 26) | (0x360 << 16) | S_RED);
    code.push(vgpr(2) | (imm(35) << 9));
    // Fullscreen triangle positions in v[4..8]: lane 0 `(-1,-1)`, lane 1 `(3,-1)`, lane 2 `(-1,3)`, z=0.5, w=1.0.
    code.push(vop1(1, 4, LITERAL));
    code.push((-1.0f32).to_bits());
    code.push(vop1(1, 5, LITERAL));
    code.push((-1.0f32).to_bits());
    code.push(vop1(1, 6, LITERAL));
    code.push(0.5f32.to_bits());
    code.push(vop1(1, 7, LITERAL));
    code.push(1.0f32.to_bits());
    code.push(vopc(0xc2, 0, imm(1)));
    code.push(vop1(1, 14, LITERAL));
    code.push(3.0f32.to_bits());
    code.push(vop2(1, 4, 14, vgpr(4)));
    code.push(vopc(0xc2, 0, imm(2)));
    code.push(vop2(1, 5, 14, vgpr(5)));
    // Color in v[8..12]: `(s_red = 1.0, 0.0, 0.5, 1.0)`.
    code.push(vop1(1, 8, S_RED));
    code.push(vop1(1, 9, imm(0)));
    code.push(vop1(1, 10, LITERAL));
    code.push(0.5f32.to_bits());
    code.push(vop1(1, 11, LITERAL));
    code.push(1.0f32.to_bits());
    // Primitive corners `(0, 1, 2)` packed as `0 | (1 << 10) | (2 << 20) = 0x0020_0400`.
    code.push(vop1(1, 12, LITERAL));
    code.push(0x0020_0400);
    code.extend_from_slice(&exp(12, [4, 5, 6, 7], 15, false));
    code.extend_from_slice(&exp(32, [8, 9, 10, 11], 15, false));
    code.extend_from_slice(&exp(20, [12, 0, 0, 0], 1, true));
    code.push(sopp(1, 0));
    code
}

fn fssm_mesh_128(code: &[u32]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const REC: usize = 0x80;
    const STAGE: usize = REC + 0x54;
    const STAGE_SIZE: usize = 0x45c;
    const CODE_AT: usize = STAGE + STAGE_SIZE;
    let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut p = vec![0u8; CODE_AT + code_bytes.len()];
    put64_le(&mut p, 0, 6);
    for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x60] {
        put64_le(&mut p, off, ABSENT);
    }
    put64_le(&mut p, 0x48, REC as u64);
    put64_le(&mut p, REC, CODE_AT as u64);
    put64_le(&mut p, REC + 0x08, code_bytes.len() as u64);
    put32_le(&mut p, REC + 0x14, 0);
    put32_le(&mut p, REC + 0x50, 32 | (64 << 20));
    // Stage data: 1 generic PARAM0 export (`row 0, param 0` -> `Location 0`), `threads = 128`, `max_verts = 3`, `max_prims = 1`, `topo = 2`.
    let data = &mut p[STAGE..STAGE + STAGE_SIZE];
    data[0xc8..0xce].copy_from_slice(&[6, 0, 0, 0, 0, 0]);
    put32_le(data, 0x188, 1);
    data[0x448..0x44a].copy_from_slice(&128u16.to_le_bytes());
    data[0x44a..0x450].copy_from_slice(&[3, 0, 1, 0, 0, 2]);
    p[CODE_AT..].copy_from_slice(&code_bytes);
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(p.len() as u64).to_le_bytes());
    out.extend_from_slice(&p);
    out
}

fn translate_split_strict(
    container_bytes: &[u8],
    options: vesuvite_shader::emit_spirv::SpirvOptions,
    label: &str,
) -> vesuvite_shader::emit_spirv::SpirvShader {
    let shader = {
        let _wave = crate::HostMaxWave::set(32);
        crate::selector::translate(container_bytes, records::options(options), 32)
            .unwrap_or_else(|e| panic!("{label}: translation failed: {e}"))
            .translated
            .shader
    };
    assert_eq!(shader.required_subgroup_size, Some(32), "{label}: pinned Wave32");
    validate_spirv_bytes(shader.spirv_bytes(), label);
    shader
}

#[test]
fn split_exchange_w6c_cpu_2d_divergent_and_mesh_decode_and_validate() {
    let opts = cpu_w32_stage_options();
    let (code_2d, slots_2d) = compute_2d_program();
    assert_decodes_to(&code_2d, &["ds_write_b32", "ds_read_b32", "v_readfirstlane_b32"]);
    for dims in [[8, 8, 1], [8, 16, 1]] {
        assert_eq!(slots_2d, compute_2d_expect(dims).slots.len());
        let c = crate::subgroups::container(&fssm_2d(&code_2d, dims, true));
        translate_split_strict(&c, opts, &format!("compute_2d {dims:?}"));
    }
    let (code_div, slots_div) = divergent_ping_pong_program();
    assert_decodes_to(&code_div, &["v_readfirstlane_b32", "s_cbranch_scc0", "v_readlane_b32"]);
    assert_eq!(slots_div, divergent_ping_pong_expect().slots.len());
    let c_div = crate::subgroups::container(&crate::subgroups::fssm(&code_div, 128, false));
    translate_split_strict(&c_div, opts, "divergent_ping_pong 128");
    let code_ms = mesh_split_128_code();
    assert_decodes_to(&code_ms, &["s_sendmsg", "v_readlane_b32", "exp"]);
    let c_ms = crate::subgroups::container(&fssm_mesh_128(&code_ms));
    translate_split_strict(&c_ms, opts, "mesh_ext_128");
}

#[test]
fn vk_split_exchange_flattened_2d_compute_matches_reference() {
    let Some(backend) = gated::wave32_backend() else { return };
    let opts = device_stage_options(backend, 32);
    let (code, _) = compute_2d_program();
    for (idx, dims) in [[8, 8, 1], [8, 16, 1]].into_iter().enumerate() {
        let label = format!("vk_split_2d {dims:?}");
        let c = crate::subgroups::container(&fssm_2d(&code, dims, true));
        let shader = translate_split_strict(&c, opts, &label);
        let want = compute_2d_expect(dims);
        let got = run_on_gpu(backend, &shader, HASH_BASE + 0x200 + idx as u64, want.slots.len() * STRIDE);
        assert_matches(&got, &want, &label);
    }
}

#[test]
fn vk_split_exchange_divergent_multi_wave_ping_pong_matches_reference() {
    let Some(backend) = gated::wave32_backend() else { return };
    let opts = device_stage_options(backend, 32);
    let (code, _) = divergent_ping_pong_program();
    let c = crate::subgroups::container(&crate::subgroups::fssm(&code, 128, false));
    let shader = translate_split_strict(&c, opts, "vk_divergent_ping_pong 128");
    let want = divergent_ping_pong_expect();
    let got = run_on_gpu(backend, &shader, HASH_BASE + 0x210, want.slots.len() * STRIDE);
    assert_matches(&got, &want, "vk_divergent_ping_pong 128");
}

// Flat color passthrough fragment SPIR-V (location 0 vec4 -> location 0 vec4).
const MESH_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000b,
    0x0000000e, 0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b,
    0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003d, 0x00000007, 0x0000000c, 0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd,
    0x00010038,
];

#[test]
fn vk_split_exchange_mesh_ext_128_matches_reference() {
    let Some(backend) = gated::wave32_backend() else { return };
    let caps = backend.capabilities();
    assert!(caps.mesh_shaders && caps.mesh_full_subgroups, "Wave32 GPU must support MeshEXT full subgroups");
    let opts = device_stage_options(backend, 32);
    let c_ms = crate::subgroups::container(&fssm_mesh_128(&mesh_split_128_code()));
    let ms = translate_split_strict(&c_ms, opts, "vk_mesh_ext_128");
    let frag_bytes: Vec<u8> = MESH_FRAG_SPV.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let pso = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: None,
            ms: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Mesh, Arc::from(ms.spirv_bytes()), HASH_BASE + 0x220, ms.required_subgroup_size)),
            ps: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, Arc::from(frag_bytes.as_slice()), HASH_BASE + 0x221, None)),
            gs: None,
            stage0_schema: records::schema(),
            ps_schema: records::schema(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: HASH_BASE + 0x222,
        })
        .expect("create SplitExchange MeshEXT pipeline failed");
    const DIM: u32 = 16;
    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(DIM),
        height: DIM,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let rt = backend
        .create_image(MemoryPool::Textures, &rt_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create RT failed");
    let mut fp = [PlacedSubresourceFootprint::default(); 1];
    let rb_bytes = backend.copyable_footprints(&rt_desc, 0, 1, 0, &mut fp);
    let rb = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, rb_bytes, false, false).expect("readback buffer");
    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("cmd list");
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image: rt,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        }],
        &[],
    );
    backend.cmd_clear_rtv(cmd, rt, &rtv, [0.0, 1.0, 0.0, 1.0], &[]);
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], None);
    let push = records::plan_words(&[&ms], backend.host_block(), &[], &[]);
    records::bind_graphics(backend, cmd, pso, &push);
    backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: DIM as f32, height: DIM as f32, min_depth: 0.0, max_depth: 1.0 }]);
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: DIM as i32, bottom: DIM as i32 }]);
    backend.cmd_dispatch_mesh(cmd, 1, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image: rt,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: rb, footprint: fp[0] },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: rt, subresource: 0 },
        None,
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let mapped = backend.buffer_mapped_ptr(rb).expect("mapped");
    let raw = unsafe { std::slice::from_raw_parts(mapped, rb_bytes as usize) };
    let pitch = fp[0].footprint.row_pitch as usize;
    for y in 0..DIM as usize {
        for x in 0..DIM as usize {
            let off = y * pitch + x * 4;
            let px = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
            assert!(
                px[0] == 255 && px[1] == 0 && (127..=128).contains(&px[2]) && px[3] == 255,
                "MeshEXT SplitExchange pixel ({x},{y}) = {px:?}, expected [255, 0, 127..=128, 255]"
            );
        }
    }
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(rb);
    backend.destroy_image(rt);
    backend.destroy_pipeline(pso);
}

#[test]
fn vk_wide_leader_broadcast_preserves_ordered_components() {
    let Some(backend) = gated::wave32_backend() else { return };
    let mut a = Asm::new();
    a.skip_slot(); // keep words 0..6 untouched as the seeded input payload
    a.push(vop1(1, 22, imm(0)));                   // v_mov_b32 v22, 0
    a.push(vop1(1, 23, imm(16)));                  // v_mov_b32 v23, 16
    a.push2(records::out_access(records::LOAD_4, 24, 22)); // buffer_load_dwordx4 v[24:27], v22
    a.push2(records::out_access(records::LOAD_2, 28, 23)); // buffer_load_dwordx2 v[28:29], v23
    a.push(sopp(0x0c, 0x0f70));                    // s_waitcnt vmcnt(0)
    a.push(vopc(0xc5, 24, imm(0)));                // v_cmp_ne_u32 vcc, 0, v24
    a.push(sopp(0x06, 1));                         // s_cbranch_vccz +1
    a.push(sopp(0x0a, 0));                         // s_barrier
    for v in 24..=29 {
        a.store(v);
    }
    let (code, slots) = a.finish();
    let threads = 128u32;
    let c = crate::subgroups::container(&crate::subgroups::fssm(&code, threads, false));
    let shader = {
        let _wave = crate::HostMaxWave::set(32);
        crate::selector::translate(&c, records::options(device_stage_options(backend, 32)), 32)
            .expect("wide leader broadcast translation")
            .translated
            .shader
    };
    let seed = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00, 0x1357_9BDF, 0x2468_ACE0];
    let got = run_on_gpu_seeded(backend, &shader, HASH_BASE + 0x300, slots * STRIDE, &seed);
    for (idx, &want) in seed.iter().enumerate() {
        let slot = idx + 1;
        for lane in 0..threads as usize {
            let actual = got[slot * STRIDE + lane];
            assert_eq!(actual, want, "wide leader broadcast component {idx} lane {lane}: got {actual:#010x}, want {want:#010x}");
        }
    }
}
