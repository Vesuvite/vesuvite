use super::*;

use vesuvite_shader::FloatContract;
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader};

use crate::subgroups::{
    LITERAL, OP_WAITCNT, SENTINEL, assert_decodes_to, container, host_wave, imm, sop2, sopp, vgpr,
    vop1, vop2,
};

const HASH_BASE: u64 = 0x5F01_2250_0000;
const WORKGROUP_SIZE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SfuOp {
    Sin,
    Cos,
    Exp2,
    Log2,
    Rcp,
    Rsq,
    Sqrt,
}

impl SfuOp {
    const ALL: [Self; 7] = [
        Self::Sin,
        Self::Cos,
        Self::Exp2,
        Self::Log2,
        Self::Rcp,
        Self::Rsq,
        Self::Sqrt,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Sin => "Sin",
            Self::Cos => "Cos",
            Self::Exp2 => "Exp2",
            Self::Log2 => "Log2",
            Self::Rcp => "Rcp",
            Self::Rsq => "Rsq",
            Self::Sqrt => "Sqrt",
        }
    }

    const fn mnemonic(self) -> &'static str {
        match self {
            Self::Sin => "v_sin_f32",
            Self::Cos => "v_cos_f32",
            Self::Exp2 => "v_exp_f32",
            Self::Log2 => "v_log_f32",
            Self::Rcp => "v_rcp_f32",
            Self::Rsq => "v_rsq_f32",
            Self::Sqrt => "v_sqrt_f32",
        }
    }

    const fn vop1_opcode(self) -> u32 {
        match self {
            Self::Sin => 0x35,
            Self::Cos => 0x36,
            Self::Exp2 => 0x25,
            Self::Log2 => 0x27,
            Self::Rcp => 0x2a,
            Self::Rsq => 0x2e,
            Self::Sqrt => 0x33,
        }
    }

    const fn max_ulp(self) -> u32 {
        match self {
            Self::Sin | Self::Cos | Self::Rcp | Self::Rsq | Self::Sqrt => 2,
            Self::Exp2 | Self::Log2 => 4,
        }
    }
}

struct OpSummary {
    op: SfuOp,
    total: usize,
    finite_checked: usize,
    max_ulp: u32,
    max_ulp_input: f32,
    near_one_max_abs: Option<f64>,
}

impl OpSummary {
    fn new(op: SfuOp, total: usize) -> Self {
        Self {
            op,
            total,
            finite_checked: 0,
            max_ulp: 0,
            max_ulp_input: 0.0,
            near_one_max_abs: None,
        }
    }

    fn record_ulp(&mut self, idx: usize, x: f32, got_bits: u32, want: f32) {
        let got = f32::from_bits(got_bits);
        let label = self.op.label();
        let limit = self.op.max_ulp();
        assert!(
            want.is_finite() && got.is_finite(),
            "{label}[{idx}]({x} {:#010x}): got {got} ({got_bits:#010x}), want {want} ({:#010x})",
            x.to_bits(),
            want.to_bits(),
        );
        self.finite_checked += 1;
        let ulp = ulp_distance(got, want);
        if ulp > self.max_ulp {
            self.max_ulp = ulp;
            self.max_ulp_input = x;
        }
        assert!(
            ulp <= limit,
            "{label}[{idx}]({x} {:#010x}): got {got} ({got_bits:#010x}), want {want} ({:#010x}), ulp={ulp} > {limit}",
            x.to_bits(),
            want.to_bits(),
        );
    }
}

fn put32(v: &mut [u8], at: usize, x: u32) {
    v[at..at + 4].copy_from_slice(&x.to_le_bytes());
}

fn put64(v: &mut [u8], at: usize, x: u64) {
    v[at..at + 8].copy_from_slice(&x.to_le_bytes());
}

fn layout_entry(root: u32, sgprs: u32, user_data: u8, slot: u8) -> [u8; 20] {
    let mut e = [0u8; 20];
    put32(&mut e, 0, root);
    put32(&mut e, 8, sgprs);
    e[16] = user_data;
    e[17] = slot;
    e
}

fn fssm_tgid_x(code: &[u32]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const REC: usize = 0x80;
    const LAYOUT: usize = 0x140;
    const USED: usize = 0x180;
    const CODE: usize = 0x200;
    // Six user SGPRs (s4 = address of the table, s5 free) plus TGID_X in s6.
    const RSRC2_USER6_TGID_X: u32 = (6 << 1) | (1 << 7);
    const VGPRS: u32 = 16;
    let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut p = vec![0u8; CODE + code_bytes.len()];
    put64(&mut p, 0, 6);
    for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        put64(&mut p, off, ABSENT);
    }
    put64(&mut p, 0x60, REC as u64);
    put64(&mut p, REC, CODE as u64);
    put64(&mut p, REC + 0x08, code_bytes.len() as u64);
    put32(&mut p, REC + 0x14, 0);
    put64(&mut p, REC + 0x28, LAYOUT as u64);
    put64(&mut p, REC + 0x30, USED as u64);
    put32(&mut p, REC + 0x38, 2);
    put32(&mut p, REC + 0x3c, 1);
    put32(&mut p, REC + 0x50, VGPRS);
    let stage = REC + 0x54;
    put32(&mut p, stage + 0x24, RSRC2_USER6_TGID_X);
    for (i, t) in [WORKGROUP_SIZE as u32, 1, 1].iter().enumerate() {
        put32(&mut p, stage + 0x28 + 4 * i, *t);
    }
    p[LAYOUT..LAYOUT + 20].copy_from_slice(&layout_entry(0, 4, 0, 0));
    p[LAYOUT + 20..LAYOUT + 40].copy_from_slice(&records::OUT_LAYOUT);
    p[USED..USED + 20].copy_from_slice(&records::OUT_USED);
    p[CODE..].copy_from_slice(&code_bytes);
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(p.len() as u64).to_le_bytes());
    out.extend_from_slice(&p);
    out
}

fn unary_sfu_program(op: SfuOp, padded_len: usize) -> Vec<u32> {
    let out_byte_offset = u32::try_from(padded_len * 4).expect("output byte offset fits in u32");
    let mut code = records::OUT_VIEW.to_vec();
    code.extend([
        sop2(0x1e, 7, imm(6), 6),
        vop2(0x25, 1, 0, 7),
        vop2(0x1a, 2, 1, imm(2)),
    ]);
    code.extend(records::out_access(records::LOAD_1, 3, 2));
    code.extend([
        sopp(OP_WAITCNT, 0x0f70),
        vop1(op.vop1_opcode(), 4, vgpr(3)),
        vop2(0x25, 5, 2, LITERAL),
        out_byte_offset,
    ]);
    code.extend(records::out_access(records::STORE_1, 4, 5));
    code.push(0xbf81_0000);
    code
}

fn translate_nv_observation(base: SpirvOptions, wave: u32, op: SfuOp, padded_len: usize) -> SpirvShader {
    let code = unary_sfu_program(op, padded_len);
    assert_decodes_to(
        &code,
        &[
            "s_lshl_b32",
            "v_add_nc_u32",
            "v_lshlrev_b32",
            "buffer_load_dword",
            "s_waitcnt",
            op.mnemonic(),
            "buffer_store_dword",
            "s_endpgm",
        ],
    );
    let opts = SpirvOptions {
        float_contract: FloatContract::NvObservation,
        ..records::options(base)
    };
    let blob = container(&fssm_tgid_x(&code));
    let selected = {
        let _wave = HostMaxWave::set(wave);
        selector::translate(&blob, opts, wave)
            .unwrap_or_else(|e| panic!("NvObservation translation failed for {}: {e}", op.label()))
    };
    let shader = selected.translated.shader;
    validate_spirv_bytes(shader.spirv_bytes(), op.label());
    records::out_words(&shader, 0, 3);
    shader
}

#[test]
fn sfu_programs_translate_and_validate_for_a_32_wide_host() {
    for op in SfuOp::ALL {
        translate_nv_observation(crate::subgroups::cpu_w32_options(), 32, op, WORKGROUP_SIZE);
    }
}

fn mapped_buffer(backend: &VulkanBackend, bytes: u64, kind: MemoryKind, pool: MemoryPool) -> BufferId {
    backend
        .create_buffer(kind, pool, bytes, false, false)
        .expect("create_buffer failed")
}

fn dispatch_unary_f32(
    backend: &records::Records,
    shader: &SpirvShader,
    hash: u64,
    inputs: &[f32],
    padded_len: usize,
) -> Vec<u32> {
    assert_eq!(padded_len % WORKGROUP_SIZE, 0);
    assert!(inputs.len() <= padded_len);
    let total_words = padded_len * 2;
    let bytes = (total_words * 4) as u64;
    let groups = (padded_len / WORKGROUP_SIZE) as u32;

    let pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Compute,
                Arc::from(shader.spirv_bytes()),
                hash,
                shader.required_subgroup_size,
            ),
            schema: records::schema(),
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed");

    let init = mapped_buffer(backend, bytes, MemoryKind::Upload, MemoryPool::Upload);
    let uav = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, bytes, true, false)
        .expect("create uav failed");
    let readback = mapped_buffer(backend, bytes, MemoryKind::ReadBack, MemoryPool::ReadBack);

    let ptr = |b| backend.buffer_mapped_ptr(b).expect("buffer must be host-mapped");
    let push = records::out_push(backend, shader, uav, bytes);
    unsafe {
        std::ptr::write_bytes(ptr(readback), 0xAA, bytes as usize);
        let init_words = std::slice::from_raw_parts_mut(ptr(init).cast::<u32>(), total_words);
        init_words[..padded_len].fill(0);
        for (dst, &val) in init_words[..inputs.len()].iter_mut().zip(inputs) {
            *dst = val.to_bits();
        }
        init_words[padded_len..].fill(SENTINEL);
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, uav, 0, init, 0, bytes);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::UNORDERED_ACCESS.0],
            buffer: uav,
            offset: 0,
            size: bytes,
        }],
    );
    records::bind_compute(backend, cmd, pso, &push);
    backend.cmd_dispatch(cmd, groups, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
            buffer: uav,
            offset: 0,
            size: bytes,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, uav, 0, bytes);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let out = unsafe { std::slice::from_raw_parts(ptr(readback).cast::<u32>(), total_words) }
        [padded_len..padded_len + inputs.len()]
        .to_vec();

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    for b in [init, uav, readback] {
        backend.destroy_buffer(b);
    }
    out
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    assert!(a.is_finite() && b.is_finite(), "non-finite f32 in ulp_distance: {a} vs {b}");
    let ua = a.to_bits();
    let ub = b.to_bits();
    if (ua & 0x7fff_ffff) == 0 && (ub & 0x7fff_ffff) == 0 {
        return 0;
    }
    if (ua >> 31) != (ub >> 31) {
        return (ua & 0x7fff_ffff).saturating_add(ub & 0x7fff_ffff);
    }
    ua.abs_diff(ub)
}

fn trig_inputs() -> Vec<f32> {
    let mut v = vec![
        0.0, -0.0,
        2f32.powi(-24), -2f32.powi(-24),
        2f32.powi(-20), -2f32.powi(-20),
        2f32.powi(-16), -2f32.powi(-16),
        2f32.powi(-12), -2f32.powi(-12),
        1e-6, -1e-6, 1e-4, -1e-4, 1e-2, -1e-2,
        0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.0, -1.0,
    ];
    for q in [-0.5f32, -0.25, 0.25, 0.5, 0.75, 1.0] {
        for k in [1.0f32, 2.0, 4.0] {
            v.push(q + k * f32::EPSILON);
            v.push(q - k * f32::EPSILON);
        }
        for d in [1e-6f32, 1e-4] {
            v.push(q + d);
            v.push(q - d);
        }
    }
    for d in [-1e-4f32, -1e-6, 1e-6, 1e-4, 0.125, 0.37] {
        v.extend_from_slice(&[1.0 + d, -1.0 + d, 10.0 + d, -10.0 + d, 64.25 + d]);
    }
    v.extend_from_slice(&[
        1000.25, -1000.5, -1000.5 + 1e-3, -1000.5 - 1e-3, -1000.5 + 1e-4,
        16384.0 + 0.125, 16384.0 - 0.125, 16384.0 + 0.25, 16384.0 + 0.5,
        0.5 - 1e-5, 0.5 + 1e-5, -0.5 + 1e-5, 0.25 - 1e-4, 0.25 + 1e-4, -0.25 + 1e-4,
        1.0e8,
    ]);
    for i in 0..=192 {
        v.push((-1.0 + 2.0 * (i as f64 / 192.0)) as f32);
    }
    for x in [
        1.0 / 3.0, 1.0 / 6.0, 1.0 / 7.0, 1.0 / 12.0, 2.0 / 3.0, 5.0 / 6.0,
        0.1, 0.13, 0.37, 0.63, 0.87,
        std::f32::consts::FRAC_1_PI, std::f32::consts::FRAC_1_SQRT_2,
    ] {
        v.push(x);
        v.push(-x);
    }
    v.extend_from_slice(&[f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0x7fc0_1234)]);
    v
}

fn exp2_inputs() -> Vec<f32> {
    let mut v = vec![
        0.0, -0.0, -126.0, -125.5, -100.0, -64.0, -32.0, -16.0, -10.0, -4.0, -2.0, -1.0,
        1.0, 2.0, 4.0, 10.0, 16.0, 32.0, 64.0, 100.0, 126.0, 127.0, 127.5,
    ];
    for x in [
        2f32.powi(-24), 2f32.powi(-16), 1e-6, 1e-4, 1e-2, 0.1, 0.25, 1.0 / 3.0, 0.5, 0.75,
        1.0 / 7.0, 0.13, 0.37, std::f32::consts::LN_2, std::f32::consts::E, std::f32::consts::PI,
        12.345, 50.7, 120.3,
    ] {
        v.push(x);
        v.push(-x);
    }
    for i in 0..128 {
        v.push((-125.0 + 252.0 * (i as f64 / 127.0)) as f32);
    }
    for i in 0..64 {
        v.push((-4.0 + 8.0 * (i as f64 / 63.0)) as f32);
    }
    v.extend_from_slice(&[128.0, 1000.0, f32::INFINITY, -150.0, -1000.0, f32::NEG_INFINITY, f32::NAN]);
    v
}

fn positive_domain_inputs(include_near_one: bool) -> Vec<f32> {
    let mut v = vec![
        f32::MIN_POSITIVE, 2f32.powi(-100), 2f32.powi(-64), 2f32.powi(-24), 2f32.powi(-10), 2f32.powi(-3),
        0.25, 0.5, 1.0, 2.0, 4.0, 16.0, 64.0, 2f32.powi(24), 2f32.powi(64), 2f32.powi(100),
        2f32.powi(126), 2f32.powi(127),
        1e-37, 1e-20, 1e-10, 1e-6, 1e-3, 0.01, 0.1, 0.13, 1.0 / 3.0, 0.37, 0.45, 0.55, 0.65, 0.7,
        1.45, 1.5, 1.7, 2.25, std::f32::consts::E, std::f32::consts::PI, 5.0, 7.0, 10.0, 37.3,
        100.0, 1e6, 1e10, 1e20, 1e37, f32::MAX,
    ];
    if include_near_one {
        v.extend_from_slice(&[0.75, 0.85, 0.95, 0.99, 0.999, 1.001, 1.01, 1.05, 1.15, 1.25, 1.35]);
    }
    for i in 0..160 {
        let exp = -125.0 + 252.0 * (i as f64 / 159.0);
        v.push(exp.exp2() as f32);
    }
    v.extend_from_slice(&[0.0, -0.0, f32::INFINITY, -0.5, -1.0, f32::NEG_INFINITY, f32::NAN]);
    v
}

fn rcp_inputs() -> Vec<f32> {
    let mut v = Vec::new();
    for x in [
        f32::MIN_POSITIVE, 2f32.powi(-100), 2f32.powi(-64), 2f32.powi(-24), 2f32.powi(-10),
        0.25, 0.5, 1.0, 2.0, 4.0, 64.0, 2f32.powi(24), 2f32.powi(64), 2f32.powi(100), 2f32.powi(126),
        1e-37, 1e-20, 1e-6, 1e-3, 0.1, 0.13, 1.0 / 3.0, 0.37, 0.7, 1.5, 3.0, 7.0,
        std::f32::consts::E, std::f32::consts::PI, 10.0, 100.0, 1e6, 1e20, 1e37,
    ] {
        v.push(x);
        v.push(-x);
    }
    for i in 0..64 {
        let exp = -125.0 + 250.0 * (i as f64 / 63.0);
        let mag = exp.exp2() as f32;
        v.push(mag);
        v.push(-mag);
    }
    v.extend_from_slice(&[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    v
}

fn inputs_for(op: SfuOp) -> Vec<f32> {
    match op {
        SfuOp::Sin | SfuOp::Cos => trig_inputs(),
        SfuOp::Exp2 => exp2_inputs(),
        SfuOp::Log2 => positive_domain_inputs(true),
        SfuOp::Rcp => rcp_inputs(),
        SfuOp::Rsq | SfuOp::Sqrt => positive_domain_inputs(false),
    }
}

fn verify_op(op: SfuOp, inputs: &[f32], outputs: &[u32]) -> OpSummary {
    let mut summary = OpSummary::new(op, inputs.len());
    let label = op.label();

    for (idx, (&x, &got_bits)) in inputs.iter().zip(outputs).enumerate() {
        let got = f32::from_bits(got_bits);
        match op {
            SfuOp::Sin | SfuOp::Cos => {
                let cos = matches!(op, SfuOp::Cos);
                if !x.is_finite() {
                    assert!(got.is_nan(), "{label}[{idx}]({x}) expected NaN, got {got} ({got_bits:#010x})");
                    continue;
                }
                if x == 0.0 {
                    let want = if cos { 1.0f32 } else { x };
                    assert_eq!(
                        got_bits,
                        want.to_bits(),
                        "{label}[{idx}]({x:?}): got {got_bits:#010x}, want {:#010x}",
                        want.to_bits(),
                    );
                    summary.finite_checked += 1;
                    continue;
                }
                let xf = f64::from(x);
                let frac = xf - xf.round_ties_even();
                let want = if cos {
                    if frac.abs() == 0.25 {
                        0.0f32
                    } else {
                        (std::f64::consts::TAU * frac).cos() as f32
                    }
                } else if frac == 0.0 || frac.abs() == 0.5 {
                    0.0f32
                } else {
                    (std::f64::consts::TAU * frac).sin() as f32
                };
                summary.record_ulp(idx, x, got_bits, want);
            }
            SfuOp::Exp2 => {
                if x.is_nan() {
                    assert!(got.is_nan(), "Exp2[{idx}](NaN) expected NaN, got {got} ({got_bits:#010x})");
                } else if x >= 128.0 {
                    assert!(
                        got.is_infinite() && got.is_sign_positive(),
                        "Exp2[{idx}]({x}) expected +Inf, got {got} ({got_bits:#010x})",
                    );
                } else if x <= -150.0 {
                    assert!(
                        got == 0.0 && got.is_sign_positive(),
                        "Exp2[{idx}]({x}) expected +0.0, got {got} ({got_bits:#010x})",
                    );
                } else {
                    summary.record_ulp(idx, x, got_bits, f64::from(x).exp2() as f32);
                }
            }
            SfuOp::Log2 => {
                if x.is_nan() || x < 0.0 {
                    assert!(got.is_nan(), "Log2[{idx}]({x}) expected NaN, got {got} ({got_bits:#010x})");
                } else if x == 0.0 {
                    assert!(
                        got.is_infinite() && got.is_sign_negative(),
                        "Log2[{idx}]({x}) expected -Inf, got {got} ({got_bits:#010x})",
                    );
                } else if x.is_infinite() {
                    assert!(
                        got.is_infinite() && got.is_sign_positive(),
                        "Log2[{idx}](+Inf) expected +Inf, got {got} ({got_bits:#010x})",
                    );
                } else {
                    let want_f64 = f64::from(x).log2();
                    let want = want_f64 as f32;
                    if x == 1.0 || want.abs() >= 0.5 {
                        summary.record_ulp(idx, x, got_bits, want);
                    } else {
                        // Vulkan GLSL.std.450 §A.2 bounds Log2 on [0.5, 2.0] by absolute error <= 2^-21.
                        assert!(got.is_finite(), "Log2[{idx}]({x}) expected finite, got {got} ({got_bits:#010x})");
                        summary.finite_checked += 1;
                        let abs_err = (f64::from(got) - want_f64).abs();
                        summary.near_one_max_abs =
                            Some(summary.near_one_max_abs.map_or(abs_err, |prev| prev.max(abs_err)));
                        let abs_limit = 2f64.powi(-21);
                        assert!(
                            abs_err <= abs_limit,
                            "Log2[{idx}]({x}): got {got}, want {want_f64}, abs_err={abs_err:e} > {abs_limit:e}",
                        );
                    }
                }
            }
            SfuOp::Rcp => {
                if x.is_nan() {
                    assert!(got.is_nan(), "Rcp[{idx}](NaN) expected NaN, got {got} ({got_bits:#010x})");
                } else if x == 0.0 {
                    assert!(
                        got.is_infinite() && got.is_sign_negative() == x.is_sign_negative(),
                        "Rcp[{idx}]({x}) expected signed Inf, got {got} ({got_bits:#010x})",
                    );
                } else if x.is_infinite() {
                    assert!(
                        got == 0.0 && got.is_sign_negative() == x.is_sign_negative(),
                        "Rcp[{idx}]({x}) expected signed 0.0, got {got} ({got_bits:#010x})",
                    );
                } else {
                    summary.record_ulp(idx, x, got_bits, (1.0f64 / f64::from(x)) as f32);
                }
            }
            SfuOp::Rsq => {
                if x.is_nan() || x < 0.0 {
                    assert!(got.is_nan(), "Rsq[{idx}]({x}) expected NaN, got {got} ({got_bits:#010x})");
                } else if x == 0.0 {
                    if x.is_sign_positive() {
                        assert!(
                            got.is_infinite() && got.is_sign_positive(),
                            "Rsq[{idx}](+0.0) expected +Inf, got {got} ({got_bits:#010x})",
                        );
                    } else {
                        assert!(got.is_infinite(), "Rsq[{idx}](-0.0) expected Inf, got {got} ({got_bits:#010x})");
                    }
                } else if x.is_infinite() {
                    assert!(
                        got == 0.0 && got.is_sign_positive(),
                        "Rsq[{idx}](+Inf) expected +0.0, got {got} ({got_bits:#010x})",
                    );
                } else {
                    summary.record_ulp(idx, x, got_bits, (1.0f64 / f64::from(x).sqrt()) as f32);
                }
            }
            SfuOp::Sqrt => {
                if x.is_nan() || x < 0.0 {
                    assert!(got.is_nan(), "Sqrt[{idx}]({x}) expected NaN, got {got} ({got_bits:#010x})");
                } else if x == 0.0 {
                    assert_eq!(
                        got_bits,
                        x.to_bits(),
                        "Sqrt[{idx}]({x}): got {got_bits:#010x}, want {:#010x}",
                        x.to_bits(),
                    );
                    summary.finite_checked += 1;
                } else if x.is_infinite() {
                    assert!(
                        got.is_infinite() && got.is_sign_positive(),
                        "Sqrt[{idx}](+Inf) expected +Inf, got {got} ({got_bits:#010x})",
                    );
                } else {
                    summary.record_ulp(idx, x, got_bits, f64::from(x).sqrt() as f32);
                }
            }
        }
    }

    summary
}

fn active_gpu_label(backend: &VulkanBackend) -> String {
    let caps = backend.capabilities();
    format!(
        "{} (vendor={:#06x} nvidia={} amd={} wave={})",
        backend.device_name(),
        caps.vendor_id,
        caps.is_nvidia,
        caps.is_amd,
        caps.max_wave_size,
    )
}

#[test]
fn vk_nv_observation_sfu_transcendental_ulp_sweep() {
    let Some(backend) = records::shared() else { return };
    let gpu = active_gpu_label(backend);
    let mut summaries = Vec::with_capacity(SfuOp::ALL.len());
    let mut total_inputs = 0usize;

    for (idx, op) in SfuOp::ALL.into_iter().enumerate() {
        let inputs = inputs_for(op);
        let padded_len = inputs.len().next_multiple_of(WORKGROUP_SIZE).max(WORKGROUP_SIZE);
        let shader = translate_nv_observation(device_spirv_options(backend, host_wave()), host_wave(), op, padded_len);
        let outputs = dispatch_unary_f32(
            backend,
            &shader,
            HASH_BASE + idx as u64,
            &inputs,
            padded_len,
        );
        let summary = verify_op(op, &inputs, &outputs);
        total_inputs += summary.total;
        summaries.push(summary);
    }

    let report: Vec<String> = summaries
        .iter()
        .map(|s| match s.near_one_max_abs {
            Some(abs_err) => format!(
                "{}={}ulp(n={},at={},near1_abs={:.2e})",
                s.op.label(),
                s.max_ulp,
                s.finite_checked,
                s.max_ulp_input,
                abs_err
            ),
            None => format!(
                "{}={}ulp(n={},at={})",
                s.op.label(),
                s.max_ulp,
                s.finite_checked,
                s.max_ulp_input
            ),
        })
        .collect();

    eprintln!(
        "sfu_transcendental attestation: gpu={gpu:?} contract={:?} total_inputs={total_inputs} {}",
        FloatContract::NvObservation,
        report.join(" "),
    );
}
