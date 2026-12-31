#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
//! W14 RADV (ACO, gfx103x) native-ISA probe: dumps ACO disassembly through `VK_KHR_pipeline_executable_properties`
//! and checks readbacks bit-for-bit against CPU models of the guest RDNA2 instruction semantics.
//! Run: `cargo test --profile gpu-test -p vesuvite-gpu-vk --test radv_isa_probe -- --ignored --nocapture --test-threads=1`.

use std::collections::BTreeMap;
use std::ffi::{c_void, CStr};
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::sync::Mutex;

use ash::vk;

const LANES: u32 = 4096;
const GROUP: u32 = 64;
const BUF_WORDS: usize = 4 * LANES as usize;
const FENCE_NS: u64 = 10_000_000_000;

// ---------------------------------------------------------------- SPIR-V modules

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Den {
    Ftz,
    Preserve,
}

impl Den {
    fn mode(self) -> &'static str {
        match self {
            Den::Ftz => "DenormFlushToZero",
            Den::Preserve => "DenormPreserve",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Modes {
    m32: Option<Den>,
    m16: Option<Den>,
    m64: Option<Den>,
    cap16: bool,
    cap64: bool,
}

impl Modes {
    const fn f32_only(d: Den) -> Self {
        Modes { m32: Some(d), m16: None, m64: None, cap16: true, cap64: false }
    }

    fn label(&self) -> String {
        let m = |w: u32, d: Option<Den>| d.map(|d| format!("{}{w}", if d == Den::Ftz { "FTZ" } else { "P" }));
        let mut parts: Vec<String> = [m(32, self.m32), m(16, self.m16), m(64, self.m64)].into_iter().flatten().collect();
        if self.cap64 {
            parts.push("capF64".into());
        }
        parts.join("+")
    }
}

fn module_text(m: &Modes, body: &str) -> String {
    let mut caps = String::from("OpCapability Shader\n");
    if m.cap16 {
        caps.push_str("OpCapability Float16\n");
    }
    if m.cap64 {
        caps.push_str("OpCapability Float64\n");
    }
    let all = [(32, m.m32), (16, m.m16), (64, m.m64)];
    for d in [Den::Ftz, Den::Preserve] {
        if all.iter().any(|&(_, x)| x == Some(d)) {
            caps.push_str(&format!("OpCapability {}\n", d.mode()));
        }
    }
    if m.m32.is_some() {
        caps.push_str("OpCapability SignedZeroInfNanPreserve\nOpCapability RoundingModeRTE\n");
    }
    let mut modes: String = all
        .iter()
        .filter_map(|&(w, d)| d.map(|d| format!("OpExecutionMode %main {} {w}\n", d.mode())))
        .collect();
    if m.m32.is_some() {
        modes.push_str("OpExecutionMode %main SignedZeroInfNanPreserve 32\nOpExecutionMode %main RoundingModeRTE 32\n");
    }
    if m.m16.is_some() && m.m64.is_some() && !m.cap64 {
        modes.push_str(
            "OpExecutionMode %main SignedZeroInfNanPreserve 16\n\
             OpExecutionMode %main RoundingModeRTE 16\n\
             OpExecutionMode %main RoundingModeRTE 64\n",
        );
    }
    let types16 = if m.cap16 {
        "%f16 = OpTypeFloat 16\n%v2h = OpTypeVector %f16 2\n%h0 = OpConstant %f16 0\n%h1 = OpConstant %f16 1\n"
    } else {
        ""
    };
    let types64 = if m.cap64 { "%f64 = OpTypeFloat 64\n%d1 = OpConstant %f64 1\n" } else { "" };
    format!(
        "{caps}%glsl = OpExtInstImport \"GLSL.std.450\"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main \"main\" %gid %buf
OpExecutionMode %main LocalSize {GROUP} 1 1
{modes}OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpMemberDecorate %blk 0 Offset 0
OpDecorate %blk Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%bool = OpTypeBool
%v3u = OpTypeVector %u32 3
%arr = OpTypeRuntimeArray %u32
%blk = OpTypeStruct %arr
%pblk = OpTypePointer StorageBuffer %blk
%pu = OpTypePointer StorageBuffer %u32
%pin = OpTypePointer Input %v3u
%gid = OpVariable %pin Input
%buf = OpVariable %pblk StorageBuffer
%c0 = OpConstant %u32 0
%cN = OpConstant %u32 {LANES}
%c2N = OpConstant %u32 {two}
%c3N = OpConstant %u32 {three}
%f0 = OpConstant %f32 0
%f1 = OpConstant %f32 1
{types16}{types64}%main = OpFunction %void None %fn
%entry = OpLabel
%g3 = OpLoad %v3u %gid
%i = OpCompositeExtract %u32 %g3 0
%pa = OpAccessChain %pu %buf %c0 %i
%a = OpLoad %u32 %pa
%ib = OpIAdd %u32 %i %cN
%pb = OpAccessChain %pu %buf %c0 %ib
%b = OpLoad %u32 %pb
%ic = OpIAdd %u32 %i %c2N
%pc = OpAccessChain %pu %buf %c0 %ic
%c = OpLoad %u32 %pc
%io = OpIAdd %u32 %i %c3N
%po = OpAccessChain %pu %buf %c0 %io
%fa = OpBitcast %f32 %a
%fb = OpBitcast %f32 %b
%fc = OpBitcast %f32 %c
{h16}{body}OpStore %po %r
OpReturn
OpFunctionEnd
",
        two = 2 * LANES,
        three = 3 * LANES,
        h16 = if m.cap16 {
            "%av = OpBitcast %v2h %a\n%bv = OpBitcast %v2h %b\n%cv = OpBitcast %v2h %c\n%ha = OpCompositeExtract %f16 %av 0\n%hb = OpCompositeExtract %f16 %bv 0\n%hc = OpCompositeExtract %f16 %cv 0\n"
        } else {
            ""
        },
    )
}

/// Body ending in an f32 value `%rf`.
fn f32_body(expr: &str) -> String {
    format!("{expr}%r = OpBitcast %u32 %rf\n")
}

/// Body ending in an f16 value `%rh`, written to the low half with a zero high half.
fn f16_body(expr: &str) -> String {
    format!("{expr}%rv = OpCompositeConstruct %v2h %rh %h0\n%r = OpBitcast %u32 %rv\n")
}

fn assemble(text: &str) -> Result<Vec<u32>, String> {
    let mut child = Command::new("spirv-as")
        .args(["--target-env", "vulkan1.3", "-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spirv-as: {e}"))?;
    child.stdin.take().unwrap().write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(format!("spirv-as: {}\n{text}", String::from_utf8_lossy(&out.stderr)));
    }
    Ok(out.stdout.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn spirv_val(words: &[u32]) -> Result<(), String> {
    let mut child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spirv-val: {e}"))?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).map_err(|e| e.to_string())?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
    }
}

// ---------------------------------------------------------------- guest float models

fn is_nan32(x: u32) -> bool {
    x & 0x7fff_ffff > 0x7f80_0000
}

fn is_zero32(x: u32) -> bool {
    x & 0x7fff_ffff == 0
}

fn flush32(x: u32) -> u32 {
    if x & 0x7f80_0000 == 0 {
        x & 0x8000_0000
    } else {
        x
    }
}

/// RDNA2 VALU results never quiet a NaN operand (only min/max do, under IEEE_MODE); invalid operations return these.
const DEFAULT_NAN32: u32 = 0xffc0_0000;
const DEFAULT_NAN16: u16 = 0xfe00;

fn f32b(x: f32) -> u32 {
    x.to_bits()
}

fn bf(x: u32) -> f32 {
    f32::from_bits(x)
}

/// `v_mul_legacy_f32`: DX9 rule, a zero operand gives +0 whatever the other operand is.
fn guest_mul_legacy(a: u32, b: u32, ftz: bool) -> u32 {
    let (a, b) = if ftz { (flush32(a), flush32(b)) } else { (a, b) };
    if is_zero32(a) || is_zero32(b) {
        return 0;
    }
    if let Some(n) = [a, b].into_iter().find(|&v| is_nan32(v)) {
        return n;
    }
    let r = f32b(bf(a) * bf(b));
    if ftz {
        flush32(r)
    } else {
        r
    }
}

/// `v_fma_legacy_f32`: fused `a*b+c` whose product is +0 when either factor is zero.
fn guest_fma_legacy(a: u32, b: u32, c: u32, ftz: bool) -> u32 {
    let (a, b, c) = if ftz { (flush32(a), flush32(b), flush32(c)) } else { (a, b, c) };
    let r = if is_zero32(a) || is_zero32(b) {
        if is_nan32(c) {
            c
        } else {
            f32b(0.0f32 + bf(c))
        }
    } else if let Some(n) = [a, b, c].into_iter().find(|&v| is_nan32(v)) {
        n
    } else {
        let r = bf(a).mul_add(bf(b), bf(c));
        if r.is_nan() {
            DEFAULT_NAN32
        } else {
            f32b(r)
        }
    };
    if ftz {
        flush32(r)
    } else {
        r
    }
}

#[derive(Clone, Copy, Debug)]
enum Expect {
    Bits(u32),
    AnyNan,
    /// Not exactly representable: the guest result is the hardware's own approximation; accept `tol` ulp around the f64 reference.
    Ulp(u32, u32),
}

fn ord32(x: u32) -> i64 {
    if x & 0x8000_0000 != 0 {
        -((x & 0x7fff_ffff) as i64)
    } else {
        x as i64
    }
}

fn ulp32(a: u32, b: u32) -> u64 {
    (ord32(a) - ord32(b)).unsigned_abs()
}

impl Expect {
    fn accepts(self, got: u32, half: bool) -> bool {
        let got = if half { got & 0xffff } else { got };
        match self {
            Expect::Bits(e) => e == got,
            Expect::AnyNan => {
                if half {
                    got & 0x7fff > 0x7c00
                } else {
                    is_nan32(got)
                }
            }
            Expect::Ulp(e, tol) => {
                if half {
                    (ord16(e as u16) - ord16(got as u16)).unsigned_abs() <= tol as u64
                } else {
                    ulp32(e, got) <= tol as u64
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Trans {
    Rcp,
    Rsq,
    Sqrt,
    Log2,
    Exp2,
}

impl Trans {
    const ALL: [Trans; 5] = [Trans::Rcp, Trans::Rsq, Trans::Sqrt, Trans::Log2, Trans::Exp2];

    fn name(self) -> &'static str {
        match self {
            Trans::Rcp => "rcp",
            Trans::Rsq => "rsq",
            Trans::Sqrt => "sqrt",
            Trans::Log2 => "log2",
            Trans::Exp2 => "exp2",
        }
    }

    fn native32(self) -> &'static str {
        match self {
            Trans::Rcp => "v_rcp_f32",
            Trans::Rsq => "v_rsq_f32",
            Trans::Sqrt => "v_sqrt_f32",
            Trans::Log2 => "v_log_f32",
            Trans::Exp2 => "v_exp_f32",
        }
    }

    fn native16(self) -> &'static str {
        match self {
            Trans::Rcp => "v_rcp_f16",
            Trans::Rsq => "v_rsq_f16",
            Trans::Sqrt => "v_sqrt_f16",
            Trans::Log2 => "v_log_f16",
            Trans::Exp2 => "v_exp_f16",
        }
    }

    fn spirv(self, ty: &str, x: &str, one: &str, out: &str) -> String {
        match self {
            Trans::Rcp => format!("{out} = OpFDiv {ty} {one} {x}\n"),
            Trans::Rsq => format!("{out} = OpExtInst {ty} %glsl InverseSqrt {x}\n"),
            Trans::Sqrt => format!("{out} = OpExtInst {ty} %glsl Sqrt {x}\n"),
            Trans::Log2 => format!("{out} = OpExtInst {ty} %glsl Log2 {x}\n"),
            Trans::Exp2 => format!("{out} = OpExtInst {ty} %glsl Exp2 {x}\n"),
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Trans::Rcp => 1.0 / x,
            Trans::Rsq => 1.0 / x.sqrt(),
            Trans::Sqrt => x.sqrt(),
            Trans::Log2 => x.log2(),
            Trans::Exp2 => x.exp2(),
        }
    }

    /// Exact guest results for the operand classes the RDNA2 ISA pins (zeros, infinities, NaN, invalid domain).
    fn special(self, x: f64) -> Option<f64> {
        let neg = x.is_sign_negative();
        Some(match self {
            Trans::Rcp if x == 0.0 => f64::INFINITY.copysign(x),
            Trans::Rsq if x == 0.0 => f64::INFINITY.copysign(x),
            Trans::Sqrt if x == 0.0 => x,
            Trans::Log2 if x == 0.0 => f64::NEG_INFINITY,
            Trans::Rsq | Trans::Sqrt | Trans::Log2 if neg && x.is_finite() => f64::NAN,
            Trans::Rsq if x == f64::NEG_INFINITY => f64::NAN,
            Trans::Sqrt | Trans::Log2 if x == f64::NEG_INFINITY => f64::NAN,
            Trans::Rcp if x.is_infinite() => 0.0f64.copysign(x),
            Trans::Rsq if x.is_infinite() => 0.0,
            Trans::Sqrt | Trans::Log2 if x.is_infinite() => f64::INFINITY,
            Trans::Exp2 if x == f64::NEG_INFINITY => 0.0,
            Trans::Exp2 if x == f64::INFINITY => f64::INFINITY,
            _ => return None,
        })
    }
}

/// Guest expectation for an f32 transcendental under `DenormFlushToZero 32` (guest `FP_DENORM` f32 = flush).
fn guest_trans32(op: Trans, x: u32) -> Expect {
    let x = flush32(x);
    if is_nan32(x) {
        return Expect::Bits(x);
    }
    let xf = bf(x) as f64;
    if let Some(s) = op.special(xf) {
        return Expect::Bits(if s.is_nan() { DEFAULT_NAN32 } else { flush32(f32b(s as f32)) });
    }
    let r = op.eval(xf);
    let rf = r as f32;
    if rf as f64 == r || !rf.is_finite() || rf.abs() < f32::MIN_POSITIVE {
        Expect::Bits(flush32(f32b(rf)))
    } else {
        Expect::Ulp(f32b(rf), 1)
    }
}

// f16 helpers

fn ord16(x: u16) -> i64 {
    if x & 0x8000 != 0 {
        -((x & 0x7fff) as i64)
    } else {
        x as i64
    }
}

fn is_nan16(x: u16) -> bool {
    x & 0x7fff > 0x7c00
}

fn f16_to_f64(h: u16) -> f64 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = (h & 0x3ff) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 if m == 0.0 => s * f64::INFINITY,
        31 => f64::NAN,
        _ => s * (1024.0 + m) * 2f64.powi(e as i32 - 25),
    }
}

/// Round-to-nearest-even f64 → f16 with gradual underflow; NaN payload top bits kept and quieted.
fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7e00 | ((bits >> 42) & 0x1ff) as u16;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return sign | 0x7c00;
    }
    if ax == 0.0 {
        return sign;
    }
    let e_raw = ((bits >> 52) & 0x7ff) as i32;
    let (m, e) = if e_raw == 0 { (bits & ((1 << 52) - 1), -1074) } else { ((bits & ((1 << 52) - 1)) | (1 << 52), e_raw - 1075) };
    let ex = (ax.log2().floor() as i32).max(-14);
    let ex = if 2f64.powi(ex) > ax && ex > -14 { ex - 1 } else { ex };
    let ulp_e = ex - 10;
    let shift = e - ulp_e;
    let q: u64 = if shift >= 0 {
        m << shift
    } else {
        let s = (-shift) as u32;
        if s >= 64 {
            0
        } else {
            let (q, rem) = (m >> s, m & ((1u64 << s) - 1));
            let half = 1u64 << (s - 1);
            if rem > half || rem == half && q & 1 == 1 {
                q + 1
            } else {
                q
            }
        }
    };
    if ex == -14 && q < 1024 {
        return sign | q as u16;
    }
    let (ex, q) = if q >= 2048 { (ex + 1, q >> 1) } else { (ex, q) };
    if ex + 15 >= 31 {
        return sign | 0x7c00;
    }
    sign | (((ex + 15) as u16) << 10) | (q as u16 - 1024)
}

#[derive(Clone, Copy, Debug)]
enum Arith16 {
    Add,
    Mul,
    Fma,
    NMin,
    NMax,
}

impl Arith16 {
    const ALL: [Arith16; 5] = [Arith16::Add, Arith16::Mul, Arith16::Fma, Arith16::NMin, Arith16::NMax];

    fn name(self) -> &'static str {
        match self {
            Arith16::Add => "fadd16",
            Arith16::Mul => "fmul16",
            Arith16::Fma => "fma16",
            Arith16::NMin => "nmin16",
            Arith16::NMax => "nmax16",
        }
    }

    fn spirv(self) -> &'static str {
        match self {
            Arith16::Add => "%rh = OpFAdd %f16 %ha %hb\n",
            Arith16::Mul => "%rh = OpFMul %f16 %ha %hb\n",
            Arith16::Fma => "%rh = OpExtInst %f16 %glsl Fma %ha %hb %hc\n",
            Arith16::NMin => "%rh = OpExtInst %f16 %glsl NMin %ha %hb\n",
            Arith16::NMax => "%rh = OpExtInst %f16 %glsl NMax %ha %hb\n",
        }
    }

    /// Guest `v_add_f16`/`v_mul_f16`/`v_fma_f16`/`v_min_f16`/`v_max_f16` under guest MODE 0xc0 (f16 denormals kept) and IEEE_MODE=0.
    fn guest(self, a: u16, b: u16, c: u16) -> u16 {
        let (x, y, z) = (f16_to_f64(a), f16_to_f64(b), f16_to_f64(c));
        let first_nan = [a, b, c][..if matches!(self, Arith16::Fma) { 3 } else { 2 }].iter().copied().find(|&v| is_nan16(v));
        match self {
            Arith16::NMin | Arith16::NMax => {
                if is_nan16(a) && is_nan16(b) {
                    return a;
                }
                if is_nan16(a) {
                    return b;
                }
                if is_nan16(b) {
                    return a;
                }
                let less = x < y || x == y && a & 0x8000 > b & 0x8000;
                if less == matches!(self, Arith16::NMin) {
                    a
                } else {
                    b
                }
            }
            _ => {
                let invalid_product = matches!(self, Arith16::Fma) && !is_nan16(a) && !is_nan16(b) && (x * y).is_nan();
                if let Some(n) = first_nan.filter(|_| !invalid_product) {
                    return n;
                }
                let r = match self {
                    Arith16::Add => x + y,
                    Arith16::Mul => x * y,
                    _ => x * y + z,
                };
                if r.is_nan() {
                    return DEFAULT_NAN16;
                }
                if r == 0.0 {
                    let neg = match self {
                        Arith16::Add => x.is_sign_negative() && y.is_sign_negative(),
                        Arith16::Mul => x.is_sign_negative() != y.is_sign_negative(),
                        _ => {
                            let p = x * y;
                            if p == 0.0 && z == 0.0 {
                                p.is_sign_negative() && z.is_sign_negative()
                            } else {
                                false
                            }
                        }
                    };
                    return if neg { 0x8000 } else { 0 };
                }
                f64_to_f16(r)
            }
        }
    }
}

fn trans16_expect(op: Trans, x: u16) -> Expect {
    if is_nan16(x) {
        return Expect::Bits(x as u32);
    }
    let xf = f16_to_f64(x);
    if let Some(s) = op.special(xf) {
        return Expect::Bits(if s.is_nan() { DEFAULT_NAN16 } else { f64_to_f16(s) } as u32);
    }
    let r = op.eval(xf);
    let h = f64_to_f16(r);
    if f16_to_f64(h) == r {
        Expect::Bits(h as u32)
    } else {
        Expect::Ulp(h as u32, 1)
    }
}

// ---------------------------------------------------------------- inputs

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

fn edges32() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x007f_ffff, 0x8000_0001, 0x807f_ffff, 0x0080_0000, 0x8080_0000, 0x00c0_0000, 0x3f80_0000,
        0xbf80_0000, 0x4000_0000, 0x3f00_0000, 0x4080_0000, 0x3e80_0000, 0x4040_0000, 0x3dcc_cccd, 0x7f7f_ffff, 0xff7f_ffff, 0x7f80_0000,
        0xff80_0000, 0x7fc0_0000, 0x7fc0_1234, 0x7f80_0001, 0xffc0_0000, 0x7f00_0000, 0x4049_0fdb, 0xc049_0fdb, 0x477f_e000, 0x3727_c5ac,
        0x40ec_7326, 0x42f6_e979, 0x0d80_0000, 0x7280_0000, 0xc2fc_0000, 0xc300_0000, 0xc301_0000, 0xc315_0000, 0x42fe_0000, 0x4300_0000,
        0x7e80_0000, 0x0100_0000, 0x3f7f_ffff, 0x3f80_0001,
    ];
    let mut s = 0x5eed_u64;
    for _ in 0..80 {
        let mant = lcg(&mut s) & 0x007f_ffff;
        let exp = 1 + lcg(&mut s) % 254;
        let sign = (lcg(&mut s) & 1) << 31;
        v.push(sign | exp << 23 | mant);
    }
    for _ in 0..40 {
        let mant = lcg(&mut s) & 0x007f_ffff;
        let exp = 100 + lcg(&mut s) % 56;
        v.push(exp << 23 | mant);
    }
    v
}

fn pair_set32() -> Vec<u32> {
    vec![
        0x0000_0000, 0x8000_0000, 0x0000_0001, 0x807f_ffff, 0x0080_0000, 0x3f80_0000, 0xbf80_0000, 0x4040_0000, 0x3dcc_cccd, 0x7f7f_ffff,
        0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7fc0_1234, 0xffc0_0000, 0x0d80_0000, 0x1f80_0000, 0x2080_0000, 0xc049_0fdb, 0x5f00_0000, 0x7f80_0001,
    ]
}

fn edges16() -> Vec<u16> {
    let mut v: Vec<u16> = vec![
        0x0000, 0x8000, 0x0001, 0x03ff, 0x8001, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x4000, 0x3800, 0x4400, 0x3400, 0x4200, 0x2e66,
        0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7e12, 0x7c01, 0xfe00, 0x5640, 0x1400, 0x4b00, 0xcb00, 0x4c00, 0xcc80, 0xce00, 0x3bff, 0x3c01,
    ];
    let mut s = 0xf16_u64;
    for _ in 0..48 {
        let mant = (lcg(&mut s) & 0x3ff) as u16;
        let exp = (1 + lcg(&mut s) % 30) as u16;
        let sign = ((lcg(&mut s) & 1) as u16) << 15;
        v.push(sign | exp << 10 | mant);
    }
    v
}

fn pair_set16() -> Vec<u16> {
    vec![
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x3c00, 0xbc00, 0x4200, 0x2e66, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7e12, 0xfe00, 0x1400, 0x5640,
        0x0200, 0xb555, 0x6400, 0x7c01,
    ]
}

fn cvt_inputs() -> Vec<u32> {
    let mut v = edges32();
    v.extend([
        0x477f_efff, 0x477f_f000, 0x477f_f001, 0x3380_0000, 0x3300_0000, 0x3300_0001, 0x3340_0000, 0x3f80_1000, 0x3f80_3000, 0x3f80_1001,
        0x3800_0000, 0x3880_0000, 0x387f_e000, 0x387f_f000, 0xb380_0000, 0xb300_0000, 0x3280_0000,
    ]);
    v
}

// ---------------------------------------------------------------- Vulkan harness

static VVL_MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn vvl_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    if !data.is_null() && !unsafe { (*data).p_message }.is_null() {
        let msg = unsafe { CStr::from_ptr((*data).p_message) }.to_string_lossy().into_owned();
        if let Ok(mut v) = VVL_MESSAGES.lock() {
            v.push(format!("{severity:?}: {msg}"));
        }
    }
    vk::FALSE
}

fn take_vvl() -> Vec<String> {
    VVL_MESSAGES.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    device: ash::Device,
    exec: ash::khr::pipeline_executable_properties::Device,
    queue: vk::Queue,
    name: String,
    driver_info: String,
    float_controls: vk::PhysicalDeviceFloatControlsProperties<'static>,
    shader_float64: bool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u32,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

struct Run {
    out: Vec<u32>,
    isa: String,
}

impl Gpu {
    fn open() -> Result<Gpu, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("vulkan loader: {e}"))?;
        let layers = unsafe { entry.enumerate_instance_layer_properties() }.map_err(|e| e.to_string())?;
        let vvl = layers.iter().any(|l| unsafe { CStr::from_ptr(l.layer_name.as_ptr()) } == c"VK_LAYER_KHRONOS_validation");
        let layer_names = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let ext_names = [vk::EXT_DEBUG_UTILS_NAME.as_ptr()];
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let mut ici = vk::InstanceCreateInfo::default().application_info(&app);
        if vvl {
            ici = ici.enabled_layer_names(&layer_names).enabled_extension_names(&ext_names);
        }
        let instance = unsafe { entry.create_instance(&ici, None) }.map_err(|e| format!("create_instance: {e}"))?;
        let debug = if vvl {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL)
                .pfn_user_callback(Some(vvl_callback));
            let m = unsafe { du.create_debug_utils_messenger(&info, None) }.map_err(|e| format!("debug messenger: {e}"))?;
            Some((du, m))
        } else {
            None
        };
        let pd = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|&pd| {
                let p = unsafe { instance.get_physical_device_properties(pd) };
                p.vendor_id == 0x1002 && p.device_type != vk::PhysicalDeviceType::CPU
            })
            .ok_or("no AMD (RADV) physical device")?;
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
        let mut fc = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut fc).push_next(&mut drv);
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let driver_info = unsafe { CStr::from_ptr(drv.driver_info.as_ptr()) }.to_string_lossy().into_owned();
        let float_controls = vk::PhysicalDeviceFloatControlsProperties {
            p_next: std::ptr::null_mut(),
            _marker: std::marker::PhantomData,
            ..fc
        };
        let mut q12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut qf = vk::PhysicalDeviceFeatures2::default().push_next(&mut q12);
        unsafe { instance.get_physical_device_features2(pd, &mut qf) };
        let shader_float64 = qf.features.shader_float64 == vk::TRUE;
        if q12.shader_float16 != vk::TRUE {
            return Err(format!("{name}: shaderFloat16 unsupported"));
        }
        let qfi = unsafe { instance.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or("no compute queue")? as u32;
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfi).queue_priorities(&prio)];
        let exts = [vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME.as_ptr()];
        let mut exec_feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true);
        let mut feats = vk::PhysicalDeviceFeatures2::default()
            .features(vk::PhysicalDeviceFeatures::default().shader_float64(shader_float64))
            .push_next(&mut v12)
            .push_next(&mut exec_feat);
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&exts).push_next(&mut feats);
        let device = unsafe { instance.create_device(pd, &dci, None) }.map_err(|e| format!("create_device: {e}"))?;
        let exec = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(qfi, 0) };

        let bind = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_layout = unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bind), None) }
            .map_err(|e| e.to_string())?;
        let sls = [set_layout];
        let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls), None) }.map_err(|e| e.to_string())?;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
        let pool = unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) }
            .map_err(|e| e.to_string())?;
        let set = unsafe { device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sls)) }
            .map_err(|e| e.to_string())?[0];
        let bytes = (BUF_WORDS * 4) as u64;
        let buffer = unsafe {
            device.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None)
        }
        .map_err(|e| e.to_string())?;
        let req = unsafe { device.get_buffer_memory_requirements(buffer) };
        let mp = unsafe { instance.get_physical_device_memory_properties(pd) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mti = (0..mp.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && mp.memory_types[i as usize].property_flags.contains(want))
            .ok_or("no host-visible coherent memory")?;
        let memory = unsafe { device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mti), None) }
            .map_err(|e| e.to_string())?;
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| e.to_string())?;
        let mapped = unsafe { device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()) }.map_err(|e| e.to_string())? as *mut u32;
        let bi = [vk::DescriptorBufferInfo::default().buffer(buffer).offset(0).range(bytes)];
        let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi);
        unsafe { device.update_descriptor_sets(&[write], &[]) };
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qfi).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|e| e.to_string())?;
        let cmd = unsafe {
            device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(1))
        }
        .map_err(|e| e.to_string())?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| e.to_string())?;
        Ok(Gpu {
            _entry: entry,
            instance,
            debug,
            device,
            exec,
            queue,
            name,
            driver_info,
            float_controls,
            shader_float64,
            set_layout,
            layout,
            pool,
            set,
            buffer,
            memory,
            mapped,
            cmd_pool,
            cmd,
            fence,
        })
    }

    fn make_pipeline(&self, words: &[u32]) -> Result<(vk::ShaderModule, vk::Pipeline), String> {
        let d = &self.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }.map_err(|e| format!("shader module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR)
            .stage(stage)
            .layout(self.layout);
        match unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) } {
            Ok(p) => Ok((module, p[0])),
            Err((_, e)) => {
                unsafe { d.destroy_shader_module(module, None) };
                Err(format!("create_compute_pipelines: {e}"))
            }
        }
    }

    fn assembly(&self, pipeline: vk::Pipeline) -> Result<String, String> {
        let execs = unsafe { self.exec.get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline)) }.map_err(|e| e.to_string())?;
        let mut text = String::new();
        for i in 0..execs.len() {
            let ei = vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(i as u32);
            let mut irs = unsafe { self.exec.get_pipeline_executable_internal_representations(&ei) }.map_err(|e| e.to_string())?;
            let mut storage: Vec<Vec<u8>> = irs.iter().map(|ir| vec![0u8; ir.data_size]).collect();
            for (ir, buf) in irs.iter_mut().zip(storage.iter_mut()) {
                ir.p_data = buf.as_mut_ptr() as *mut c_void;
            }
            let mut count = irs.len() as u32;
            let r = unsafe { (self.exec.fp().get_pipeline_executable_internal_representations_khr)(self.device.handle(), &ei, &mut count, irs.as_mut_ptr()) };
            if r != vk::Result::SUCCESS {
                return Err(format!("internal representations: {r:?}"));
            }
            for (ir, buf) in irs.iter().zip(&storage) {
                let name = unsafe { CStr::from_ptr(ir.name.as_ptr()) }.to_string_lossy();
                if ir.is_text == vk::TRUE && name.contains("Assembly") {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    text.push_str(&String::from_utf8_lossy(&buf[..end]));
                }
            }
        }
        if text.is_empty() {
            Err("no Assembly internal representation".into())
        } else {
            Ok(text)
        }
    }

    fn run(&self, words: &[u32], rows: &[[u32; 3]]) -> Result<Run, String> {
        assert!(rows.len() <= LANES as usize, "{} rows exceed {LANES} lanes", rows.len());
        let (module, pipeline) = self.make_pipeline(words)?;
        let isa = self.assembly(pipeline);
        let d = &self.device;
        let buf = unsafe { std::slice::from_raw_parts_mut(self.mapped, BUF_WORDS) };
        buf.fill(0);
        let n = LANES as usize;
        for (i, r) in rows.iter().enumerate() {
            buf[i] = r[0];
            buf[n + i] = r[1];
            buf[2 * n + i] = r[2];
        }
        let res = unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .and_then(|_| d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)))
                .map(|_| {
                    d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
                    d.cmd_dispatch(self.cmd, LANES / GROUP, 1, 1);
                    let barrier = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                    d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                })
                .and_then(|_| d.end_command_buffer(self.cmd))
                .and_then(|_| d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[self.cmd])], self.fence))
                .and_then(|_| d.wait_for_fences(&[self.fence], true, FENCE_NS))
                .and_then(|_| d.reset_fences(&[self.fence]))
        };
        unsafe {
            d.destroy_pipeline(pipeline, None);
            d.destroy_shader_module(module, None);
        }
        res.map_err(|e| format!("dispatch: {e}"))?;
        let out = buf[3 * n..3 * n + rows.len()].to_vec();
        Ok(Run { out, isa: isa? })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.cmd_pool, None);
            d.unmap_memory(self.memory);
            d.destroy_buffer(self.buffer, None);
            d.free_memory(self.memory, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_device(None);
            if let Some((du, m)) = self.debug.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

// ---------------------------------------------------------------- ISA analysis

/// ACO disassembly lines that are instructions (`v_*`, `s_*`, memory ops), with the trailing encoding comment removed.
fn isa_lines(asm: &str) -> Vec<String> {
    asm.lines()
        .map(|l| l.split(" ;").next().unwrap_or("").trim().to_owned())
        .filter(|l| {
            let m = l.split_whitespace().next().unwrap_or("");
            m.contains('_') && m.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && !m.ends_with(':')
        })
        .collect()
}

/// Mnemonic without its encoding suffix (`_e32`, `_e64`, `_sdwa`, `_dpp`).
fn mnemonic(line: &str) -> &str {
    let m = line.split_whitespace().next().unwrap_or("");
    ["_e32", "_e64", "_sdwa", "_dpp"].iter().find_map(|s| m.strip_suffix(s)).unwrap_or(m)
}

/// Addressing, memory and f16 output-packing ops that differ from the baseline only because the probe reads `b`/`c`.
fn is_plumbing(m: &str) -> bool {
    m.starts_with("buffer_") || m.starts_with("s_") || matches!(m, "v_add_nc_u32" | "v_mov_b32")
}

fn mnemonics(asm: &str) -> BTreeMap<String, i32> {
    let mut m = BTreeMap::new();
    for l in isa_lines(asm) {
        *m.entry(mnemonic(&l).to_owned()).or_insert(0) += 1;
    }
    m
}

/// Mnemonic multiset of `probe` minus the passthrough `baseline` compiled under the same modes: the probe body's own ops.
fn body_ops(probe: &str, baseline: &str) -> BTreeMap<String, i32> {
    let mut d = mnemonics(probe);
    for (k, n) in mnemonics(baseline) {
        *d.entry(k).or_insert(0) -= n;
    }
    d.retain(|k, n| *n != 0 && !is_plumbing(k));
    d
}

fn fmt_ops(ops: &BTreeMap<String, i32>) -> String {
    ops.iter().map(|(k, n)| if *n == 1 { k.clone() } else { format!("{k}x{n}") }).collect::<Vec<_>>().join(" ")
}

/// Body lines: the probe's ISA lines whose mnemonic the baseline lacks or has fewer of.
fn body_lines(probe: &str, ops: &BTreeMap<String, i32>) -> Vec<String> {
    isa_lines(probe)
        .into_iter()
        .filter(|l| ops.get(mnemonic(l)).is_some_and(|n| *n > 0))
        .collect()
}

const FIXUP_OPS: [&str; 11] = [
    "v_mul_f32",
    "v_cmp_class_f32",
    "v_cmp_class_f16",
    "v_ldexp_f32",
    "v_frexp_mant_f32",
    "v_div_scale_f32",
    "v_div_fmas_f32",
    "v_div_fixup_f32",
    "v_cndmask_b32",
    "v_cmp_gt_f32",
    "v_cmp_lt_f32",
];

// ---------------------------------------------------------------- probe driver

struct Outcome {
    name: String,
    modes: String,
    ops: BTreeMap<String, i32>,
    lines: Vec<String>,
    rows: usize,
    exact_rows: usize,
    bad: Vec<String>,
}

impl Outcome {
    fn ok(&self) -> bool {
        self.bad.is_empty()
    }

    fn print(&self) {
        println!(
            "PROBE {:<16} [{}] body_ops={{{}}} rows={} exact_rows={} mismatches={}",
            self.name,
            self.modes,
            fmt_ops(&self.ops),
            self.rows,
            self.exact_rows,
            self.bad.len()
        );
        for l in &self.lines {
            println!("    | {l}");
        }
        for b in self.bad.iter().take(12) {
            println!("    ! {b}");
        }
    }
}

struct Prober<'g> {
    gpu: &'g Gpu,
    baselines: BTreeMap<String, String>,
}

impl Prober<'_> {
    fn baseline(&mut self, m: &Modes) -> String {
        let key = m.label();
        if let Some(b) = self.baselines.get(&key) {
            return b.clone();
        }
        let words = assemble(&module_text(m, "%r = OpCopyObject %u32 %a\n")).expect("baseline assembles");
        let run = self.gpu.run(&words, &[[0, 0, 0]]).expect("baseline pipeline");
        self.baselines.insert(key, run.isa.clone());
        run.isa
    }

    fn probe(&mut self, name: &str, m: &Modes, body: &str, rows: &[[u32; 3]], expect: &dyn Fn(&[u32; 3]) -> Expect, half: bool) -> Outcome {
        let text = module_text(m, body);
        let words = assemble(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        if let Err(e) = spirv_val(&words) {
            panic!("{name}: spirv-val: {e}");
        }
        let base = self.baseline(m);
        let run = self.gpu.run(&words, rows).unwrap_or_else(|e| panic!("{name}: {e}"));
        let ops = body_ops(&run.isa, &base);
        let lines = body_lines(&run.isa, &ops);
        let mut bad = Vec::new();
        let mut exact_rows = 0;
        for (row, &got) in rows.iter().zip(&run.out) {
            let e = expect(row);
            if matches!(e, Expect::Bits(_) | Expect::AnyNan) {
                exact_rows += 1;
            }
            if !e.accepts(got, half) {
                bad.push(format!("in={:08x},{:08x},{:08x} expect={e:x?} got={got:08x}", row[0], row[1], row[2]));
            }
        }
        Outcome { name: name.into(), modes: m.label(), ops, lines, rows: rows.len(), exact_rows, bad }
    }
}

fn cross2(set: &[u32]) -> Vec<[u32; 3]> {
    set.iter().flat_map(|&a| set.iter().map(move |&b| [a, b, 0])).collect()
}

fn cross3(set: &[u32], cs: &[u32]) -> Vec<[u32; 3]> {
    set.iter().flat_map(|&a| set.iter().flat_map(move |&b| cs.iter().map(move |&c| [a, b, c]))).collect()
}

const MULZ_MIN: &str = "%aa = OpExtInst %f32 %glsl FAbs %fa
%ab = OpExtInst %f32 %glsl FAbs %fb
%mn = OpExtInst %f32 %glsl FMin %aa %ab
%z = OpFOrdEqual %bool %mn %f0
%p = OpFMul %f32 %fa %fb
%rf = OpSelect %f32 %z %f0 %p
";

const MULZ_SEL2: &str = "%za = OpFOrdEqual %bool %fa %f0
%zb = OpFOrdEqual %bool %fb %f0
%sa = OpSelect %f32 %zb %f0 %fa
%sb = OpSelect %f32 %za %f0 %fb
%rf = OpFMul %f32 %sa %sb
";

const MULZ_OR: &str = "%za = OpFOrdEqual %bool %fa %f0
%zb = OpFOrdEqual %bool %fb %f0
%z = OpLogicalOr %bool %za %zb
%p = OpFMul %f32 %fa %fb
%rf = OpSelect %f32 %z %f0 %p
";

const FMAZ_SEL2: &str = "%za = OpFOrdEqual %bool %fa %f0
%zb = OpFOrdEqual %bool %fb %f0
%sa = OpSelect %f32 %zb %f0 %fa
%sb = OpSelect %f32 %za %f0 %fb
%rf = OpExtInst %f32 %glsl Fma %sa %sb %fc
";

const FMAZ_MIN: &str = "%aa = OpExtInst %f32 %glsl FAbs %fa
%ab = OpExtInst %f32 %glsl FAbs %fb
%mn = OpExtInst %f32 %glsl FMin %aa %ab
%z = OpFOrdEqual %bool %mn %f0
%sa = OpSelect %f32 %z %f0 %fa
%sb = OpSelect %f32 %z %f0 %fb
%rf = OpExtInst %f32 %glsl Fma %sa %sb %fc
";

/// One VVL/RADV row of the item-3 float-controls matrix.
struct FcRow {
    modes: String,
    spirv_val: String,
    vvl: Vec<String>,
    pipeline: String,
}

fn float_controls_matrix(gpu: &Gpu) -> Vec<FcRow> {
    let mut variants = Vec::new();
    for m32 in [Den::Ftz, Den::Preserve] {
        for (m16, m64, cap64) in [
            (None, None, false),
            (None, None, true),
            (Some(Den::Preserve), None, false),
            (Some(Den::Preserve), None, true),
            (Some(Den::Preserve), Some(Den::Preserve), false),
            (Some(Den::Preserve), Some(Den::Preserve), true),
            (Some(Den::Ftz), None, false),
            (None, Some(Den::Preserve), true),
            (Some(Den::Preserve), Some(Den::Ftz), true),
            (Some(Den::Ftz), Some(Den::Preserve), true),
        ] {
            variants.push(Modes { m32: Some(m32), m16, m64, cap16: true, cap64 });
        }
    }
    let body = f16_body("%rh = OpFAdd %f16 %ha %hb\n");
    let control = module_text(&Modes::f32_only(Den::Ftz), &body).replacen("OpCapability Shader\n", "OpCapability Shader\nOpCapability StorageImageMultisample\n", 1);
    let mut texts = vec![("CONTROL:unenabled-cap".to_owned(), control)];
    texts.extend(variants.iter().filter(|m| !m.cap64 || gpu.shader_float64).map(|m| (m.label(), module_text(m, &body))));
    let mut rows = Vec::new();
    for (label, text) in texts {
        let words = assemble(&text).expect("fc variant assembles");
        let sv = match spirv_val(&words) {
            Ok(()) => "ok".to_owned(),
            Err(e) => e.lines().next().unwrap_or("").to_owned(),
        };
        take_vvl();
        let pipeline = match gpu.make_pipeline(&words) {
            Ok((module, p)) => {
                unsafe {
                    gpu.device.destroy_pipeline(p, None);
                    gpu.device.destroy_shader_module(module, None);
                }
                "ok".to_owned()
            }
            Err(e) => e,
        };
        let vvl = take_vvl()
            .into_iter()
            .map(|s| {
                s.split_once("VUID").map_or_else(|| s.chars().take(200).collect(), |(_, t)| format!("VUID{}", t.chars().take(160).collect::<String>()))
            })
            .collect();
        rows.push(FcRow { modes: label, spirv_val: sv, vvl, pipeline });
    }
    rows
}

#[test]
fn guest_models_pin_known_bit_patterns() {
    assert_eq!(guest_mul_legacy(0, 0x7f80_0000, true), 0, "0*inf = +0");
    assert_eq!(guest_mul_legacy(0x8000_0000, 0x7fc0_0000, true), 0, "-0*NaN = +0");
    assert_eq!(guest_mul_legacy(0x0000_0001, 0x7f80_0000, true), 0, "FTZ denorm*inf = +0");
    assert_eq!(guest_mul_legacy(0x0000_0001, 0x7f80_0000, false), 0x7f80_0000, "preserve: denorm*inf = inf");
    assert_eq!(guest_mul_legacy(0xbf80_0000, 0x4000_0000, true), 0xc000_0000);
    assert_eq!(guest_fma_legacy(0, 0x7f80_0000, 0x3f80_0000, true), 0x3f80_0000, "c survives a zero product");
    assert_eq!(guest_fma_legacy(0x8000_0000, 0x3f80_0000, 0x8000_0000, true), 0, "+0 product + -0 = +0");
    assert_eq!(guest_fma_legacy(0x3f80_0000, 0x0080_0000, 0x8080_0000, true), 0, "exact cancel");
    assert_eq!(f64_to_f16(65504.0), 0x7bff);
    assert_eq!(f64_to_f16(65520.0), 0x7c00, "tie at max rounds to inf");
    assert_eq!(f64_to_f16(65519.99), 0x7bff);
    assert_eq!(f64_to_f16(2f64.powi(-24)), 0x0001);
    assert_eq!(f64_to_f16(2f64.powi(-25)), 0x0000, "tie to even zero");
    assert_eq!(f64_to_f16(1.5 * 2f64.powi(-24)), 0x0002, "tie to even 2");
    assert_eq!(f64_to_f16(1.0 + 2f64.powi(-11)), 0x3c00, "tie to even 1.0");
    assert_eq!(f64_to_f16(1.0 + 3.0 * 2f64.powi(-11)), 0x3c02, "tie up to even");
    assert_eq!(f64_to_f16(2f64.powi(-14)), 0x0400);
    assert_eq!(f64_to_f16(2f64.powi(-14) - 2f64.powi(-25)), 0x0400, "rounds up into the normal range");
    assert_eq!(f64_to_f16(-0.1), 0xae66);
    for h in [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x8001, 0xb555] {
        assert_eq!(f64_to_f16(f16_to_f64(h)), h, "{h:#06x} round-trips");
    }
    assert_eq!(Arith16::Add.guest(0x8000, 0x8000, 0), 0x8000);
    assert_eq!(Arith16::Add.guest(0x8000, 0x0000, 0), 0x0000);
    assert_eq!(Arith16::NMin.guest(0x8000, 0x0000, 0), 0x8000);
    assert_eq!(Arith16::NMax.guest(0x7e00, 0x3c00, 0), 0x3c00);
    assert!(matches!(guest_trans32(Trans::Rcp, 0x0000_0001), Expect::Bits(0x7f80_0000)), "FTZ: rcp(denorm) = +inf");
    assert!(matches!(guest_trans32(Trans::Exp2, 0xc2fe_0000), Expect::Bits(0)), "FTZ: exp2(-127) flushes to +0");
    assert!(matches!(guest_trans32(Trans::Log2, 0x8000_0000), Expect::Bits(0xff80_0000)));
    assert!(matches!(guest_trans32(Trans::Sqrt, 0x8000_0001), Expect::Bits(0x8000_0000)));
}

#[test]
#[ignore = "needs a RADV (AMD) Vulkan device and spirv-as/spirv-val on PATH"]
fn radv_isa_probe() {
    let gpu = Gpu::open().unwrap_or_else(|e| panic!("{e}"));
    let fc = &gpu.float_controls;
    println!(
        "DEVICE {} driver={} denormBehaviorIndependence={:?} preserve16/32/64={}/{}/{} ftz16/32/64={}/{}/{} shaderFloat64={} vvl={}",
        gpu.name,
        gpu.driver_info,
        fc.denorm_behavior_independence,
        fc.shader_denorm_preserve_float16,
        fc.shader_denorm_preserve_float32,
        fc.shader_denorm_preserve_float64,
        fc.shader_denorm_flush_to_zero_float16,
        fc.shader_denorm_flush_to_zero_float32,
        fc.shader_denorm_flush_to_zero_float64,
        gpu.shader_float64,
        gpu.debug.is_some()
    );
    take_vvl();
    let mut p = Prober { gpu: &gpu, baselines: BTreeMap::new() };
    let ftz = Modes::f32_only(Den::Ftz);
    let pres = Modes::f32_only(Den::Preserve);

    println!("\n== item 1: legacy mul / fma (fmulz / ffmaz)");
    let pairs = cross2(&pair_set32());
    let fma_set: Vec<u32> = vec![0x0000_0000, 0x8000_0000, 0x0000_0001, 0x3f80_0000, 0xbfc0_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f7f_ffff, 0x0d80_0000];
    let cs: Vec<u32> = vec![0x0000_0000, 0x8000_0000, 0x3f80_0000, 0x8000_0001, 0x7fc0_1234, 0xff80_0000, 0x7f7f_ffff, 0x0080_0000, 0x4049_0fdb, 0x7f80_0001];
    let triples = cross3(&fma_set, &cs);
    let mut item1 = Vec::new();
    for (m, ftz_on) in [(&ftz, true), (&pres, false)] {
        for (name, body) in [("mulz_min", MULZ_MIN), ("mulz_sel2", MULZ_SEL2), ("mulz_or", MULZ_OR)] {
            let o = p.probe(name, m, &f32_body(body), &pairs, &|r| Expect::Bits(guest_mul_legacy(r[0], r[1], ftz_on)), false);
            o.print();
            item1.push(o);
        }
        for (name, body) in [("fmaz_sel2", FMAZ_SEL2), ("fmaz_min", FMAZ_MIN)] {
            let o = p.probe(name, m, &f32_body(body), &triples, &|r| Expect::Bits(guest_fma_legacy(r[0], r[1], r[2], ftz_on)), false);
            o.print();
            item1.push(o);
        }
    }

    println!("\n== item 2: f32 transcendentals");
    let unary: Vec<[u32; 3]> = edges32().into_iter().map(|x| [x, 0, 0]).collect();
    let mut item2 = Vec::new();
    for (m, label) in [(&ftz, "ftz"), (&pres, "preserve")] {
        for op in Trans::ALL {
            let body = f32_body(&op.spirv("%f32", "%fa", "%f1", "%rf"));
            let o = if label == "ftz" {
                p.probe(op.name(), m, &body, &unary, &|r| guest_trans32(op, r[0]), false)
            } else {
                p.probe(op.name(), m, &body, &[], &|_| Expect::AnyNan, false)
            };
            o.print();
            item2.push((label, op, o));
        }
    }

    println!("\n== item 3a: 32_BIT_ONLY float-controls matrix (f16 add body)");
    let fc_rows = float_controls_matrix(&gpu);
    for r in &fc_rows {
        println!("FC {:<22} spirv-val={} pipeline={} vvl={}", r.modes, r.spirv_val, r.pipeline, if r.vvl.is_empty() { "clean".into() } else { r.vvl.join(" || ") });
    }

    println!("\n== item 3b: bare f16 under FTZ32-only");
    let pairs16: Vec<u32> = pair_set16().into_iter().map(u32::from).collect();
    let p16 = cross2(&pairs16);
    let fma16_set: Vec<u32> = vec![0x0000, 0x8000, 0x0001, 0x3c00, 0xbe00, 0x7c00, 0x7e00, 0x7bff, 0x1400, 0x0400];
    let cs16: Vec<u32> = vec![0x0000, 0x8000, 0x3c00, 0x8001, 0x7e12, 0xfc00, 0x7bff, 0x0400, 0x4248, 0x7c01];
    let t16 = cross3(&fma16_set, &cs16);
    let mut item3 = Vec::new();
    for op in Arith16::ALL {
        let rows = if matches!(op, Arith16::Fma) { &t16 } else { &p16 };
        let o = p.probe(op.name(), &ftz, &f16_body(op.spirv()), rows, &|r| Expect::Bits(op.guest(r[0] as u16, r[1] as u16, r[2] as u16) as u32), true);
        o.print();
        item3.push(o);
    }
    let cvt_rows: Vec<[u32; 3]> = cvt_inputs().into_iter().map(|x| [x, 0, 0]).collect();
    let o = p.probe("fconvert_f32_f16", &ftz, &f16_body("%rh = OpFConvert %f16 %fa\n"), &cvt_rows, &|r| {
        let x = flush32(r[0]);
        Expect::Bits(if is_nan32(x) { (((x >> 16) & 0x8000) | 0x7e00 | ((x >> 13) & 0x1ff)) as u32 } else { f64_to_f16(bf(x) as f64) as u32 })
    }, true);
    o.print();
    item3.push(o);
    let unary16: Vec<[u32; 3]> = edges16().into_iter().map(|x| [x as u32, 0, 0]).collect();
    let mut trans16 = Vec::new();
    for op in Trans::ALL {
        let body = f16_body(&op.spirv("%f16", "%ha", "%h1", "%rh"));
        let o = p.probe(&format!("{}16", op.name()), &ftz, &body, &unary16, &|r| trans16_expect(op, r[0] as u16), true);
        o.print();
        let native = o.ops.contains_key(op.native16());
        let widened = o.ops.contains_key(op.native32());
        let cr = unary16
            .iter()
            .zip(0..)
            .filter(|(r, _)| matches!(trans16_expect(op, r[0] as u16), Expect::Ulp(..)))
            .count();
        trans16.push((op, native, widened, cr, o));
    }
    println!("VVL messages outside the FC matrix: {:?}", take_vvl());

    println!("\n== VERDICTS");
    let has = |o: &Outcome, op: &str| o.ops.contains_key(op);
    for o in &item1 {
        let legacy = if o.name.starts_with("mulz") {
            "v_mul_legacy_f32"
        } else if has(o, "v_fmac_legacy_f32") {
            "v_fmac_legacy_f32"
        } else {
            "v_fma_legacy_f32"
        };
        println!(
            "ITEM1 {:<10} [{}] {} isa={} bits={}/{}",
            o.name,
            o.modes,
            if has(o, legacy) && o.ok() { "GO" } else { "NO-GO" },
            if has(o, legacy) { legacy } else { "no legacy op" },
            o.rows - o.bad.len(),
            o.rows
        );
    }
    for (label, op, o) in &item2 {
        let single = o.ops.get(op.native32()) == Some(&1);
        let fixups: Vec<&str> = FIXUP_OPS.iter().copied().filter(|f| has(o, f)).collect();
        let extra: i32 = o.ops.iter().filter(|(k, _)| k.as_str() != op.native32()).map(|(_, n)| n.abs()).sum();
        println!(
            "ITEM2 {:<5} [{label}] {} single_{}={single} extra_ops={extra} fixups={fixups:?} rows={} exact_rows={} mismatches={}",
            op.name(),
            if *label == "ftz" && single && extra == 0 && o.ok() { "GO" } else if *label == "ftz" { "NO-GO" } else { "INFO" },
            op.native32(),
            o.rows,
            o.exact_rows,
            o.bad.len()
        );
    }
    for o in &item3 {
        println!("ITEM3 {:<16} {} body_ops={{{}}} mismatches={}/{}", o.name, if o.ok() { "BIT-EXACT" } else { "DIFF" }, fmt_ops(&o.ops), o.bad.len(), o.rows);
    }
    for (op, native, widened, inexact, o) in &trans16 {
        println!(
            "ITEM3 {:<5}16 lowering={} rows={} inexact_rows(1ulp-checked)={inexact} mismatches={}",
            op.name(),
            if *native { "native f16" } else if *widened { "f32-widened" } else { "other" },
            o.rows,
            o.bad.len()
        );
    }

    let mut regressions = Vec::new();
    let mut pin = |ok: bool, what: String| {
        if !ok {
            regressions.push(what);
        }
    };
    pin(fc_rows.first().is_some_and(|r| r.vvl.iter().any(|v| v.contains("08740"))) || gpu.debug.is_none(), "VVL liveness control did not fire".into());
    for r in fc_rows.iter().skip(1) {
        pin(r.pipeline == "ok" && r.spirv_val == "ok", format!("FC {}: spirv-val={} pipeline={}", r.modes, r.spirv_val, r.pipeline));
    }
    for o in item1.iter().filter(|o| o.modes == "FTZ32" || o.modes == "P32") {
        if o.name == "mulz_min" || o.name == "mulz_or" {
            pin(
                has(o, "v_mul_legacy_f32") && o.ops.len() == 1 && o.ok(),
                format!("item1 {} [{}+SZINP32]: ops={{{}}} mismatches={}", o.name, o.modes, fmt_ops(&o.ops), o.bad.len()),
            );
        } else if o.name == "fmaz_sel2" || o.name == "mulz_sel2" {
            let folded = has(o, "v_mul_legacy_f32") || has(o, "v_fma_legacy_f32") || has(o, "v_fmac_legacy_f32");
            pin(!folded, format!("item1 {} [{}] unexpectedly folded under SZINP32: ops={{{}}}", o.name, o.modes, fmt_ops(&o.ops)));
        }
    }
    for (label, op, o) in item2.iter().filter(|(l, ..)| *l == "ftz") {
        pin(o.ops.len() == 1 && o.ops.get(op.native32()) == Some(&1) && o.ok(), format!("item2 {} [{label}]: ops={{{}}}", op.name(), fmt_ops(&o.ops)));
    }
    for o in &item3 {
        pin(o.ops.len() == 1 && o.ok(), format!("item3 {}: ops={{{}}} mismatches={}", o.name, fmt_ops(&o.ops), o.bad.len()));
    }
    for (op, native, _, _, o) in &trans16 {
        pin(*native && o.ok(), format!("item3 {}16: native={native} mismatches={}", op.name(), o.bad.len()));
    }
    assert!(regressions.is_empty(), "RADV ISA facts regressed:\n{}", regressions.join("\n"));
    drop(p);
    drop(gpu);
}
