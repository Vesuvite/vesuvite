#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
//! Measures where the RTX 4090 and RADV give different bits for one operation: filter weights, texel choice, LOD
//! weights, texel decode, image stores and f32 maths. It reports hardware behaviour and asserts only its own controls.
//! Run: `cargo test --profile gpu-test -p vesuvite-gpu-vk --test nv_sampler_parity_probe -- --ignored --nocapture --test-threads=1`.

#[allow(dead_code)]
#[path = "shader_math_oracle/gpu.rs"]
mod gpu;
#[path = "nv_sampler_parity_probe/kernels.rs"]
mod kernels;
#[path = "nv_sampler_parity_probe/models.rs"]
mod models;

use std::sync::MutexGuard;

use ash::vk;
use gpu::{Gpu, JobImage, JobSampler, VENDOR_AMD, VENDOR_NVIDIA};
use kernels::{FETCH, GATHER_RED, Modes, SAMPLE_LZ, SIN_HOST, SIN_POLY, STORE, alu, compile, compile_math, image, run, sampler};
use models::{Delta, Offset, Rng};

type Row = [u32; 4];
const LINEAR: vk::Filter = vk::Filter::LINEAR;
const NEAREST: vk::Filter = vk::Filter::NEAREST;
const MIP_NEAREST: vk::SamplerMipmapMode = vk::SamplerMipmapMode::NEAREST;

struct Pair<'h> {
    nv: MutexGuard<'h, Gpu>,
    amd: MutexGuard<'h, Gpu>,
}

impl Pair<'_> {
    fn both(&mut self, spirv: &[u8], rows: &[Row], img: Option<&JobImage>, smp: JobSampler) -> [kernels::Output; 2] {
        let nv = run(&mut self.nv, spirv, rows, img, smp).unwrap_or_else(|e| panic!("RTX 4090: {e}"));
        let amd = run(&mut self.amd, spirv, rows, img, smp).unwrap_or_else(|e| panic!("RADV: {e}"));
        [nv, amd]
    }

    /// One maths statement per GPU, each under that host's production f32 modes; returns the first result column of each.
    fn math(&mut self, nv: &str, amd: &str, rows: &[Row]) -> [Vec<u32>; 2] {
        let smp = sampler(NEAREST, MIP_NEAREST);
        let nv = run(&mut self.nv, &compile_math(nv, Modes::Nvidia), rows, None, smp).unwrap_or_else(|e| panic!("RTX 4090: {e}"));
        let amd = run(&mut self.amd, &compile_math(amd, Modes::Radv), rows, None, smp).unwrap_or_else(|e| panic!("RADV: {e}"));
        [column(&nv.rows, 0), column(&amd.rows, 0)]
    }
}

fn open() -> Pair<'static> {
    let host = gpu::host();
    let (mut nv, mut amd) = (None, None);
    for g in host.gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner())) {
        match g.info.vendor {
            VENDOR_NVIDIA => nv = Some(g),
            VENDOR_AMD => amd = Some(g),
            _ => {}
        }
    }
    let need = |g: Option<MutexGuard<'static, Gpu>>, name: &str| g.unwrap_or_else(|| panic!("no {name}; skipped: {:?}", host.skipped));
    let pair = Pair { nv: need(nv, "NVIDIA GPU"), amd: need(amd, "RADV GPU") };
    println!("4090: {}\nRADV: {}", pair.nv.info.label(), pair.amd.info.label());
    println!("optional features the kernels use: textureCompressionBC, shaderStorageImageWriteWithoutFormat; no Float64, no Float16");
    pair
}

fn half(x: f32) -> u16 {
    // Exact for the values used here: 0, 1 and integers up to 2048.
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    let e = (b >> 23) as i32 - 112;
    assert!((1..31).contains(&e) && b & 0x1fff == 0, "{x} is not a normal f16");
    ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn rgba16f(texels: impl Iterator<Item = f32>) -> Vec<u8> {
    texels.flat_map(|t| [half(t); 4]).flat_map(u16::to_le_bytes).collect()
}

fn column(rows: &[Row], c: usize) -> Vec<u32> {
    rows.iter().map(|r| r[c]).collect()
}

fn channels(rows: &[Row]) -> Vec<u32> {
    rows.iter().flatten().copied().collect()
}

/// Sweeps one coordinate across texel intervals and recovers how each GPU turns it into a texel index and a 1/256 weight.
fn filter_weights(p: &mut Pair<'_>) {
    println!("\n== bilinear weight = floor(256 * fraction + k) / 256: which k");
    let spirv = compile(SAMPLE_LZ);
    for w in [64u32, 240, 480, 1000, 1024, 1920, 2560, 3840] {
        let img = image(vk::Format::R16G16B16A16_SFLOAT, w, 1, 1, false, rgba16f((0..w).map(|x| (x & 1) as f32)));
        let mut rows = Vec::new();
        for base in [0, w / 8, w / 3, w / 2, w - 4].map(|b| b & !1) {
            for j in 0..2048 {
                let u = ((f64::from(base) + 0.5 + (f64::from(j) + 0.25) / 2048.0) / f64::from(w)) as f32;
                rows.push([u.to_bits(), 0.5f32.to_bits(), 0, base]);
            }
        }
        let out = p.both(&spirv, &rows, Some(&img), sampler(LINEAR, MIP_NEAREST));
        let mut line = format!("width {w:4}:");
        for (name, o) in ["4090", "RADV"].iter().zip(&out) {
            let (mut k, mut off_grid) = (Offset::ANY, 0);
            for (r, got) in rows.iter().zip(&o.rows) {
                let code = f64::from(f32::from_bits(got[0])) * 256.0;
                off_grid += usize::from(code.fract() != 0.0);
                let pos = (f64::from(f32::from_bits(r[0])) * f64::from(w) - 0.5 - f64::from(r[3])) * 256.0;
                if pos > 0.5 && pos < 255.0 {
                    k.observe(pos, code);
                }
            }
            line.push_str(&format!("  {name} k in {k} off-grid {off_grid}"));
        }
        let d = Delta::of(&column(&out[0].rows, 0), &column(&out[1].rows, 0));
        println!("{line}  | {d}");
    }
}

/// How a GPU might reduce a normalised coordinate before scaling it by the image width.
#[derive(Clone, Copy, Debug)]
enum Coordinate {
    Exact,
    /// Truncated to a multiple of `2^-n`.
    Fixed(i32),
    /// Truncated to `n` significant bits.
    Mantissa(u32),
}

impl Coordinate {
    fn reduce(self, u: f32) -> f64 {
        match self {
            Coordinate::Exact => f64::from(u),
            Coordinate::Fixed(n) => (f64::from(u) * 2f64.powi(n)).floor() * 2f64.powi(-n),
            Coordinate::Mantissa(n) => f64::from(f32::from_bits(u.to_bits() >> (24 - n) << (24 - n))),
        }
    }
}

/// Scores coordinate models: each predicts `floor(256 * (reduce(u) * width - 0.5) + 0.5)` for random coordinates.
fn coordinate_models(p: &mut Pair<'_>) {
    println!("\n== mispredicted filter positions per coordinate model, random u");
    let spirv = compile(SAMPLE_LZ);
    let mut rng = Rng(0x5eed_0004);
    let models = [Coordinate::Exact, Coordinate::Fixed(20), Coordinate::Fixed(21), Coordinate::Fixed(22), Coordinate::Fixed(23), Coordinate::Mantissa(20), Coordinate::Mantissa(21), Coordinate::Mantissa(22), Coordinate::Mantissa(23)];
    for w in [64u32, 240, 480, 1000, 1920, 2048, 3840, 8192] {
        let img = image(vk::Format::R16G16B16A16_SFLOAT, w, 1, 1, false, rgba16f((0..w).map(|x| (x & 1) as f32)));
        let rows: Vec<Row> = (0..32768)
            .map(|_| {
                let u = (1.0 + f64::from(rng.next()) / 4_294_967_296.0 * (f64::from(w) - 2.0)) / f64::from(w);
                [u.to_bits_f32(), 0.5f32.to_bits(), 0, 0]
            })
            .collect();
        let out = p.both(&spirv, &rows, Some(&img), sampler(LINEAR, MIP_NEAREST));
        for (name, o) in ["4090", "RADV"].iter().zip(&out) {
            let missed = models.map(|m| {
                let wrong = rows.iter().zip(&o.rows).filter(|(r, got)| {
                    let code = ((m.reduce(f32::from_bits(r[0])) * f64::from(w) - 0.5) * 256.0 + 0.5).floor();
                    let (texel, weight) = ((code / 256.0).floor(), code.rem_euclid(256.0) / 256.0);
                    let value = if texel.rem_euclid(2.0) == 0.0 { weight } else { 1.0 - weight };
                    value != f64::from(f32::from_bits(got[0]))
                });
                format!("{m:?}={}", wrong.count())
            });
            println!("width {w:4} {name}: {}", missed.join(" "));
        }
    }
}

/// The texel a point sample, a gather and a linear footprint pick next to a texel edge.
fn texel_choice(p: &mut Pair<'_>) {
    println!("\n== texel index = floor(position + k), k in 1/256 texel");
    let kernels = [("point sample", compile(SAMPLE_LZ), NEAREST, 0.0), ("gather base", compile(GATHER_RED), NEAREST, 0.5)];
    for w in [64u32, 240, 1000, 1920] {
        let img = image(vk::Format::R16G16B16A16_SFLOAT, w, 1, 1, false, rgba16f((0..w).map(|x| x as f32)));
        for (label, spirv, filter, shift) in &kernels {
            let mut rows = Vec::new();
            for edge in [1, w / 8, w / 3, w / 2, w - 2] {
                for j in -512..512 {
                    let u = ((f64::from(edge) + shift + (f64::from(j) + 0.5) / 65536.0) / f64::from(w)) as f32;
                    rows.push([u.to_bits(), 0.5f32.to_bits(), 0, 0]);
                }
            }
            let out = p.both(spirv, &rows, Some(&img), sampler(*filter, MIP_NEAREST));
            // A gather returns (x0,y1) (x1,y1) (x1,y0) (x0,y0): `w` is the base texel.
            let c = if *shift == 0.0 { 0 } else { 3 };
            let mut line = format!("{label:12} width {w:4}:");
            for (name, o) in ["4090", "RADV"].iter().zip(&out) {
                let mut k = Offset::ANY;
                for (r, got) in rows.iter().zip(&o.rows) {
                    let pos = f64::from(f32::from_bits(r[0])) * f64::from(w) - shift;
                    k.observe(pos, f64::from(f32::from_bits(got[c])));
                }
                let k = Offset { lo: k.lo * 256.0, hi: k.hi * 256.0 };
                line.push_str(&format!("  {name} k in {k}"));
            }
            let d = Delta::of(&column(&out[0].rows, c), &column(&out[1].rows, c));
            println!("{line}  | {}/{} picks differ", d.differing, d.total);
        }
    }
}

fn lod_weights(p: &mut Pair<'_>) {
    println!("\n== trilinear weight = floor(256 * lod fraction + k) / 256: which k");
    let texels = rgba16f(std::iter::repeat_n(0.0, 64).chain(std::iter::repeat_n(1.0, 16)));
    let img = image(vk::Format::R16G16B16A16_SFLOAT, 8, 8, 2, false, texels);
    let half = 0.5f32.to_bits();
    let rows: Vec<Row> = (0..8192).map(|j| [half, half, ((f64::from(j) + 0.25) / 8192.0).to_bits_f32(), 0]).collect();
    let out = p.both(&compile(SAMPLE_LZ), &rows, Some(&img), sampler(LINEAR, vk::SamplerMipmapMode::LINEAR));
    for (name, o) in ["4090", "RADV"].iter().zip(&out) {
        let mut k = Offset::ANY;
        for (r, got) in rows.iter().zip(&o.rows) {
            let pos = f64::from(f32::from_bits(r[2])) * 256.0;
            if pos > 0.5 && pos < 255.0 {
                k.observe(pos, f64::from(f32::from_bits(got[0])) * 256.0);
            }
        }
        println!("{name} k in {k}");
    }
    println!("{}", Delta::of(&column(&out[0].rows, 0), &column(&out[1].rows, 0)));
}

trait ToBitsF32 {
    fn to_bits_f32(self) -> u32;
}

impl ToBitsF32 for f64 {
    fn to_bits_f32(self) -> u32 {
        (self as f32).to_bits()
    }
}

/// Reads the four texel weights of a 2D footprint: one texel is 1, the other three are 0.
fn footprint_weights(p: &mut Pair<'_>) {
    println!("\n== 2D footprint weights in 1/65536, against (x weight * y weight)");
    let spirv = compile(SAMPLE_LZ);
    let codes: Vec<(u32, u32)> = (0..256).step_by(5).flat_map(|x| (0..256).step_by(5).map(move |y| (x, y))).collect();
    let at = |code: u32| ((0.5 + (f64::from(code) + 0.25) / 256.0) / 2.0).to_bits_f32();
    let rows: Vec<Row> = codes.iter().map(|&(x, y)| [at(x), at(y), 0, 0]).collect();
    for hot in 0..4u32 {
        let img = image(vk::Format::R16G16B16A16_SFLOAT, 2, 2, 1, false, rgba16f((0..4).map(|t| f32::from(u8::from(t == hot)))));
        let out = p.both(&spirv, &rows, Some(&img), sampler(LINEAR, MIP_NEAREST));
        for (name, o) in ["4090", "RADV"].iter().zip(&out) {
            let (mut exact, mut step, mut worst) = (0, 65536.0f64, 0.0f64);
            for (&(x, y), got) in codes.iter().zip(&o.rows) {
                let axis = |c: u32, far: bool| f64::from(if far { c } else { 256 - c });
                let want = axis(x, hot & 1 != 0) * axis(y, hot & 2 != 0);
                let have = f64::from(f32::from_bits(got[0])) * 65536.0;
                exact += usize::from(have == want);
                worst = worst.max((have - want).abs());
                while step > 1.0 / 1024.0 && (have / step).fract() != 0.0 {
                    step /= 2.0;
                }
            }
            let show: Vec<String> = [60, 777, 1500].iter().map(|&k| format!("{:?}->{}", codes[k], f32::from_bits(o.rows[k][0]) * 65536.0)).collect();
            println!("texel {hot} {name}: {exact}/{} exact, grid {step}, worst error {worst}; {}", codes.len(), show.join(" "));
        }
    }
}

const FORMATS: [(vk::Format, usize); 8] = [
    (vk::Format::R8G8B8A8_UNORM, 4),
    (vk::Format::R8G8B8A8_SRGB, 4),
    (vk::Format::R8G8B8A8_SNORM, 4),
    (vk::Format::A2B10G10R10_UNORM_PACK32, 4),
    (vk::Format::R16G16_UNORM, 4),
    (vk::Format::B10G11R11_UFLOAT_PACK32, 4),
    (vk::Format::E5B9G9R9_UFLOAT_PACK32, 4),
    (vk::Format::R16G16B16A16_SFLOAT, 8),
];

const BLOCK_FORMATS: [(vk::Format, usize); 9] = [
    (vk::Format::BC1_RGBA_UNORM_BLOCK, 8),
    (vk::Format::BC1_RGBA_SRGB_BLOCK, 8),
    (vk::Format::BC2_UNORM_BLOCK, 16),
    (vk::Format::BC3_UNORM_BLOCK, 16),
    (vk::Format::BC4_UNORM_BLOCK, 8),
    (vk::Format::BC5_UNORM_BLOCK, 16),
    (vk::Format::BC6H_UFLOAT_BLOCK, 16),
    (vk::Format::BC7_UNORM_BLOCK, 16),
    (vk::Format::BC7_SRGB_BLOCK, 16),
];

/// Random texels whose float encodings stay finite, so no NaN or infinity hides a decode difference.
fn random_texels(rng: &mut Rng, format: vk::Format, bytes: usize) -> Vec<u8> {
    let words = (0..bytes / 4).map(|_| {
        let r = rng.next();
        match format {
            vk::Format::R16G16B16A16_SFLOAT => r & 0xbfff_bfff,
            vk::Format::B10G11R11_UFLOAT_PACK32 => r & !((1 << 10) | (1 << 21) | (1 << 31)),
            _ => r,
        }
    });
    words.flat_map(u32::to_le_bytes).collect()
}

/// Separates texel decode (`texelFetch`) from filter arithmetic (one mid-step weight both GPUs quantise alike).
fn decode_and_blend(p: &mut Pair<'_>) {
    println!("\n== texel decode, then bilinear blend at weights both GPUs agree on");
    let (fetch, sample) = (compile(FETCH), compile(SAMPLE_LZ));
    let mut rng = Rng(0x5eed_0001);
    let all: Vec<Row> = (0..64 * 64).map(|n| [n % 64, n / 64, 0, 0]).collect();
    let blend: Vec<Row> = (0..16384)
        .map(|_| {
            let r = rng.next();
            let at = |texel: u32, code: u32| ((f64::from(texel) + 0.5 + (f64::from(code) + 0.25) / 256.0) / 64.0).to_bits_f32();
            [at(r % 63, (r >> 8) & 255), at((r >> 16) % 63, r >> 24), 0, 0]
        })
        .collect();
    let blocks = BLOCK_FORMATS.iter().map(|&(f, b)| (f, 16 * 16 * b));
    for (format, bytes) in FORMATS.iter().map(|&(f, b)| (f, 64 * 64 * b)).chain(blocks) {
        let img = image(format, 64, 64, 1, false, random_texels(&mut rng, format, bytes));
        let [a, b] = p.both(&fetch, &all, Some(&img), sampler(NEAREST, MIP_NEAREST));
        let decode = Delta::of(&channels(&a.rows), &channels(&b.rows));
        let [a, b] = p.both(&sample, &blend, Some(&img), sampler(LINEAR, MIP_NEAREST));
        println!("{format:?}\n    decode {decode}\n    blend  {}", Delta::of(&channels(&a.rows), &channels(&b.rows)));
    }
}

/// Where a UNORM store changes code: `floor(x * max + k)`.
fn unorm_store_rounding(p: &mut Pair<'_>) {
    println!("\n== UNORM store code = floor(x * max + k): which k");
    let spirv = compile(STORE);
    for (format, max, bits) in [(vk::Format::R8G8B8A8_UNORM, 255.0, 8), (vk::Format::A2B10G10R10_UNORM_PACK32, 1023.0, 10), (vk::Format::R16G16_UNORM, 65535.0, 16)] {
        let rows: Vec<Row> = (0..4096u32).map(|n| [((f64::from(n % 64) * f64::floor(max / 64.0) + (f64::from(n / 64) + 0.5) / 64.0) / max).to_bits_f32(); 4]).collect();
        let img = image(format, 64, 64, 1, true, vec![]);
        let out = p.both(&spirv, &rows, Some(&img), sampler(NEAREST, MIP_NEAREST));
        for (name, o) in ["4090", "RADV"].iter().zip(&out) {
            let mut k = Offset::ANY;
            for (r, t) in rows.iter().zip(o.image.as_ref().expect("storage readback").chunks_exact(4)) {
                let word = u32::from_le_bytes(t.try_into().unwrap());
                k.observe(f64::from(f32::from_bits(r[0])) * max, f64::from(word & ((1u32 << bits) - 1)));
            }
            println!("{format:?} {name}: k in {k}");
        }
    }
}

fn stores(p: &mut Pair<'_>) {
    println!("\n== imageStore conversion of f32 texels");
    let spirv = compile(STORE);
    let mut rng = Rng(0x5eed_0002);
    for (format, lo, hi, sign) in [
        (vk::Format::R8G8B8A8_UNORM, -10, -1, false),
        (vk::Format::A2B10G10R10_UNORM_PACK32, -12, -1, false),
        (vk::Format::R16G16_UNORM, -18, -1, false),
        (vk::Format::B10G11R11_UFLOAT_PACK32, -20, 14, false),
        (vk::Format::R16G16B16A16_SFLOAT, -26, 14, true),
    ] {
        let rows: Vec<Row> = (0..4096).map(|_| std::array::from_fn(|_| rng.float(lo, hi, sign).to_bits())).collect();
        let img = image(format, 64, 64, 1, true, vec![]);
        let [a, b] = p.both(&spirv, &rows, Some(&img), sampler(NEAREST, MIP_NEAREST));
        let (a, b) = (a.image.expect("4090 storage readback"), b.image.expect("RADV storage readback"));
        let texel = JobImage::texel_bytes(format) as usize;
        let differing = a.chunks_exact(texel).zip(b.chunks_exact(texel)).filter(|(x, y)| x != y).count();
        let first = a.chunks_exact(texel).zip(b.chunks_exact(texel)).position(|(x, y)| x != y);
        let show = first.map(|k| format!(", first {:x?} -> {:02x?} vs {:02x?}", rows[k], &a[k * texel..][..texel], &b[k * texel..][..texel]));
        println!("{format:?}: {differing}/4096 texels differ{}", show.unwrap_or_default());
    }
}

/// `(name, GLSL, exponent range, signed, reference)`; the reference is the f64 result rounded once to f32.
type Math = (&'static str, &'static str, i32, bool, Option<fn(f64, f64, f64) -> f64>);

const MATH: [Math; 14] = [
    ("1/a", "floatBitsToUint(1.0 / a)", 40, true, Some(|a, _, _| 1.0 / a)),
    ("a/b", "floatBitsToUint(a / b)", 40, true, Some(|a, b, _| a / b)),
    ("sqrt", "floatBitsToUint(sqrt(a))", 40, false, Some(|a, _, _| a.sqrt())),
    ("inversesqrt", "floatBitsToUint(inversesqrt(a))", 40, false, Some(|a, _, _| 1.0 / a.sqrt())),
    ("exp2", "floatBitsToUint(exp2(a))", 5, true, Some(|a, _, _| a.exp2())),
    ("log2", "floatBitsToUint(log2(a))", 40, false, Some(|a, _, _| a.log2())),
    ("a*b", "floatBitsToUint(a * b)", 40, true, Some(|a, b, _| a * b)),
    ("a+b", "floatBitsToUint(a + b)", 6, true, Some(|a, b, _| a + b)),
    ("fma", "floatBitsToUint(fma(a, b, c))", 6, true, None),
    ("a*b+c, free to contract", "floatBitsToUint(a * b + c)", 6, true, None),
    ("roundEven", "floatBitsToUint(roundEven(a))", 24, true, None),
    ("uint(a)", "uint(a)", 30, false, None),
    ("float to half", "packHalf2x16(vec2(a, b))", 14, true, None),
    ("min(a, b)", "floatBitsToUint(min(a, b))", 6, true, None),
];

fn maths(p: &mut Pair<'_>) {
    println!("\n== f32 maths; ulp is against the f64 result rounded to f32");
    let mut rng = Rng(0x5eed_0003);
    for (name, expr, range, sign, reference) in MATH {
        let rows: Vec<Row> = (0..65536).map(|_| [rng.float(-range, range, sign).to_bits(), rng.float(-range, range, sign).to_bits(), rng.float(-range, range, sign).to_bits(), 0]).collect();
        let [nv, amd] = p.math(&alu(expr), &alu(expr), &rows);
        println!("{name:24} 4090 vs RADV: {}", Delta::of(&nv, &amd));
        let Some(f) = reference else { continue };
        let v = |x: u32| f64::from(f32::from_bits(x));
        let want: Vec<u32> = rows.iter().map(|r| f(v(r[0]), v(r[1]), v(r[2])).to_bits_f32()).collect();
        for (gpu, got) in [("4090", &nv), ("RADV", &amd)] {
            let d = Delta::of(got, &want);
            println!("{:24} {gpu} vs rounded: {}/{} differ, max {} ulp, max rel {:.2e}", "", d.differing, d.total, d.max_ulp, d.max_rel);
        }
        if matches!(name, "a*b" | "a+b") {
            assert!(nv == want && amd == want, "control {name} must be correctly rounded on both GPUs");
        }
    }
}

/// `log2` where its result crosses zero: `pow(x, large)` multiplies the absolute error left here.
fn log2_near_one(p: &mut Pair<'_>) {
    println!("\n== log2(1 - k * 2^-24) and log2(1 + k * 2^-23)");
    let one = 1.0f32.to_bits();
    let log2 = alu("floatBitsToUint(log2(a))");
    for (name, sign) in [("below", -1i64), ("above", 1)] {
        let rows: Vec<Row> = (1..=8192i64).map(|k| [(i64::from(one) + sign * k) as u32, 0, 0, 0]).collect();
        let [nv, amd] = p.math(&log2, &log2, &rows);
        let want: Vec<u32> = rows.iter().map(|r| f64::from(f32::from_bits(r[0])).log2().to_bits_f32()).collect();
        println!("{name}: 4090 vs RADV: {}", Delta::of(&nv, &amd));
        for (gpu, got) in [("4090", &nv), ("RADV", &amd)] {
            println!("    {gpu} vs rounded: {}", Delta::of(got, &want));
        }
        for k in [1usize, 16, 100, 144, 1000, 8192] {
            let f = |v: &[u32]| f32::from_bits(v[k - 1]);
            println!("    k {k}: 4090 {:e} RADV {:e} rounded {:e}", f(&nv), f(&amd), f(&want));
        }
    }
}

/// Our sine polynomial on the 4090 against the hardware sine that RADV runs, by size of the argument in turns.
fn sine(p: &mut Pair<'_>) {
    println!("\n== sin(2 pi a): our polynomial on the 4090 vs v_sin_f32 on RADV");
    let mut rng = Rng(0x5eed_0005);
    for (label, lo, hi) in [("|a| < 2^-8", -20, -9), ("|a| < 1", -8, -1), ("|a| < 256", 0, 7), ("|a| < 2^16", 8, 15), ("|a| < 2^23", 16, 22)] {
        let rows: Vec<Row> = (0..16384).map(|_| [rng.float(lo, hi, true).to_bits(), 0, 0, 0]).collect();
        let [nv, amd] = p.math(SIN_POLY, SIN_HOST, &rows);
        let truth = |r: &Row| {
            let turns = f64::from(f32::from_bits(r[0]));
            (std::f64::consts::TAU * (turns - turns.round_ties_even())).sin().to_bits_f32()
        };
        let want: Vec<u32> = rows.iter().map(truth).collect();
        println!("{label:11} 4090 vs RADV: {}", Delta::of(&nv, &amd));
        println!("{:11} 4090 vs rounded: {}", "", Delta::of(&nv, &want));
        println!("{:11} RADV vs rounded: {}", "", Delta::of(&amd, &want));
    }
}

/// Inputs where an operation can return an infinity, a NaN or a zero of the other sign.
fn special_values(p: &mut Pair<'_>) {
    println!("\n== special inputs whose results differ in class, sign or by more than 2 ulp");
    let inputs = [0u32, 1, 0x007f_ffff, 0x0080_0000, 0x3f80_0000, 0x4300_0000, 0x7e80_0000, 0x7f00_0000, 0x7f7f_ffff, 0x7f80_0000, 0x7fc0_0000];
    let rows: Vec<Row> = inputs.iter().flat_map(|&x| [x, x | 0x8000_0000]).map(|x| [x, 0, 0, 0]).collect();
    let show = |x: u32| format!("{:e} ({x:#010x})", f32::from_bits(x));
    let host = |f: &str| alu(&format!("floatBitsToUint({f})"));
    for (name, nv, amd) in [
        ("rcp", host("1.0 / a"), host("1.0 / a")),
        ("sqrt", host("sqrt(a)"), host("sqrt(a)")),
        ("rsq", host("inversesqrt(a)"), host("inversesqrt(a)")),
        ("log2", host("log2(a)"), host("log2(a)")),
        ("exp2", host("exp2(a)"), host("exp2(a)")),
        ("sin", SIN_POLY.to_owned(), SIN_HOST.to_owned()),
    ] {
        let [a, b] = p.math(&nv, &amd, &rows);
        let odd: Vec<String> = (0..rows.len()).filter(|&k| models::ulps(a[k], b[k]) > 2).map(|k| format!("{} -> 4090 {}, RADV {}", show(rows[k][0]), show(a[k]), show(b[k]))).collect();
        println!("{name}: {} of {}\n    {}", odd.len(), rows.len(), odd.join("\n    "));
    }
}

#[test]
#[ignore = "needs the RTX 4090 and the RADV GPU"]
fn nv_sampler_parity_probe() {
    let mut p = open();
    filter_weights(&mut p);
    coordinate_models(&mut p);
    texel_choice(&mut p);
    lod_weights(&mut p);
    footprint_weights(&mut p);
    decode_and_blend(&mut p);
    unorm_store_rounding(&mut p);
    stores(&mut p);
    maths(&mut p);
    log2_near_one(&mut p);
    sine(&mut p);
    special_values(&mut p);
}
