use std::collections::BTreeMap;

use super::descriptors::*;
use super::drm_bo::*;
use super::drm_ffi::raw_failure;
use super::linear_image::*;
use super::pm4::*;
use super::resources::{root_user_data, validate_resource_plan, validate_root_user_sgprs};
use super::types::*;

const GUARD: u32 = 0x5a5a_a5a5;
const SHAPES: [ImageShape; 6] = [
    ImageShape::Dim1D,
    ImageShape::Dim2D,
    ImageShape::Dim3D,
    ImageShape::Cube,
    ImageShape::Dim1DArray,
    ImageShape::Dim2DArray,
];

#[derive(Debug, Clone)]
pub struct PreflightReport {
    pub identity: DeviceIdentity,
    pub arith_wave32: bool,
    pub arith_wave64: bool,
    pub visibility_4gen_w32: bool,
    pub visibility_4gen_w64: bool,
    pub smem: bool,
    pub vsharp: bool,
    pub lds: bool,
    pub tsharp_load_shapes: Vec<ImageShape>,
    pub cube_sample_f32: bool,
}

impl PreflightReport {
    pub fn all_passed(&self) -> bool {
        self.arith_wave32
            && self.arith_wave64
            && self.visibility_4gen_w32
            && self.visibility_4gen_w64
            && self.smem
            && self.vsharp
            && self.lds
            && self.tsharp_load_shapes.len() == SHAPES.len()
            && SHAPES.iter().all(|s| self.tsharp_load_shapes.contains(s))
            && self.cube_sample_f32
    }
}

pub struct RawGfx1036Runner {
    identity: DeviceIdentity,
    state: SessionState,
}

fn word_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().copied().flat_map(u32::to_le_bytes).collect()
}

fn put_va(user_data: &mut [u32; 16], start: usize, va: u64) {
    user_data[start..start + 2].copy_from_slice(&[va as u32, (va >> 32) as u32]);
}

fn invalid(detail: impl Into<String>) -> Failure {
    raw_failure(FailurePhase::ValidateResource, detail)
}

fn root_words(
    plan: &ResourcePlan,
    user_sgpr_count: u8,
    mut buffer_va: impl FnMut(BufferId) -> u64,
    table: Option<GuestTableVa32>,
) -> Result<[u32; 16], Failure> {
    validate_root_user_sgprs(plan, user_sgpr_count)?;
    let mut data = [0; 16];
    for arg in &plan.root_args {
        let (start, count) = root_user_data(arg)?;
        let start = usize::from(start);
        match arg {
            RootArg::Constants { words, .. } => {
                data[start..start + usize::from(count)].copy_from_slice(words);
            }
            RootArg::BufferBda { buffer, .. } => {
                put_va(&mut data, start, buffer_va(*buffer));
            }
            RootArg::GuestTable { .. } => {
                data[start] = table.ok_or_else(|| invalid("missing guest table BO"))?.0;
            }
        }
    }
    Ok(data)
}

fn table_offset(base: HeapEntry, entry: HeapEntry) -> Result<usize, Failure> {
    let index = entry
        .0
        .checked_sub(base.0)
        .ok_or_else(|| invalid("descriptor before table base"))?;
    Ok(index as usize * 32)
}

fn guard_bytes(len: u32) -> Vec<u8> {
    GUARD
        .to_le_bytes()
        .into_iter()
        .cycle()
        .take(len as usize)
        .collect()
}

fn checked_buffer(spec: &BufferSpec, mut bytes: Vec<u8>) -> Result<Vec<u8>, Failure> {
    let len = spec.init_bytes.len();
    if bytes.get(len..) != Some(guard_bytes(spec.guard_tail_bytes).as_slice()) {
        return Err(raw_failure(
            FailurePhase::Readback,
            format!("guard tail modified for {:?} ({})", spec.id, spec.name),
        ));
    }
    bytes.truncate(len);
    Ok(bytes)
}

#[derive(Default)]
struct CaseBos {
    buffers: BTreeMap<BufferId, BoId>,
    images: BTreeMap<ImageId, (BoId, usize)>,
    resident: Vec<BoId>,
}

impl CaseBos {
    fn prepare(
        &mut self,
        session: &mut Session,
        plan: &ResourcePlan,
        user_sgpr_count: u8,
    ) -> Result<[u32; 16], Failure> {
        for spec in &plan.buffers {
            let len = spec.init_bytes.len();
            let bo = session.allocate(len + spec.guard_tail_bytes as usize, BoKind::Data)?;
            session.write(bo, 0, &spec.init_bytes)?;
            session.write(bo, len, &guard_bytes(spec.guard_tail_bytes))?;
            self.buffers.insert(spec.id, bo);
            self.resident.push(bo);
        }
        for spec in &plan.images {
            let bytes = pack_linear_image(spec)?;
            let bo = upload(session, &bytes, BoKind::Data)?;
            self.images.insert(spec.id, (bo, bytes.len()));
            self.resident.push(bo);
        }
        let mut table = None;
        for arg in &plan.root_args {
            if let RootArg::GuestTable {
                slot: RootSlot(3),
                base_entry,
            } = arg
            {
                let end = plan
                    .table_bindings
                    .iter()
                    .map(|b| b.entry)
                    .max()
                    .unwrap_or(*base_entry);
                let bo =
                    session.allocate(table_offset(*base_entry, end)? + 32, BoKind::GuestTable)?;
                for binding in &plan.table_bindings {
                    let offset = table_offset(*base_entry, binding.entry)?;
                    let descriptor = match binding.target {
                        HeapTarget::Buffer(id) => {
                            let spec = plan
                                .buffers
                                .iter()
                                .find(|b| b.id == id)
                                .ok_or_else(|| invalid(format!("missing {id:?}")))?;
                            word_bytes(&encode_vsharp(session.va(self.buffers[&id]), spec)?)
                        }
                        HeapTarget::Image(id) => {
                            let spec = plan
                                .images
                                .iter()
                                .find(|i| i.id == id)
                                .ok_or_else(|| invalid(format!("missing {id:?}")))?;
                            word_bytes(&encode_tsharp(session.va(self.images[&id].0), spec)?)
                        }
                    };
                    session.write(bo, offset, &descriptor)?;
                }
                self.resident.push(bo);
                table = Some(GuestTableVa32(
                    u32::try_from(session.va(bo))
                        .map_err(|_| invalid("guest table VA exceeds 32 bits"))?,
                ));
            }
        }
        root_words(
            plan,
            user_sgpr_count,
            |id| session.va(self.buffers[&id]),
            table,
        )
    }

    fn readback(&self, session: &Session, plan: &ResourcePlan) -> Result<Readback, Failure> {
        let mut result = Readback::default();
        for spec in &plan.buffers {
            let name = match spec.usage {
                BufferUsage::OutputUav => Some(RegionName::Output),
                _ if spec.readback => Some(RegionName::MutableBuffer(spec.id)),
                _ => None,
            };
            if name.is_none() && spec.guard_tail_bytes == 0 {
                continue;
            }
            let bytes = session.read(
                self.buffers[&spec.id],
                spec.init_bytes.len() + spec.guard_tail_bytes as usize,
            )?;
            let bytes = checked_buffer(spec, bytes)?;
            if let Some(name) = name {
                if result.regions.insert(name, bytes).is_some() {
                    return Err(raw_failure(
                        FailurePhase::Readback,
                        format!("duplicate region {name:?}"),
                    ));
                }
            }
        }
        for spec in plan.images.iter().filter(|spec| spec.readback) {
            let (id, len) = self.images[&spec.id];
            let bytes = unpack_linear_image(spec, &session.read(id, len)?)?;
            result
                .regions
                .insert(RegionName::MutableImage(spec.id), bytes);
        }
        Ok(result)
    }
}

fn upload(session: &mut Session, bytes: &[u8], kind: BoKind) -> Result<BoId, Failure> {
    let bo = session.allocate(bytes.len(), kind)?;
    session.write(bo, 0, bytes)?;
    Ok(bo)
}

impl ComputeRunner for RawGfx1036Runner {
    fn target(&self) -> Target {
        Target::RawGfx1036
    }

    fn run(&mut self, case: &Case) -> Result<Readback, Failure> {
        validate_resource_plan(&case.resources)
            .and_then(|()| validate_root_user_sgprs(&case.resources, case.launch.user_sgpr_count))
            .and_then(|()| {
                self.with_bos(|runner| {
                    let mut bos = CaseBos::default();
                    let user = bos.prepare(
                        runner.state.ready()?,
                        &case.resources,
                        case.launch.user_sgpr_count,
                    )?;
                    runner.run_raw_program(&case.code, &case.launch, user, &bos.resident)?;
                    bos.readback(runner.state.ready()?, &case.resources)
                })
            })
            .map_err(|mut e| {
                e.target = Some(self.target());
                e.case = Some(case.id);
                e
            })
    }
}

impl RawGfx1036Runner {
    pub fn open() -> Result<Self, Failure> {
        let (identity, state) = Session::open()?;
        Ok(Self { identity, state })
    }

    pub fn identity(&self) -> &DeviceIdentity {
        &self.identity
    }

    fn with_bos<T>(
        &mut self,
        work: impl FnOnce(&mut Self) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        let keep = self.state.ready()?.bo_count();
        let result = work(self);
        let teardown = self.state.truncate(keep);
        match (result, teardown) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(err), Ok(())) => Err(err),
            (Ok(_), Err(err)) => Err(err),
            (Err(mut work_err), Err(teardown_err)) => {
                work_err.detail = format!(
                    "{}; teardown also failed: {}",
                    work_err.detail, teardown_err.detail
                );
                work_err.is_gpu_fault |= teardown_err.is_gpu_fault;
                Err(work_err)
            }
        }
    }

    pub fn run_raw_program(
        &mut self,
        code: &[u32],
        launch: &Launch,
        user_data: [u32; 16],
        extra_bos: &[BoId],
    ) -> Result<(), Failure> {
        self.with_bos(|runner| {
            let session = runner.state.ready()?;
            let program = upload(session, &word_bytes(code), BoKind::Code)?;
            let words = encode_dispatch(&runner.identity, session.va(program), launch, user_data)?;
            let bytes = word_bytes(&words);
            let length = u32::try_from(bytes.len())
                .map_err(|_| raw_failure(FailurePhase::Submit, "oversized IB"))?;
            let ib = upload(session, &bytes, BoKind::Ib)?;
            let mut resident = extra_bos.to_vec();
            resident.extend([program, ib]);
            runner
                .state
                .submit(&resident, ib, length, runner.identity.ring)
        })
    }
}

const ARITHMETIC: [u32; 12] = [
    0xbe82_03ff,
    0x1234_5678,
    0x4a02_0002,
    0x3404_0082,
    0xdc70_8000,
    0x0000_0102,
    0xd765_0003,
    0x0201_00c1,
    0xdc70_8100,
    0x0000_0302,
    0xbbfd_0000,
    0xbf81_0000,
];

const VISIBILITY: [u32; 9] = [
    0x3404_0082,
    0xdc30_8000,
    0x0102_0002,
    0xbf8c_3f70,
    0x3a02_0101,
    0xdc70_8000,
    0x0000_0102,
    0xbbfd_0000,
    0xbf81_0000,
];

const SMEM: [u32; 9] = [
    0xf400_0101,
    0xfa00_0000,
    0x3404_0082,
    0xbf8c_c07f,
    0x7e02_0204,
    0xdc70_8000,
    0x0000_0102,
    0xbbfd_0000,
    0xbf81_0000,
];

const VSHARP: [u32; 8] = [
    0x3404_0082,
    0xe030_1000,
    0x8001_0102,
    0xbf8c_3f70,
    0xe070_1000,
    0x8002_0102,
    0xbbfd_0000,
    0xbf81_0000,
];

const LDS: [u32; 13] = [
    0x3404_0082,
    0xd834_0000,
    0x0000_0002,
    0x3a06_0484,
    0xbf8c_c07f,
    0xbf8a_0000,
    0xd8d8_0000,
    0x0100_0003,
    0xbf8c_c07f,
    0xdc70_8000,
    0x0000_0102,
    0xbbfd_0000,
    0xbf81_0000,
];

const fn image_load_mip(shape: ImageShape) -> [u32; 12] {
    let op = match shape {
        ImageShape::Dim1D => 0xf004_1100,
        ImageShape::Dim2D => 0xf004_1108,
        ImageShape::Dim3D => 0xf004_1110,
        ImageShape::Cube => 0xf004_1118,
        ImageShape::Dim1DArray => 0xf004_1120,
        ImageShape::Dim2DArray => 0xf004_1128,
    };
    [
        0x3404_0084,
        0xdc38_8000,
        0x0402_0002,
        0x3404_0082,
        0xbf8c_3f70,
        op,
        0x0002_0104,
        0xbf8c_3f70,
        0xdc70_8000,
        0x0000_0102,
        0xbbfd_0000,
        0xbf81_0000,
    ]
}

const CUBE_SAMPLE: [u32; 23] = [
    0x3404_0084,
    0xdc38_8000,
    0x0402_0002,
    0x3404_0082,
    0xbe90_0408,
    0xbe92_040a,
    0xbe94_040c,
    0xbe96_040e,
    0xbe88_03ff,
    SAMPLER_POINT_POINT_CLAMP[0],
    0xbe89_03ff,
    SAMPLER_POINT_POINT_CLAMP[1],
    0xbe8a_03ff,
    SAMPLER_POINT_POINT_CLAMP[2],
    0xbe8b_0380,
    0xbf8c_3f70,
    0xf090_0118,
    0x0044_0104,
    0xbf8c_3f70,
    0xdc70_8000,
    0x0000_0102,
    0xbbfd_0000,
    0xbf81_0000,
];

fn preflight_launch(wave: Wave) -> Launch {
    Launch {
        guest_wave: wave,
        threads: [64, 1, 1],
        groups: [1; 3],
        vgpr_count: 8,
        sgpr_count: 24,
        lds_bytes: 0,
        user_sgpr_count: 16,
        float_mode: RAW_FLOAT_MODE,
        dx10_clamp: RAW_DX10_CLAMP,
        ieee_mode: RAW_IEEE_MODE,
    }
}

fn probe_buffer(usage: BufferUsage) -> BufferSpec {
    BufferSpec {
        id: BufferId(0),
        name: "preflight".into(),
        usage,
        stride: 0,
        num_records: 256,
        format: 20,
        oob_select: 3,
        init_bytes: vec![0; 256],
        guard_tail_bytes: 0,
        readback: false,
    }
}

const TAIL_WORDS: usize = 16;

fn check_probe(
    session: &Session,
    output: BoId,
    name: &str,
    expected: &[u32],
    sentinel: u32,
) -> Result<(), Failure> {
    let bytes = session.read(output, (expected.len() + TAIL_WORDS) * 4)?;
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        let actual = u32::from_le_bytes(chunk.try_into().unwrap());
        let want = expected.get(i).copied().unwrap_or(sentinel);
        if actual != want {
            let region = if i >= expected.len() {
                "guard"
            } else {
                "output"
            };
            return Err(raw_failure(
                FailurePhase::Preflight,
                format!("{name} {region} word {i}: expected {want:#010x}, got {actual:#010x}"),
            ));
        }
    }
    Ok(())
}

fn image_probe(shape: ImageShape, sample: bool) -> (ImageSpec, Vec<u32>, Vec<u32>) {
    use ImageShape::*;
    let (height, layers) = match shape {
        Dim1D => (1, 1),
        Dim2D => (16, 1),
        Dim3D => (16, 4),
        Cube => (64, 6),
        Dim1DArray => (1, 3),
        Dim2DArray => (16, 3),
    };
    let mut image = ImageSpec {
        id: ImageId(0),
        name: format!("preflight {shape:?}"),
        shape,
        format: if sample {
            ImageFormat::R32Sfloat
        } else {
            ImageFormat::R32Uint
        },
        width: 64,
        height,
        depth_or_layers: layers,
        mips: 3,
        storage: false,
        canonical_texels: Vec::new(),
        readback: false,
    };
    let mut coords = Vec::new();
    let mut expected = Vec::new();
    for mip in 0..image.mips {
        let w = image.width >> mip;
        let h = (height >> mip).max(1);
        let depth = if shape == Dim3D {
            (layers >> mip).max(1)
        } else {
            layers
        };
        for z in 0..depth {
            let texel = |x, y| {
                if sample {
                    cube_sample_texel_f32(mip, z, y, x).to_bits()
                } else {
                    canonical_texel_u32(mip, z, y, x)
                }
            };
            for y in 0..h {
                for x in 0..w {
                    image
                        .canonical_texels
                        .extend_from_slice(&texel(x, y).to_le_bytes());
                }
            }
            for (x, y) in [(0, h - 1), (w / 4, h / 2), (w - 1, h / 4)] {
                let address = match shape {
                    Dim1D => [x, mip, 0, 0],
                    Dim2D => [x, y, mip, 0],
                    Dim1DArray => [x, z, mip, 0],
                    Cube if sample => [
                        1.0 + (x as f32 + 0.5) / w as f32,
                        1.0 + (y as f32 + 0.5) / h as f32,
                        z as f32,
                        mip as f32,
                    ]
                    .map(f32::to_bits),
                    Dim3D | Cube | Dim2DArray => [x, y, z, mip],
                };
                coords.extend(address);
                expected.push(texel(x, y));
            }
        }
    }
    (image, coords, expected)
}

impl RawGfx1036Runner {
    fn arithmetic(&mut self, wave: Wave) -> Result<(), Failure> {
        let output = self
            .state
            .ready()?
            .allocate(4 * (128 + TAIL_WORDS), BoKind::Data)?;
        let mut data = [0; 16];
        put_va(&mut data, 0, self.state.ready()?.va(output));
        for (imm, sentinel) in [(ARITHMETIC[1], GUARD), (0x8765_4321, !GUARD)] {
            let mut code = ARITHMETIC;
            code[1] = imm;
            let initial = word_bytes(&[sentinel; 128 + TAIL_WORDS]);
            self.state.ready()?.write(output, 0, &initial)?;
            self.run_raw_program(&code, &preflight_launch(wave), data, &[output])?;
            let expected: Vec<_> = (0..64)
                .map(|i| imm + i)
                .chain((0..64).map(|i| match wave {
                    Wave::W32 => i % 32,
                    Wave::W64 => i.min(32),
                }))
                .collect();
            check_probe(
                self.state.ready()?,
                output,
                &format!("arithmetic {wave:?} {imm:#x}"),
                &expected,
                sentinel,
            )?;
        }
        Ok(())
    }

    fn visibility(&mut self, wave: Wave) -> Result<(), Failure> {
        let session = self.state.ready()?;
        let input = session.allocate(256, BoKind::Data)?;
        let output = session.allocate(4 * (64 + TAIL_WORDS), BoKind::Data)?;
        let mut data = [0; 16];
        put_va(&mut data, 0, session.va(output));
        put_va(&mut data, 2, session.va(input));
        for value in [0x1357_9bdfu32, 0x2468_ace0, 0xaaaa_aaaa, 0x5555_5555] {
            let sentinel = GUARD ^ value;
            let session = self.state.ready()?;
            session.write(input, 0, &word_bytes(&[value; 64]))?;
            session.write(output, 0, &word_bytes(&[sentinel; 64 + TAIL_WORDS]))?;
            self.run_raw_program(&VISIBILITY, &preflight_launch(wave), data, &[input, output])?;
            let expected: Vec<_> = (0..64).map(|i| value ^ i).collect();
            check_probe(
                self.state.ready()?,
                output,
                &format!("visibility {wave:?} {value:#x}"),
                &expected,
                sentinel,
            )?;
        }
        Ok(())
    }

    fn memory_probe(&mut self, probe: MemoryProbe, wave: Wave) -> Result<(), Failure> {
        let mut launch = preflight_launch(wave);
        let session = self.state.ready()?;
        let output = upload(
            session,
            &word_bytes(&[GUARD; 64 + TAIL_WORDS]),
            BoKind::Data,
        )?;
        let mut resident = vec![output];
        let mut data = [0; 16];
        let mut expected = frozen_vectors().memory.input;
        let code: &[u32] = match probe {
            MemoryProbe::Smem => {
                let input = upload(session, &word_bytes(&expected), BoKind::Data)?;
                resident.push(input);
                put_va(&mut data, 0, session.va(output));
                put_va(&mut data, 2, session.va(input));
                let first = expected[0];
                expected.fill(first);
                &SMEM
            }
            MemoryProbe::Vsharp => {
                let input = upload(session, &word_bytes(&expected), BoKind::Data)?;
                resident.push(input);
                data[4..8].copy_from_slice(&encode_vsharp(
                    session.va(input),
                    &probe_buffer(BufferUsage::StorageReadOnly),
                )?);
                data[8..12].copy_from_slice(&encode_vsharp(
                    session.va(output),
                    &probe_buffer(BufferUsage::StorageReadWrite),
                )?);
                &VSHARP
            }
            MemoryProbe::Lds => {
                put_va(&mut data, 0, session.va(output));
                launch.lds_bytes = 512;
                expected = std::array::from_fn(|i| i as u32 ^ 1);
                &LDS
            }
        };
        self.run_raw_program(code, &launch, data, &resident)?;
        check_probe(
            self.state.ready()?,
            output,
            &format!("{probe:?} {wave:?}"),
            &expected,
            GUARD,
        )
    }

    fn image(&mut self, shape: ImageShape, sample: bool) -> Result<(), Failure> {
        let (spec, coords, expected) = image_probe(shape, sample);
        let session = self.state.ready()?;
        let image = upload(session, &pack_linear_image(&spec)?, BoKind::Data)?;
        let coordinates = upload(session, &word_bytes(&coords), BoKind::Data)?;
        let output = upload(
            session,
            &word_bytes(&vec![GUARD; expected.len() + TAIL_WORDS]),
            BoKind::Data,
        )?;
        let mut data = [0; 16];
        put_va(&mut data, 0, session.va(output));
        put_va(&mut data, 2, session.va(coordinates));
        data[8..16].copy_from_slice(&encode_tsharp(session.va(image), &spec)?);
        let mut launch = preflight_launch(Wave::W32);
        launch.threads[0] = expected.len() as u32;
        let load = image_load_mip(shape);
        let code: &[u32] = if sample { &CUBE_SAMPLE } else { &load };
        self.run_raw_program(code, &launch, data, &[image, coordinates, output])?;
        check_probe(
            self.state.ready()?,
            output,
            &format!("{shape:?} {:?}", spec.format),
            &expected,
            GUARD,
        )
    }

    pub fn run_self_tests(&mut self) -> Result<PreflightReport, Failure> {
        for wave in [Wave::W32, Wave::W64] {
            self.with_bos(|runner| runner.arithmetic(wave))?;
            self.with_bos(|runner| runner.visibility(wave))?;
            for probe in [MemoryProbe::Smem, MemoryProbe::Vsharp, MemoryProbe::Lds] {
                self.with_bos(|runner| runner.memory_probe(probe, wave))?;
            }
        }
        let mut tsharp_load_shapes = Vec::new();
        for shape in SHAPES {
            self.with_bos(|runner| runner.image(shape, false))?;
            tsharp_load_shapes.push(shape);
        }
        self.with_bos(|runner| runner.image(ImageShape::Cube, true))?;
        Ok(PreflightReport {
            identity: self.identity.clone(),
            arith_wave32: true,
            arith_wave64: true,
            visibility_4gen_w32: true,
            visibility_4gen_w64: true,
            smem: true,
            vsharp: true,
            lds: true,
            tsharp_load_shapes,
            cube_sample_f32: true,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum MemoryProbe {
    Smem,
    Vsharp,
    Lds,
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_shader::gfx10::{self, Fields, Instruction, Operand::Scalar};

    fn decode(code: &[u32], expected: &[&str]) -> Vec<Instruction> {
        let instructions = gfx10::decode(&word_bytes(code)).unwrap();
        let names: Vec<_> = instructions.iter().map(|i| i.name().unwrap()).collect();
        assert_eq!(names, expected);
        let words: Vec<_> = instructions
            .iter()
            .flat_map(|i| i.words.iter().copied())
            .collect();
        assert_eq!(words, code);
        instructions
    }

    #[test]
    fn arithmetic_and_memory_programs_decode_through_endpgm() {
        for literal in [0x1234_5678, 0x8765_4321] {
            let mut code = ARITHMETIC;
            code[1] = literal;
            let instructions = decode(
                &code,
                &[
                    "s_mov_b32",
                    "v_add_nc_u32",
                    "v_lshlrev_b32",
                    "global_store_dword",
                    "v_mbcnt_lo_u32_b32",
                    "global_store_dword",
                    "s_waitcnt_vscnt",
                    "s_endpgm",
                ],
            );
            assert!(matches!(
                instructions[5].fields(true),
                Fields::Flat { offset: 256, .. }
            ));
        }
        let visibility = decode(
            &VISIBILITY,
            &[
                "v_lshlrev_b32",
                "global_load_dword",
                "s_waitcnt",
                "v_xor_b32",
                "global_store_dword",
                "s_waitcnt_vscnt",
                "s_endpgm",
            ],
        );
        assert!(matches!(
            visibility[1].fields(false),
            Fields::Flat {
                saddr: Some(Scalar { code: 2, dwords: 2 }),
                ..
            }
        ));
        let smem = decode(
            &SMEM,
            &[
                "s_load_dword",
                "v_lshlrev_b32",
                "s_waitcnt",
                "v_mov_b32",
                "global_store_dword",
                "s_waitcnt_vscnt",
                "s_endpgm",
            ],
        );
        assert!(matches!(
            smem[0].fields(false),
            Fields::Smem {
                base: Scalar { code: 2, dwords: 2 },
                ..
            }
        ));
        let buffer = decode(
            &VSHARP,
            &[
                "v_lshlrev_b32",
                "buffer_load_dword",
                "s_waitcnt",
                "buffer_store_dword",
                "s_waitcnt_vscnt",
                "s_endpgm",
            ],
        );
        for (i, base) in [(1, 4), (3, 8)] {
            assert!(matches!(buffer[i].fields(false), Fields::Buffer {
                rsrc: Scalar {code, dwords: 4}, offen: true, idxen: false, ..
            } if code == base));
        }
        decode(
            &LDS,
            &[
                "v_lshlrev_b32",
                "ds_write_b32",
                "v_xor_b32",
                "s_waitcnt",
                "s_barrier",
                "ds_read_b32",
                "s_waitcnt",
                "global_store_dword",
                "s_waitcnt_vscnt",
                "s_endpgm",
            ],
        );
    }

    #[test]
    fn all_tsharp_dimensions_and_cube_sampler_decode() {
        for (dim, shape) in SHAPES.into_iter().enumerate() {
            let instructions = decode(
                &image_load_mip(shape),
                &[
                    "v_lshlrev_b32",
                    "global_load_dwordx4",
                    "v_lshlrev_b32",
                    "s_waitcnt",
                    "image_load_mip",
                    "s_waitcnt",
                    "global_store_dword",
                    "s_waitcnt_vscnt",
                    "s_endpgm",
                ],
            );
            assert!(matches!(instructions[4].fields(false), Fields::Image {
                dim: d, dmask: 1, unorm: true, rsrc: Scalar { code: 8, dwords: 8 }, sampler: None, ..
            } if d as usize == dim));
        }
        let cube = decode(
            &CUBE_SAMPLE,
            &[
                "v_lshlrev_b32",
                "global_load_dwordx4",
                "v_lshlrev_b32",
                "s_mov_b64",
                "s_mov_b64",
                "s_mov_b64",
                "s_mov_b64",
                "s_mov_b32",
                "s_mov_b32",
                "s_mov_b32",
                "s_mov_b32",
                "s_waitcnt",
                "image_sample_l",
                "s_waitcnt",
                "global_store_dword",
                "s_waitcnt_vscnt",
                "s_endpgm",
            ],
        );
        assert_eq!(cube[12].words.as_slice(), [0xf090_0118, 0x0044_0104]);
        assert!(matches!(
            cube[12].fields(false),
            Fields::Image {
                dim: 3,
                dmask: 1,
                unorm: false,
                rsrc: Scalar {
                    code: 16,
                    dwords: 8
                },
                sampler: Some(Scalar { code: 8, dwords: 4 }),
                ..
            }
        ));
        assert_eq!(
            [CUBE_SAMPLE[9], CUBE_SAMPLE[11], CUBE_SAMPLE[13], 0],
            SAMPLER_POINT_POINT_CLAMP
        );
    }

    #[test]
    fn image_probes_cover_all_slices_and_mips() {
        for (shape, expected_count) in SHAPES.into_iter().zip([9, 9, 21, 54, 27, 27]) {
            let (spec, coords, expected) = image_probe(shape, false);
            assert_eq!(expected.len(), expected_count);
            assert_eq!(coords.len(), 4 * expected_count);
            assert_eq!(expected[0], canonical_texel_u32(0, 0, spec.height - 1, 0));
            assert_eq!(expected[2], canonical_texel_u32(0, 0, spec.height / 4, 63));
            assert_eq!(expected.last().unwrap() >> 24, 0x42);
            if shape == ImageShape::Cube {
                for (i, address) in coords.chunks_exact(4).enumerate() {
                    let [x, y, face, mip] = [address[0], address[1], address[2], address[3]];
                    assert_ne!(x, y);
                    assert_eq!(expected[i], canonical_texel_u32(mip, face, y, x));
                    assert_ne!(expected[i], canonical_texel_u32(mip, face, x, y));
                }
            }
            assert_eq!(
                unpack_linear_image(&spec, &pack_linear_image(&spec).unwrap()).unwrap(),
                spec.canonical_texels
            );
        }
        let (_, coords, expected) = image_probe(ImageShape::Cube, true);
        assert_eq!(expected.len(), 54);
        for (i, address) in coords.chunks_exact(4).enumerate() {
            let face = (i / 3 % 6) as u32;
            let mip = (i / 18) as u32;
            let width = 64 >> mip;
            let (x, y) = [
                (0, width - 1),
                (width / 4, width / 2),
                (width - 1, width / 4),
            ][i % 3];
            assert_ne!(x, y);
            assert_eq!(
                address[2..],
                [(face as f32).to_bits(), (mip as f32).to_bits()]
            );
            assert_eq!(
                expected[i],
                cube_sample_texel_f32(mip, face, y, x).to_bits()
            );
            assert_ne!(
                expected[i],
                cube_sample_texel_f32(mip, face, x, y).to_bits()
            );
        }
    }

    #[test]
    fn raw_roots_preserve_slot_positions_and_low_table_address() {
        let plan = ResourcePlan {
            root_args: vec![
                RootArg::Constants {
                    slot: RootSlot(4),
                    words: vec![9, 10, 11, 12],
                },
                RootArg::GuestTable {
                    slot: RootSlot(3),
                    base_entry: HeapEntry(32),
                },
                RootArg::BufferBda {
                    slot: RootSlot(2),
                    buffer: BufferId(2),
                    kind: 2,
                },
                RootArg::Constants {
                    slot: RootSlot(0),
                    words: vec![1, 2],
                },
                RootArg::BufferBda {
                    slot: RootSlot(1),
                    buffer: BufferId(1),
                    kind: 3,
                },
            ],
            ..Default::default()
        };
        let user = root_words(
            &plan,
            16,
            |id| (u64::from(id.0) << 32) | 0x1000,
            Some(GuestTableVa32(0xffff_0000)),
        )
        .unwrap();
        assert_eq!(
            user,
            [
                1,
                2,
                0,
                0,
                0x1000,
                1,
                0x1000,
                2,
                0xffff_0000,
                0,
                0,
                0,
                9,
                10,
                11,
                12
            ]
        );
        assert!(root_words(&plan, 15, |_| 0, Some(GuestTableVa32(0xffff_0000))).is_err());
        let slot3_only = ResourcePlan {
            root_args: vec![RootArg::GuestTable {
                slot: RootSlot(3),
                base_entry: HeapEntry(32),
            }],
            ..Default::default()
        };
        assert!(root_words(&slot3_only, 8, |_| 0, Some(GuestTableVa32(0xffff_0000))).is_err());
        assert_eq!(
            root_words(&slot3_only, 9, |_| 0, Some(GuestTableVa32(0xffff_0000))).unwrap()[8],
            0xffff_0000
        );
        assert_eq!(table_offset(HeapEntry(32), HeapEntry(35)).unwrap(), 96);
        assert!(table_offset(HeapEntry(32), HeapEntry(31)).is_err());
        assert!(root_words(&plan, 16, |_| 0, None).is_err());
    }

    #[test]
    fn with_bos_preserves_work_error_and_propagates_teardown_fault() {
        let mut runner = RawGfx1036Runner {
            identity: DeviceIdentity {
                render_node: "/dev/dri/renderD128".into(),
                pci_bdf: "0000:0f:00.0".into(),
                driver_major: 3,
                driver_minor: 57,
                device_id: 0x164e,
                family: 149,
                external_rev: 0,
                ring: 0,
                ib_start_alignment: 256,
                ib_size_alignment: 4,
                num_se: 1,
                num_sa_per_se: 1,
                cu_bitmap: [[0; 4]; 4],
            },
            state: crate::drm_bo_tests::fake_unmap_fail_state(),
        };
        let err = runner
            .with_bos::<()>(|r| {
                r.state.ready()?.push_fake_mapped_bo_for_test();
                Err(raw_failure(
                    FailurePhase::Readback,
                    "guard tail modified in OutputUav",
                ))
            })
            .unwrap_err();
        assert_eq!(err.phase, FailurePhase::Readback);
        assert!(err.is_gpu_fault);
        assert!(err.detail.contains("guard tail modified in OutputUav"));
        assert!(err.detail.contains("teardown also failed"));
        assert!(err.detail.contains("amdgpu_bo_va_op_raw returned -5"));
        assert!(runner.state.ready().is_err());
        let calls = crate::drm_bo_tests::recorded_drm_calls();
        assert_eq!(calls.as_slice(), ["amdgpu_bo_va_op_raw"]);
        assert!(!calls.contains(&"amdgpu_va_range_free"));
    }

    #[test]
    fn readback_strips_the_entire_guard_and_detects_single_byte_writes() {
        let mut spec = probe_buffer(BufferUsage::OutputUav);
        spec.guard_tail_bytes = 7;
        let mut bytes = spec.init_bytes.clone();
        bytes.extend([0xa5, 0xa5, 0x5a, 0x5a, 0xa5, 0xa5, 0x5a]);
        assert_eq!(
            checked_buffer(&spec, bytes.clone()).unwrap(),
            spec.init_bytes
        );
        for i in spec.init_bytes.len()..bytes.len() {
            bytes[i] ^= 1;
            assert_eq!(
                checked_buffer(&spec, bytes.clone()).unwrap_err().phase,
                FailurePhase::Readback
            );
            bytes[i] ^= 1;
        }
    }
}
