use crate::fixture::{Fixture, VA, base};
use vesuvite_shader::native::{ComputeIo, StageIo};
use vesuvite_shader::{NativeProgram, RootType};

#[path = "float.rs"]
mod float;
use float::FloatMode;
pub use float::{Comparison, Output, Precision, compare_words};

#[path = "memory.rs"]
mod memory;
#[path = "scalar.rs"]
mod scalar;
#[cfg(test)]
#[path = "self_tests.rs"]
mod self_tests;
#[path = "vector.rs"]
mod vector;

const CODE: u64 = 0x1000_0000;
const VCC: usize = 106;
const EXEC: usize = 126;

#[derive(Debug, PartialEq, Eq)]
pub enum Fault {
    UnsupportedOp(String),
    Unmapped(u64),
    MissingRoot(u8),
    MissingDescriptor(u64),
    Truncated,
    Barrier,
    Limit,
}
type R<T> = Result<T, Fault>;

fn unsupported<T>(family: &str, op: u32) -> R<T> {
    Err(Fault::UnsupportedOp(format!("{family} {op:#x}")))
}

struct Wave {
    pc: usize,
    s: [u32; 128],
    v: Vec<[u32; 64]>,
    vp: Vec<[Precision; 64]>,
    sp: [Precision; 128],
    mode: FloatMode,
    scc: bool,
    width: usize,
    flat_scratch: [u32; 2],
}

enum Stop {
    Barrier,
    End,
}

fn pair(a: u32, b: u32) -> u64 {
    u64::from(a) | (u64::from(b) << 32)
}
fn sext(x: u32, width: u32) -> u32 {
    (((x << (32 - width)) as i32) >> (32 - width)) as u32
}
fn mask(bits: u32) -> u32 {
    u32::MAX.checked_shr(32 - bits.min(32)).unwrap_or(0)
}

impl Wave {
    fn new(io: ComputeIo, width: usize, index: usize, user: &[u32], group: [u32; 3]) -> Self {
        let mut w = Wave {
            pc: 0,
            s: [0; 128],
            v: vec![[0; 64]; 256],
            vp: vec![[Precision::Exact; 64]; 256],
            sp: [Precision::Exact; 128],
            mode: FloatMode::ENTRY,
            scc: false,
            width,
            flat_scratch: [0; 2],
        };
        w.s[..user.len()].copy_from_slice(user);
        let (ids, info) = io.system_sgprs();
        for (r, id) in ids.into_iter().zip(group) {
            if let Some(r) = r {
                w.s[r as usize] = id
            }
        }
        let [x, y, z] = io.threads.map(|n| n as usize);
        let n = x * y * z;
        if let Some(r) = info {
            w.s[r as usize] =
                (u32::from(index == 0) << 31) | ((index as u32) << 20) | n.div_ceil(width) as u32;
        }
        let active = (n - index * width).min(width);
        w.put64(EXEC, u64::MAX >> (64 - active));
        w.s[124] = u32::MAX;
        for lane in 0..active {
            let tid = index * width + lane;
            for (v, val) in [tid % x, tid / x % y, tid / (x * y)]
                .into_iter()
                .take(io.thread_id_vgprs() as usize)
                .enumerate()
            {
                w.v[v][lane] = val as u32;
            }
        }
        w
    }
    fn exec(&self) -> u64 {
        self.get64(EXEC)
    }
    fn get64(&self, r: usize) -> u64 {
        pair(self.s[r], self.s[r + 1])
    }
    fn put64(&mut self, r: usize, n: u64) {
        if r != 125 {
            self.sp[r..r + 2].fill(Precision::Exact);
            self.s[r] = n as u32;
            self.s[r + 1] = (n >> 32) as u32
        }
    }
    fn step(&mut self, code: &[u32], mem: &mut Memory) -> R<Option<Stop>> {
        let a = *code.get(self.pc).ok_or(Fault::Truncated)?;
        self.pc += 1;
        let b = code.get(self.pc).copied();
        if a >> 30 == 2 {
            return self.scalar(a, b);
        }
        if a >> 31 == 0 || matches!(a >> 26, 0x35 | 0x33) {
            self.vector(a, b, code.get(self.pc + 1).copied())?;
        } else {
            let b = b.ok_or(Fault::Truncated)?;
            self.pc += 1;
            match a >> 26 {
                0x3d => self.smem(mem, a, b)?,
                0x38 | 0x3a => self.buffer(mem, a, b)?,
                0x37 => self.flat(mem, a, b)?,
                0x36 => self.ds(mem, a, b)?,
                0x3c => return unsupported("MIMG", a >> 18 & 127),
                n => return unsupported("encoding", n),
            }
        }
        if self.width == 32 {
            self.s[EXEC + 1] = 0;
            self.s[VCC + 1] = 0
        }
        Ok(None)
    }
}

struct Memory<'a> {
    arena: &'a mut [u8],
    code: &'a [u8],
    heap: std::collections::BTreeMap<u64, [u8; 32]>,
    lds: Vec<u8>,
    lp: Vec<Precision>,
    precision: Vec<Precision>,
}

impl Memory<'_> {
    fn read(&self, va: u64, n: usize) -> R<u32> {
        let src = if va >= VA {
            self.arena.get((va - VA) as usize..)
        } else if va >= CODE {
            self.code.get((va - CODE) as usize..)
        } else {
            if va == 0 {
                return Err(Fault::Unmapped(va));
            }
            let slot = va & !31;
            self.heap
                .get(&slot)
                .ok_or(Fault::MissingDescriptor(slot))?
                .get((va - slot) as usize..)
        };
        let bytes = src.and_then(|s| s.get(..n)).ok_or(Fault::Unmapped(va))?;
        let mut word = [0; 4];
        word[..n].copy_from_slice(bytes);
        Ok(u32::from_le_bytes(word))
    }
    fn write(&mut self, va: u64, n: usize, x: u32) -> R<()> {
        self.store(va, n, x, Precision::Exact)
    }
    fn tag(&self, va: u64, n: usize) -> Precision {
        if va < VA {
            return Precision::Exact;
        }
        Precision::load(&self.precision, (va - VA) as usize, n)
    }
    fn store(&mut self, va: u64, n: usize, x: u32, tag: Precision) -> R<()> {
        let dst = self
            .arena
            .get_mut(va.wrapping_sub(VA) as usize..)
            .and_then(|s| s.get_mut(..n))
            .ok_or(Fault::Unmapped(va))?;
        dst.copy_from_slice(&x.to_le_bytes()[..n]);
        tag.store(&mut self.precision, (va - VA) as usize, n);
        Ok(())
    }
}

fn dispatch(
    code: &[u32],
    io: ComputeIo,
    width: usize,
    user: &[u32],
    group: [u32; 3],
    mem: &mut Memory,
) -> Result<Vec<Wave>, (usize, Fault)> {
    let n = io.threads.iter().product::<u32>() as usize;
    assert!((1..=1024).contains(&n));
    let mut waves: Vec<_> = (0..n.div_ceil(width))
        .map(|i| Wave::new(io, width, i, user, group))
        .collect();
    let mut budget = 200_000usize;
    loop {
        let mut meeting = None;
        let mut finished = 0;
        for w in &mut waves {
            loop {
                let pc = w.pc;
                budget = budget.checked_sub(1).ok_or((pc, Fault::Limit))?;
                match w.step(code, mem).map_err(|e| (pc, e))? {
                    Some(Stop::End) => {
                        finished += 1;
                        break;
                    }
                    Some(Stop::Barrier) => {
                        if meeting.replace(pc).is_some_and(|p| p != pc) {
                            return Err((pc, Fault::Barrier));
                        }
                        break;
                    }
                    None => {}
                }
            }
        }
        if finished == waves.len() {
            return Ok(waves);
        }
        if finished != 0 {
            return Err((meeting.unwrap(), Fault::Barrier));
        }
    }
}

fn buffer_format(texel: Option<ash::vk::Format>) -> R<u32> {
    use ash::vk::Format as F;
    Ok(match texel.unwrap_or(F::R32_UINT) {
        F::R32_UINT => 20,
        F::R32_SINT => 21,
        F::R32_SFLOAT => 22,
        F::R32G32B32A32_UINT => 75,
        F::R32G32B32A32_SINT => 76,
        F::R32G32B32A32_SFLOAT => 77,
        other => return unsupported("texel format", other.as_raw() as u32),
    })
}

pub fn run(p: &NativeProgram, f: &Fixture) -> Result<Output, (usize, Fault)> {
    let StageIo::Cs(io) = p.io else {
        unreachable!()
    };
    let mut user = [0u32; 32];
    for r in &p.layout {
        let i = r.user_data as usize;
        match r.root {
            RootType::Constants => {
                for d in 0..r.sgprs {
                    user[i + d as usize] = f.constant(r.slot, d)
                }
            }
            RootType::Table => user[i] = (base(f.table(r.slot)) * 32) as u32,
            RootType::Descriptor => {
                let Some(view) = f
                    .views
                    .iter()
                    .find(|v| v.root == r.root && v.slot == r.slot)
                else {
                    return Err((0, Fault::MissingRoot(r.slot)));
                };
                let addr = VA + view.offset as u64;
                user[i] = addr as u32;
                user[i + 1] = (addr >> 32) as u32;
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(v) => return Err((0, Fault::UnsupportedOp(format!("root {v}")))),
        }
    }
    let mut heap = std::collections::BTreeMap::new();
    for v in f.views.iter().filter(|v| v.root == RootType::Table) {
        let pos = (base(f.table(v.slot)) + v.entry) * 32;
        let addr = VA + v.offset as u64;
        let format = buffer_format(v.texel).map_err(|e| (0, e))?;
        let stride = v.stride;
        if stride > 0x3fff {
            return Err((
                0,
                Fault::UnsupportedOp(format!("descriptor stride {stride}")),
            ));
        }
        let descriptor = [
            addr as u32,
            (addr >> 32) as u32 | stride << 16,
            v.records(),
            0x0100_0fac | format << 12 | if stride <= 1 { 3 << 28 } else { 0 },
        ];
        let bytes = heap.entry(pos as u64).or_insert([0; 32]);
        for (chunk, x) in bytes.chunks_exact_mut(4).zip(descriptor) {
            chunk.copy_from_slice(&x.to_le_bytes());
        }
    }
    let mut arena = f.arena.clone();
    let mut mem = Memory {
        precision: vec![Precision::Exact; arena.len() / 4],
        lp: vec![Precision::Exact; io.lds_bytes() as usize / 4],
        arena: &mut arena,
        heap,
        code: &p.code,
        lds: vec![0; io.lds_bytes() as usize],
    };
    assert_eq!(p.code.len() % 4, 0);
    let code: Vec<_> = p
        .code
        .chunks_exact(4)
        .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
        .collect();
    dispatch(
        &code,
        io,
        if p.wave64 { 64 } else { 32 },
        &user,
        [0; 3],
        &mut mem,
    )?;
    Ok(Output {
        precision: mem.precision,
        arena,
    })
}

fn half(x: u32) -> f32 {
    crate::common::ref_eval::f16_to_f64(x as u16) as f32
}
fn to_half(x: f32) -> u32 {
    crate::common::ref_eval::f64_to_f16_rne(x as f64) as u32
}
