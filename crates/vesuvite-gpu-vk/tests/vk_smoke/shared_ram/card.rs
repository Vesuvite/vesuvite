//! What the card does in the cases: a compute shader over 64-bit addresses (`shared_ram.comp`). A rehearsal, which can bind no such program, copies by the buffers it was told of instead.

use super::*;

pub(super) const SHADER: &[u8] = include_bytes!("../shared_ram.comp.spv");

struct Program {
    pipeline: vesuvite_gpu_abi::PipelineId,
}

pub(crate) struct Card {
    backend: &'static VulkanBackend,
    program: Option<Program>,
    out: BufferId,
    poison: BufferId,
    back: BufferId,
    /// Title address, length and buffer: what a rehearsal's copies go by.
    known: Vec<(u64, u64, BufferId)>,
}

const COMPUTE: (BarrierSync, BarrierAccess) = (BarrierSync::COMPUTE_SHADING, BarrierAccess::UNORDERED_ACCESS);
const COPY_IN: (BarrierSync, BarrierAccess) = (BarrierSync::COPY, BarrierAccess::COPY_DEST);
const COPY_OUT: (BarrierSync, BarrierAccess) = (BarrierSync::COPY, BarrierAccess::COPY_SOURCE);
const HOST: (BarrierSync, BarrierAccess) = (BarrierSync::HOST, BarrierAccess::HOST_READ);

impl Card {
    pub(super) fn new(backend: &'static VulkanBackend) -> Self {
        Self::over(backend, !rehearsal())
    }

    /// `bound`: by the program over addresses, on a backend the title's start made the final set of; else by copies of the buffers it is told of.
    pub(crate) fn over(backend: &'static VulkanBackend, bound: bool) -> Self {
        let program = bound.then(|| {
            validate_spirv_bytes(SHADER, "shared_ram.comp");
            let cs = ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(SHADER), 0x5A4D_0001, None);
            let pipeline = backend
                .create_compute_pipeline(&ComputePipelineDesc { cs, schema: records::schema(), cache_key: 0x5A4D_0001 })
                .expect("the pipeline");
            Program { pipeline }
        });
        let make = |kind, pool| backend.create_buffer(kind, pool, PAGE, kind == MemoryKind::Card, false).expect("a buffer");
        let (out, poison, back) = (make(MemoryKind::Card, MemoryPool::Copies), make(MemoryKind::Upload, MemoryPool::Upload), make(MemoryKind::ReadBack, MemoryPool::ReadBack));
        Self { backend, program, out, poison, back, known: Vec::new() }
    }

    pub(crate) fn knows(&mut self, at: u64, len: u64, buffer: BufferId) {
        self.known.retain(|k| k.0 != at);
        self.known.push((at, len, buffer));
    }

    fn holding(&self, at: u64, len: u64) -> Option<(BufferId, u64)> {
        self.known.iter().find(|k| k.0 <= at && at + len <= k.0 + k.1).map(|k| (k.2, at - k.0))
    }

    fn mapped(&self, buffer: BufferId) -> &mut [u8] {
        let at = self.backend.buffer_mapped_ptr(buffer).expect("mapped");
        unsafe { std::slice::from_raw_parts_mut(at, PAGE as usize) }
    }

    /// Fails unless one live buffer holds all of `[at, at + len)` on the card; asked before anything is recorded on it.
    pub(super) fn holds(&self, at: u64, len: u64) {
        assert!(at % 16 == 0 && self.backend.holds_card_range(at, len), "no live buffer holds {at:#x}+{len:#x}");
    }

    /// [`Self::holds`], then whether this card can read there: a rehearsal reads only the buffers it was told of.
    pub(super) fn live(&self, at: u64, len: u64) -> bool {
        self.holds(at, len);
        self.program.is_some() || self.holding(at, len).is_some()
    }

    /// The address check says no where nothing lies.
    pub(super) fn refuses(&self, at: u64) {
        assert!(!self.backend.holds_card_range(at, PAGE), "{at:#x}");
    }

    pub(crate) fn barrier(&self, cmd: CmdListHandle, from: (BarrierSync, BarrierAccess), to: (BarrierSync, BarrierAccess)) {
        let global = GlobalBarrier { sync: [from.0.0, to.0.0], access: [from.1.0, to.1.0] };
        self.backend.cmd_barrier(cmd, &[global], &[], &[]);
    }

    fn run(&self, record: impl FnOnce(CmdListHandle)) {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        record(cmd);
        submit_and_wait(self.backend, QueueKind::Graphics, cmd);
        self.backend.destroy_cmd_list(cmd);
    }

    fn dispatch(&self, cmd: CmdListHandle, program: &Program, at: u64, writes: u32, pattern: u32) {
        let out = self.backend.buffer_gpu_address(self.out);
        assert!(out != 0, "the result buffer has a card address");
        records::bind_compute(self.backend, cmd, program.pipeline, &records::compute_words([at, out], &[writes, pattern]));
        self.backend.cmd_dispatch(cmd, 1, 1, 1);
    }

    /// The page at title address `at` as the card reads it; none where a rehearsal cannot.
    pub(crate) fn read(&self, at: u64) -> Option<Vec<u32>> {
        if !self.live(at, PAGE) {
            return None;
        }
        self.mapped(self.back).fill(0xEE);
        self.run(|cmd| {
            self.backend.cmd_copy_buffer_region(cmd, self.out, 0, self.poison, 0, PAGE);
            match &self.program {
                Some(program) => {
                    self.barrier(cmd, COPY_IN, COMPUTE);
                    self.dispatch(cmd, program, at, 0, 0);
                    self.barrier(cmd, COMPUTE, COPY_OUT);
                }
                None => {
                    let (from, offset) = self.holding(at, PAGE).expect("asked above");
                    self.barrier(cmd, COPY_IN, COPY_IN);
                    self.backend.cmd_copy_buffer_region(cmd, self.out, 0, from, offset, PAGE);
                    self.barrier(cmd, COPY_IN, COPY_OUT);
                }
            }
            self.backend.cmd_copy_buffer_region(cmd, self.back, 0, self.out, 0, PAGE);
            self.barrier(cmd, COPY_IN, HOST);
        });
        Some(words(self.mapped(self.back)))
    }

    /// The card writes 1 KiB of `pattern + n` at title address `at`; false where a rehearsal cannot.
    pub(crate) fn write(&self, at: u64, pattern: u32) -> bool {
        assert!(at % PAGE + 1024 <= PAGE, "inside one page");
        if !self.live(at - at % PAGE, PAGE) {
            return false;
        }
        self.mapped(self.poison).chunks_exact_mut(4).enumerate().for_each(|(n, w)| w.copy_from_slice(&(pattern + n as u32).to_le_bytes()));
        self.run(|cmd| match &self.program {
            Some(program) => {
                self.dispatch(cmd, program, at, 1, pattern);
                self.barrier(cmd, COMPUTE, HOST);
            }
            None => {
                let (into, offset) = self.holding(at, 1024).expect("asked above");
                self.backend.cmd_copy_buffer_region(cmd, into, offset, self.poison, 0, 1024);
                self.barrier(cmd, COPY_IN, HOST);
            }
        });
        self.mapped(self.poison).fill(0xEE);
        true
    }
}
