use crate::interner::Interner;
use crate::v1;

/// On-CPU leaf samples of one thread in one function, with names not yet interned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuProfileRow {
    pub thread: String,
    pub tid: u32,
    pub module: String,
    pub symbol: String,
    /// Start of the function, relative to the module's base.
    pub function_offset: u64,
    pub samples: u64,
}

/// One flush of the CPU sampler; timestamps share the clock of `FrameSample.timestamp_ns`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuProfileWindow {
    pub start_ns: u64,
    pub end_ns: u64,
    /// On-CPU time one sample stands for.
    pub sample_period_ns: u64,
    pub lost_samples: u64,
    pub threads_sampled: u32,
    pub threads_unavailable: u32,
    pub rows: Vec<CpuProfileRow>,
}

impl CpuProfileWindow {
    pub(crate) fn into_block(self, interner: &mut Interner) -> v1::CpuProfileBlock {
        let entries = self
            .rows
            .into_iter()
            .map(|row| v1::CpuProfileEntry {
                thread_name_id: interner.intern(&row.thread),
                tid: row.tid,
                module_name_id: interner.intern(&row.module),
                symbol_name_id: interner.intern(&row.symbol),
                function_offset: row.function_offset,
                samples: row.samples,
            })
            .collect();
        v1::CpuProfileBlock {
            start_ns: self.start_ns,
            end_ns: self.end_ns,
            sample_period_ns: self.sample_period_ns,
            lost_samples: self.lost_samples,
            threads_sampled: self.threads_sampled,
            threads_unavailable: self.threads_unavailable,
            entries,
        }
    }
}
