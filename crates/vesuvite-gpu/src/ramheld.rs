//! The periodic line of what this process holds of the PC's memory.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Bytes of the title's `XMemAllocDefault` blocks not freed yet; the title's memory functions count here.
pub static TITLE_XMEM: AtomicUsize = AtomicUsize::new(0);

/// Bytes that come and go, and the most of them since the last line: a peak lasts a second or two and falls between two lines.
pub(crate) struct Most {
    now: AtomicU64,
    most: AtomicU64,
}

impl Most {
    pub(crate) const fn new() -> Self {
        Self { now: AtomicU64::new(0), most: AtomicU64::new(0) }
    }

    pub(crate) fn add(&self, bytes: u64) {
        self.most.fetch_max(self.now.fetch_add(bytes, Relaxed) + bytes, Relaxed);
    }

    pub(crate) fn sub(&self, bytes: u64) {
        self.now.fetch_sub(bytes, Relaxed);
    }

    /// Now, and the most since the last call, for the one line that says it.
    pub(crate) fn now_and_most(&self) -> [u64; 2] {
        let now = self.now.load(Relaxed);
        [now, self.most.swap(now, Relaxed).max(now)]
    }
}

#[derive(Debug, Default)]
struct Held {
    /// Anonymous and file pages in memory; none where the system does not split them.
    process: Option<[u64; 2]>,
    /// Host shader code of the shader table, and of the final code kept beside it.
    code: [u64; 2],
    /// Let-go code read back, and translated again.
    read_again: [u64; 2],
    /// Reads after the start, those not on a pipeline worker, and their ms ([`crate::pipeline::late_reads`]).
    late: [u64; 3],
    /// Upload memory now, at its most since the start, and since the last line.
    upload: [u64; 3],
    /// [`TITLE_XMEM`].
    title_xmem: u64,
    /// The blocks upload memory is cut from, for textures, for pieces and for what the card detiles into ([`crate::oneblock::Blocks::line`]).
    blocks: [String; 3],
}

fn format(h: &Held) -> String {
    let mb = |b: u64| b >> 20;
    let process = h.process.map_or_else(
        || "anon_file_mb=n/a".to_owned(),
        |[anon, file]| format!("anon_file_mb={} anon_mb={} file_mb={}", mb(anon + file), mb(anon), mb(file)),
    );
    format!(
        "ram_held: {process} \
         spirv[table_mb={} memo_mb={} read_again={} translated_again={} late_reads={} late_elsewhere={} late_ms={}] upload_mb={} upload_peak_mb={} upload_most_since_mb={} title_xmem_mb={} texture_blocks[{}] piece_blocks[{}] retile_blocks[{}]",
        mb(h.code[0]),
        mb(h.code[1]),
        h.read_again[0],
        h.read_again[1],
        h.late[0],
        h.late[1],
        h.late[2],
        mb(h.upload[0]),
        mb(h.upload[1]),
        mb(h.upload[2]),
        mb(h.title_xmem),
        h.blocks[0],
        h.blocks[1],
        h.blocks[2],
    )
}

/// The periodic line; `process` comes from `/proc/self/status`, never from smaps, whose reading stops every thread.
pub(crate) fn line(process: Option<[u64; 2]>) {
    tracing::info!("{}", text(process));
    crate::heapcensus::line();
}

pub(crate) fn text(process: Option<[u64; 2]>) -> String {
    let held = Held {
        process,
        code: [crate::pipeline::kept()[3], crate::pipeline::memo_bytes()],
        read_again: crate::pipeline::code_read_again(),
        late: crate::pipeline::late_reads(),
        upload: crate::uploadheld::now_and_peaks(),
        title_xmem: TITLE_XMEM.load(Relaxed) as u64,
        blocks: [crate::texevents::ARENAS.line(), crate::pieces::UPLOADS.line(), crate::retile::SLABS.line()],
    };
    // Anew if no frame has looked for a while.
    crate::cardmem::refresh();
    format!("{}{}", format(&held), crate::cardmem::moved::line())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_peak_between_two_lines_is_said_once() {
        let most = Most::new();
        most.add(900);
        most.sub(700);
        assert_eq!([most.now_and_most(), most.now_and_most()], [[200, 900], [200, 200]]);
        most.add(100);
        assert_eq!(most.now_and_most(), [300, 300]);
    }

    #[test]
    fn the_line_names_every_holder() {
        let held = Held { process: Some([10_000 << 20, 1_600 << 20]), code: [27 << 20, 365 << 20], read_again: [3, 4], late: [11, 12, 13], upload: [96 << 20, 912 << 20, 300 << 20], title_xmem: 700 << 20, blocks: ["made=30 unused=0".to_owned(), "made=2 unused=0".to_owned(), "made=5 unused=0".to_owned()] };
        assert_eq!(
            format(&held),
            "ram_held: anon_file_mb=11600 anon_mb=10000 file_mb=1600 \
             spirv[table_mb=27 memo_mb=365 read_again=3 translated_again=4 late_reads=11 late_elsewhere=12 late_ms=13] upload_mb=96 upload_peak_mb=912 upload_most_since_mb=300 title_xmem_mb=700 texture_blocks[made=30 unused=0] piece_blocks[made=2 unused=0] retile_blocks[made=5 unused=0]"
        );
        assert!(format(&Held::default()).starts_with("ram_held: anon_file_mb=n/a "));
    }
}
