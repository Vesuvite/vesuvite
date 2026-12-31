use vesuvite_gpu_abi::MappedCardStats;

fn tenths(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / f64::from(1 << 20))
}

/// Each block as `used/taken` MiB with its peak and what went to RAM since the start.
fn text(m: &MappedCardStats) -> String {
    let blocks: Vec<String> = m
        .blocks
        .iter()
        .map(|b| format!("{}={}/{} peak={} in_ram={}/{}mb", b.name, tenths(b.used), b.taken >> 20, tenths(b.peak), b.moved, tenths(b.moved_bytes)))
        .collect();
    format!("mapped_card[{}] refused={} asked_after_start={}", blocks.join(" "), m.refused, m.asked_after_start)
}

/// The mapped card memory taken at start, every ten seconds: nothing of it changes but what is used.
pub(super) fn line() {
    if let Some(stats) = crate::backend::backend().and_then(|b| b.memory_stats()) {
        tracing::info!("{}", text(&stats.mapped));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::MappedBlockStats;

    #[test]
    fn the_line_names_every_block_and_what_went_to_ram() {
        let mut m = MappedCardStats { refused: 1, ..Default::default() };
        m.blocks = ["tables", "set0", "directory", "upload", "answers", "windows"].map(|name| MappedBlockStats { name, ..Default::default() });
        m.blocks[0] = MappedBlockStats { name: "tables", taken: 72 << 20, used: 28 << 20, peak: 65 << 19, moved: 3, moved_bytes: 12 << 20 };
        assert_eq!(
            text(&m),
            "mapped_card[tables=28.0/72 peak=32.5 in_ram=3/12.0mb set0=0.0/0 peak=0.0 in_ram=0/0.0mb directory=0.0/0 peak=0.0 in_ram=0/0.0mb \
             upload=0.0/0 peak=0.0 in_ram=0/0.0mb answers=0.0/0 peak=0.0 in_ram=0/0.0mb windows=0.0/0 peak=0.0 in_ram=0/0.0mb] refused=1 asked_after_start=0"
        );
    }
}
