//! Startup shared-RAM area allocation with coalescing and card-address hole skipping.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use super::{Home, MAPPED_AT_START, MAPPED_ON_SMALL, Pool, STEP_ON_SMALL, UNIT};

impl Pool {
    /// Backs `wanted` contiguous `len`-byte RAM areas with one coalesced range starting at `at`.
    fn try_ram_run(&self, at: u64, wanted: u64, len: u64) -> Result<(), crate::fixed::MakeRefused> {
        let _making = self.making.lock().unwrap_or_else(|e| e.into_inner());
        let total = wanted * len;
        let began = Instant::now();
        self.card.area(at, total, Home::Ram)?;
        self.counts.longest_make_us.fetch_max(began.elapsed().as_micros() as u64, Relaxed);
        self.card.zero(at, total);
        let mut book = self.book();
        for i in 0..wanted {
            let part = at + i * len;
            book.add(part, len, Home::Ram);
            self.live.area(self.place(part));
        }
        Ok(())
    }

    /// Startup shared-RAM areas: one coalesced buffer first (avoiding WDDM capture-replay fragmentation), skipping any driver-refused VA hole inside `BUFFER_AREAS`, and falling back to per-area chunks if coalesced sizes are address-refused.
    fn first_ram(&self, wanted: u64, len: u64) -> Result<[u64; 2], String> {
        let total = wanted * len;
        let (ram_from, ram_end) = self.addresses(Home::Ram);
        let (mapped_from, mapped_end) = self.addresses(Home::Mapped);
        let spans = [(ram_from, ram_end), (mapped_from, mapped_end)];
        let mut skipped = 0u64;
        for (from, end) in spans {
            let mut at = from;
            while end.saturating_sub(at) >= total {
                match self.try_ram_run(at, wanted, len) {
                    Ok(()) => {
                        if at != ram_from {
                            tracing::warn!(
                                wanted = format_args!("{ram_from:#x}"),
                                placed = format_args!("{at:#x}"),
                                bytes = total,
                                skipped,
                                "areas: startup shared RAM relocated past driver-refused card address(es) inside buffer areas"
                            );
                        }
                        return Ok([0, total]);
                    }
                    Err(err) if err.address_refused => {
                        skipped += 1;
                        tracing::warn!(
                            at = format_args!("{at:#x}"),
                            bytes = total,
                            skipped,
                            why = crate::fixed::why_not_made(),
                            "areas: driver refused card address for coalesced startup RAM range; trying next slot"
                        );
                        at += total;
                    }
                    Err(_) => {
                        return Err(format!("0 of the {wanted} areas of {} MiB of RAM for the title's buffers were made ({})", len >> 20, crate::fixed::why_not_made()));
                    }
                }
            }
        }
        let mut best_run = 0u64;
        for (from, end) in spans {
            let mut at = from;
            let mut run = 0u64;
            while end.saturating_sub(at) >= len {
                match self.try_ram_run(at, 1, len) {
                    Ok(()) => {
                        run += 1;
                        best_run = best_run.max(run);
                        if run == wanted {
                            let start = at + len - total;
                            tracing::warn!(
                                wanted = format_args!("{ram_from:#x}"),
                                placed = format_args!("{start:#x}"),
                                areas = wanted,
                                area_bytes = len,
                                skipped,
                                "areas: startup shared RAM placed as contiguous per-area chunks after coalesced address refusals"
                            );
                            return Ok([0, self.book().areas() as u64 * len]);
                        }
                        at += len;
                    }
                    Err(err) if err.address_refused => {
                        skipped += 1;
                        tracing::warn!(
                            at = format_args!("{at:#x}"),
                            bytes = len,
                            run,
                            skipped,
                            why = crate::fixed::why_not_made(),
                            "areas: driver refused card address for startup RAM chunk; skipping slot"
                        );
                        run = 0;
                        at += len;
                    }
                    Err(_) => {
                        return Err(format!("{run} of the {wanted} areas of {} MiB of RAM for the title's buffers were made ({})", len >> 20, crate::fixed::why_not_made()));
                    }
                }
            }
        }
        Err(format!("{best_run} of the {wanted} areas of {} MiB of RAM for the title's buffers were made ({})", len >> 20, crate::fixed::why_not_made()))
    }

    /// Makes the start's areas of what the CPU writes: mapped card memory, or RAM where `ram` is the way, and where the card gives none. The bytes of each; an error where RAM is the way and not all of it was made, as nothing else could take its place.
    pub(super) fn first_written(&self, ram: bool) -> Result<[u64; 2], String> {
        let (wanted, len) = if self.small { (MAPPED_ON_SMALL, STEP_ON_SMALL) } else { (MAPPED_AT_START, UNIT) };
        self.no_more_mapped.store(ram, Relaxed);
        if ram {
            return self.first_ram(wanted, len);
        }
        for made in 0..wanted {
            if !self.grow(made as usize, Home::Mapped, len) {
                tracing::error!(made, wanted, "areas: the card gave less memory the CPU can map; the rest of what the CPU writes goes to RAM");
                break;
            }
        }
        let made = self.book().areas() as u64 * len;
        if made != 0 {
            return Ok([made, 0]);
        }
        if !self.grow(0, Home::Ram, len) {
            tracing::error!("areas: no memory at all could be mapped at their addresses; the title's buffers stay on the way they took before");
        }
        Ok([0, self.book().areas() as u64 * len])
    }
}
