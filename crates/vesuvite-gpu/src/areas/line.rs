//! The areas' memory line of every ten seconds.

use std::fmt::Write;
use std::sync::atomic::Ordering::Relaxed;

use super::book::{Kind, Use};
use super::*;

fn of(name: &str, u: &Use, peak: u64) -> String {
    format!(
        "{name}[areas={} in_ram={} buffers={} asked_mb={:.1} taken_mb={:.1} peak_mb={:.1} waiting_mb={:.1}] ",
        u.areas,
        u.in_ram,
        u.buffers,
        mb(u.asked),
        mb(u.taken),
        mb(peak),
        mb(u.resting)
    )
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

impl Pool {
    pub(super) fn line(&self) -> String {
        let (by, empty) = self.book().figures();
        let get = |c: &AtomicU64| c.load(Relaxed);
        let mut line = "areas: ".to_owned();
        for kind in Kind::ALL {
            line += &of(kind.name(), &by[kind as usize], get(&self.counts.peak[kind as usize]));
        }
        let _ = write!(line, "empty={} given={} freed={} ", empty.areas, get(&self.counts.given), get(&self.counts.freed));
        let others: Vec<String> = OTHERS.iter().zip(&self.counts.others).map(|(name, [n, bytes])| format!("{name}={}/{:.1}mb", get(n), mb(get(bytes)))).collect();
        let _ = write!(line, "title_heap[{}] ", others.join(" "));
        let [ring, first, again, read, card_only] = self.counts.locks.each_ref().map(get);
        let _ = write!(line, "locks[ring={ring} first={first} again={again} read={read} card_only={card_only} read_write={}] ", get(&self.counts.read_write));
        for (name, c) in ["rings_render", "rings_game"].into_iter().zip(&self.counts.rings) {
            let _ = write!(
                line,
                "{name}[in_use={} of={} unsent={} next_unfinished={} same={} first={} ahead_most={} ahead_over_one={}] ",
                get(&c.in_use),
                get(&c.later),
                get(&c.unsent),
                get(&c.next_unfinished),
                get(&c.same),
                get(&c.first),
                get(&c.ahead),
                get(&c.far_ahead)
            );
        }
        let _ = write!(line, "rings_no_frame={} rings_sent_after={} ", get(&self.counts.no_frame), SENT_AFTER.get());
        let [views, past_end, sized, nobodys] = crate::fixed::past_end::AREAS.counts();
        let _ = write!(line, "past_end[root_views={past_end} of={views} sized={sized}] no_title_buffer={nobodys} (graphics heap and list memory: not asked) ");
        let [reads, bytes] = wc::reads();
        let _ = write!(
            line,
            "cpu_reads={reads}/{:.2}mb card_reads={} closed_touched={} not_sent={} no_room={} stray_frees={} address_refused={} sizes_asked={} longest_make_ms={:.1}",
            mb(bytes),
            CARD_READ.get(),
            closed::touched(),
            NOT_SENT.get(),
            NO_ROOM.get(),
            STRAY_FREE.get(),
            Heap::Buffers.elsewhere().get(),
            get(&self.counts.sizes_asked),
            get(&self.counts.longest_make_us) as f64 / 1e3
        );
        line
    }
}

/// The counts since the start.
pub(crate) fn line(frames: f64) {
    let Some(pool) = POOL.get() else { return };
    closed::say();
    tracing::info!("{}", pool.line());
    tracing::info!("{}", pool.ordered.line(frames));
    if let Some(case) = pool.counts.last_in_use.lock().unwrap_or_else(|e| e.into_inner()).take() {
        tracing::warn!("areas: the last ring member in use since the line before: {case}");
    }
    if let Some([used, size, largest]) = crate::hostmem::title_wc_heap_use() {
        tracing::info!("areas: the rest of the title's buffer heap: {:.1} of {:.1} MiB handed out, the largest {:.1}", mb(used), mb(size - BUFFER_AREAS.len), mb(largest));
    }
}
