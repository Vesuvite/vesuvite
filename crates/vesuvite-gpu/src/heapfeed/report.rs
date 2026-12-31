#[allow(unused_imports)]
use super::lanes::Counts;
use super::*;

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: what announcements queued per frame, by [`Event`], and what that cost them and the sends. (What the copy queue was sent, and the submissions put behind it: `crate::host` `copy_line`.)
pub(crate) fn line(frames: f64) {
    let (counts, lanes) = LANES.counts();
    let [faulted, take_us] = [&FAULTED, &TAKE_US].map(|c| c.swap(0, Ordering::Relaxed));
    crate::watch::prep_cost_line(frames);
    crate::shadow::dirty_cost_line(frames);
    crate::descriptor::host::drawstat::sources_line(frames);
    if !made() {
        return;
    }
    // Megabytes, megabytes, milliseconds.
    let [compared, changed, ms] = RESENT.counts().map(|n| n as f64 / 1e6 / frames);
    tracing::info!("{} whole_region[compared_mb={compared:.2} sent_mb={changed:.3} compare_us={:.0}] {}", format_cost(&counts, lanes, [faulted, take_us, ARENAS_MADE.load(Ordering::Relaxed)], frames), ms * 1e3, LANES.direct.lines().map_or_else(String::new, |lines| lines.line(frames)));
    lie_line(frames);
}

const EVENT_TAGS: [&str; EVENTS] =
    ["write_back", "write_back_all", "flip", "transient_release", "transient_kick", "transient_retired", "material", "record_pool", "instance_lists", "layer"];

fn by_event(events: &[[u64; 2]; EVENTS], frames: f64) -> String {
    let named = EVENT_TAGS.iter().zip(events).filter(|(_, e)| e[0] != 0);
    named.map(|(tag, e)| format!("{tag}={:.1}/{:.2}", e[0] as f64 / frames, e[1] as f64 / 1e6 / frames)).collect::<Vec<_>>().join(" ")
}

/// The feed's cost per frame on one line: copies queued and their megabytes; the threads that queued, their microseconds reading and queueing, and waiting for a lane; the sends' microseconds taking the copies; ranges refused, dropped and faulted; the upload arenas made since the start; then what was written into the card's memory with no copy, and the copies of such memory made behind another copy (`behind`) or while its last use was on the card (`in_use`) or as its bytes kept changing (`changing`).
fn format_cost(c: &Counts, lanes: usize, [faulted, take_us, arenas_made]: [u64; 3], frames: f64) -> String {
    let sums = |events: &[[u64; 2]; EVENTS]| [0, 1].map(|i| events.iter().map(|e| e[i]).sum::<u64>() as f64 / frames);
    let ([copies, bytes], [writes, written]) = (sums(&c.events), sums(&c.direct));
    let per = |n: u64| n as f64 / frames;
    format!(
        "feed_cost: per frame copies={copies:.1} mb={:.2} lanes={lanes} copy_us={:.0} wait_us={:.0} waits={:.1} take_us={:.0} \
         refused={:.2} dropped={:.2} faulted={:.2} arenas_made_mb={} by_event[{}] direct[writes={writes:.1} mb={:.2} us={:.0} behind={:.1} in_use={:.1} changing={:.1} by_event[{}]]",
        bytes / 1e6,
        per(c.busy_ns / 1_000),
        per(c.wait_ns / 1_000),
        per(c.waits),
        per(take_us),
        per(c.refused[0]),
        per(c.dropped[0]),
        per(faulted),
        arenas_made >> 20,
        by_event(&c.events, frames),
        written / 1e6,
        per(c.direct_ns / 1_000),
        per(c.behind),
        per(c.in_use),
        per(c.changing),
        by_event(&c.direct, frames),
    )
}

#[cfg(test)]
mod cost_tests {
    use super::*;

    #[test]
    fn the_cost_line_sums_the_events_and_names_what_threads_waited() {
        let mut c = Counts::default();
        c.events[Event::WriteBack as usize] = [20, 4_000_000];
        c.events[Event::Layer as usize] = [10, 2_000_000];
        (c.refused, c.dropped) = ([2, 64], [4, 128]);
        (c.busy_ns, c.waits, c.wait_ns) = (3_000_000, 30, 900_000);
        c.direct[Event::TransientRelease as usize] = [4, 1_000_000];
        (c.direct_ns, c.behind, c.in_use, c.changing) = (80_000, 2, 6, 4);
        let mut twice = c;
        twice.add(&Counts::default());
        assert_eq!(
            format_cost(&twice, 7, [6, 40, 5 << 20], 2.0),
            "feed_cost: per frame copies=15.0 mb=3.00 lanes=7 copy_us=1500 wait_us=450 waits=15.0 take_us=20 \
             refused=1.00 dropped=2.00 faulted=3.00 arenas_made_mb=5 by_event[write_back=10.0/2.00 layer=5.0/1.00] \
             direct[writes=2.0 mb=0.50 us=40 behind=1.0 in_use=3.0 changing=2.0 by_event[transient_release=2.0/0.50]]"
        );
        twice.add(&c);
        assert!(format_cost(&twice, 7, [0; 3], 1.0).contains("copies=60.0 mb=12.00"));
    }

    #[test]
    fn event_tags_follow_the_event_order() {
        assert_eq!(EVENT_TAGS[Event::WriteBack as usize], "write_back");
        assert_eq!(EVENT_TAGS[Event::Material as usize], "material");
        assert_eq!(Event::Layer as usize, EVENTS - 1);
    }
}
