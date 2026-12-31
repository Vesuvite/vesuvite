//! The lines of a window of 60 frames: counted on the thread that presents, said on the report's (`crate::reporter`).

use super::*;
use crate::reporter::Lines;

pub(super) static LINES: Lines = Lines::new();

/// While frame generation is on: the title's frames a second, and the presents the driver accepted a second since the window before, where it was on all the time between. A line without it is one with frame generation off.
fn two_rates(fps: f64, presents: u64, now: Instant, switched: u32) -> String {
    static BEFORE: Mutex<Option<(Instant, u64, u32)>> = Mutex::new(None);
    let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).replace((now, presents, switched));
    let since = before.filter(|before| before.2 == switched).map(|(at, count, _)| (now.saturating_duration_since(at).as_secs_f64(), presents.saturating_sub(count)));
    match since {
        Some((secs, count)) if secs > 0.0 => format!(" rendered_fps={fps:.1} presented_fps={:.1}", count as f64 / secs),
        _ => format!(" rendered_fps={fps:.1}"),
    }
}

impl Host {
    /// A window of `n` frames and `elapsed` seconds ended with `frame`. What the frame line shows is taken here, so that it is of these frames alone; the other lines take theirs as they are said, a moment later.
    pub(super) fn window_over(&self, frame: u64, n: f64, elapsed: f64, fps_close: FpsWindowClose, capture_id: u64, now: Instant) {
        let fps = n / elapsed;
        // One load while it is off.
        let two_rates = if crate::dlssfg::generated_each() == 0 { String::new() } else { two_rates(fps, crate::overlay::perf::presents_count(), now, crate::dlssfg::switched()) };
        let frame_ms = (elapsed * 1000.0) / n;
        let in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).entries.len();
        let ns_to_ms = |ns: u64| (ns as f64) / 1_000_000.0 / n;
        let (exec_calls_total, prep_ns, submit_ns, submit_cpu_ns, sync_ns, present_wait, reap_ns) =
            if let Some(acc) = &fps_close.log_window {
                (
                    acc.exec_calls,
                    acc.prep_ns,
                    acc.submit_ns,
                    acc.submit_cpu_ns,
                    acc.sync_ns,
                    acc.present_wait,
                    acc.reap_ns,
                )
            } else {
                (
                    PROF_EXEC_CALLS.swap(0, Ordering::Relaxed),
                    PROF_EXEC_PREP_NS.swap(0, Ordering::Relaxed),
                    PROF_EXEC_SUBMIT_NS.swap(0, Ordering::Relaxed),
                    PROF_SUBMIT_CPU_NS.swap(0, Ordering::Relaxed),
                    PROF_WAIT_SYNC_NS.swap(0, Ordering::Relaxed),
                    PROF_PRESENT_WAIT.take(),
                    PROF_WAIT_REAP_NS.swap(0, Ordering::Relaxed),
                )
            };
        let exec_calls = exec_calls_total as f64 / n;
        let prep_ms = ns_to_ms(prep_ns);
        let submit_ms = ns_to_ms(submit_ns);
        let submit_cpu_ms = ns_to_ms(submit_cpu_ns);
        let sync_ms = ns_to_ms(sync_ns);
        let hazard_ms = ns_to_ms(PROF_WAIT_HAZARD_NS.swap(0, Ordering::Relaxed));
        let late_met_ms = ns_to_ms(PROF_WAIT_LATE_MET_NS.swap(0, Ordering::Relaxed));
        let reset_ms = ns_to_ms(PROF_WAIT_RESET_NS.swap(0, Ordering::Relaxed));
        let idle_ms = ns_to_ms(PROF_WAIT_IDLE_NS.swap(0, Ordering::Relaxed));
        let exec_lock_ms = ns_to_ms(PROF_EXEC_LOCK_WAIT_NS.swap(0, Ordering::Relaxed));
        let reap_ms = ns_to_ms(reap_ns);
        let b = PROF_SYNC_BACKS.swap(0, Ordering::Relaxed);
        let m = PROF_SYNC_MAPPED.swap(0, Ordering::Relaxed);
        let c = PROF_SYNC_CAP.swap(0, Ordering::Relaxed);
        let o = PROF_SYNC_OTHER.swap(0, Ordering::Relaxed);
        let idle_c = PROF_WAIT_IDLE_CNT.swap(0, Ordering::Relaxed);
        let haz_c = PROF_HAZARD_CNT.swap(0, Ordering::Relaxed);
        let lsig_c = PROF_LATE_SIGNALS.swap(0, Ordering::Relaxed);
        let order_exact = take_late_met_exact();
        let [order_ffw, order_fvw] = crate::queue::take_forced();
        let (race_copies, race_bytes) = crate::shadow::Shadow::race_stats();
        let t = SUBMIT_TALLY.take();
        let per_frame = |s: SubmitSource| t[s as usize] as f64 / n;
        let (sub_main, sub_copy, sub_pre, sub_present) = (per_frame(SubmitSource::Main), per_frame(SubmitSource::Copy), per_frame(SubmitSource::Staged), per_frame(SubmitSource::Present));
        let (sub_wait, sub_bridge, sub_sparse, sub_other) = (per_frame(SubmitSource::Wait), per_frame(SubmitSource::Bridge), per_frame(SubmitSource::Sparse), per_frame(SubmitSource::Other));
        // The two parts of the lines that do something: they stay on this thread, and the line says what they cost it.
        let began = Instant::now();
        crate::list::releases::window_over();
        let released = Instant::now();
        let homeless = crate::descriptor::cardrec::report::homeless();
        let here = [released.duration_since(began), released.elapsed()].map(|took| took.as_secs_f64() * 1e3);
        // A capture's own data and no line: it is due before the capture can end.
        if fps_close.flush_shaders {
            crate::cardzones::flush_veprof_shader_timings(capture_id);
        }
        let (backend, ended) = (self.backend, Instant::now());
        LINES.say(move || {
            let began = Instant::now();
            let rss_mb = read_rss_mb();
            let present_wait_str = format_present_wait(present_wait, n);
            let (dw, dr, dfw, dfs) = backend.descriptor_frame_stats();
            static PREV_DESC_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
            let desc_writes = dw.saturating_sub(PREV_DESC_STATS[0].swap(dw, Ordering::Relaxed));
            let desc_replayed = dr.saturating_sub(PREV_DESC_STATS[1].swap(dr, Ordering::Relaxed));
            let desc_flip_waits = dfw.saturating_sub(PREV_DESC_STATS[2].swap(dfw, Ordering::Relaxed));
            let desc_flip_skips = dfs.saturating_sub(PREV_DESC_STATS[3].swap(dfs, Ordering::Relaxed));
            let drops = crate::draw::take_drop_report();
            tracing::info!(
                "fps_telemetry: frame={frame} fps={fps:.1} frame_ms={frame_ms:.2} rss_mb={rss_mb:.0} in_flight_batches={in_flight} exec_calls={exec_calls:.1} prep_ms={prep_ms:.2} submit_ms={submit_ms:.2} submit_cpu_ms={submit_cpu_ms:.2} sync_ms={sync_ms:.2} hazard_ms={hazard_ms:.2} late_met_ms={late_met_ms:.2} reset_ms={reset_ms:.2} idle_ms={idle_ms:.2} {present_wait_str} reap_ms={reap_ms:.2} sync_cnts=[b={b},m={m},c={c},o={o},idle={idle_c},haz={haz_c},lsig={lsig_c}] desc_writes={desc_writes} desc_replayed={desc_replayed} desc_flip_waits={desc_flip_waits} desc_flip_skips={desc_flip_skips} race_copies={race_copies} race_bytes={race_bytes} submits=[main={sub_main:.1},copy={sub_copy:.1},pre={sub_pre:.1},present={sub_present:.1},wait={sub_wait:.1},bridge={sub_bridge:.1},sparse={sub_sparse:.1},other={sub_other:.1}] order=[exact={order_exact},ffw={order_ffw},fvw={order_fvw}] {drops} exec_lock_ms={exec_lock_ms:.2}{two_rates}"
            );
            crate::cardzones::report_if_enabled(homeless.as_ref());
            if let Some(line) = super::super::stats::x1_line() {
                tracing::warn!("faults: {line}");
            }
            if let Some(acc) = &fps_close.log_window {
                if acc.has_prep_data() {
                    tracing::info!(
                        "{}",
                        format_veprof_prep_phases_line(acc, n, super::super::stats::vk_stats_log_enabled())
                    );
                }
            } else if let Some(line) = super::super::execute::prep_phases_line(n) {
                tracing::info!("{line}");
            }
            if let Some(line) = crate::list::packets_line(n) {
                tracing::info!("{line}");
            }
            for line in crate::list::waits_lines() {
                tracing::info!("{line}");
            }
            crate::packets::check::report();
            if let Some((ss_c, ss_b, rb_c, rb_b)) = fps_close.transfer_log {
                let mb_per_frame = |bytes: u64| (bytes as f64) / (1024.0 * 1024.0) / n;
                let cnt_per_frame = |cnt: u64| (cnt as f64) / n;
                let cs_b = COPY_STAT_COPY_SEND_BYTES.swap(0, Ordering::Relaxed);
                let cs_c = COPY_STAT_COPY_SEND_CNT.swap(0, Ordering::Relaxed);
                let sy_b = COPY_STAT_CARD_SYNC_BYTES.swap(0, Ordering::Relaxed);
                let sy_c = COPY_STAT_CARD_SYNC_CNT.swap(0, Ordering::Relaxed);
                let cf_b = COPY_STAT_CARD_FETCH_BYTES.swap(0, Ordering::Relaxed);
                let cf_c = COPY_STAT_CARD_FETCH_CNT.swap(0, Ordering::Relaxed);
                let dedup = COPY_STAT_DEDUPED.swap(0, Ordering::Relaxed);
                let coal = COPY_STAT_COALESCED.swap(0, Ordering::Relaxed);
                let waw = COPY_STAT_WAW_BARRIERS.swap(0, Ordering::Relaxed);
                tracing::info!(
                    "copy_stats: frame={frame} copy_send={:.1}/{:.2}MB small_send={:.1}/{:.2}MB card_sync={:.1}/{:.2}MB card_fetch={:.1}/{:.2}MB readback={:.1}/{:.2}MB deduped={:.1} coalesced={:.1} waw_barriers={:.1}",
                    cnt_per_frame(cs_c),
                    mb_per_frame(cs_b),
                    cnt_per_frame(ss_c),
                    mb_per_frame(ss_b),
                    cnt_per_frame(sy_c),
                    mb_per_frame(sy_b),
                    cnt_per_frame(cf_c),
                    mb_per_frame(cf_b),
                    cnt_per_frame(rb_c),
                    mb_per_frame(rb_b),
                    cnt_per_frame(dedup),
                    cnt_per_frame(coal),
                    cnt_per_frame(waw),
                );
            }
            tracing::info!("report_lines: ms={:.2} begun_after_ms={:.2} on_the_presenting_thread=[releases_ms={:.3},homeless_ms={:.3}]", began.elapsed().as_secs_f64() * 1e3, began.duration_since(ended).as_secs_f64() * 1e3, here[0], here[1]);
        });
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn two_rates_are_counted_anew_at_each_change() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        assert_eq!(two_rates(60.0, 100, at(1), 1), " rendered_fps=60.0", "no window before it to count from");
        assert_eq!(two_rates(60.0, 338, at(3), 1), " rendered_fps=60.0 presented_fps=119.0");
        assert_eq!(two_rates(60.0, 500, at(5), 3), " rendered_fps=60.0", "off and on again between two lines");
        assert_eq!(two_rates(60.0, 740, at(7), 3), " rendered_fps=60.0 presented_fps=120.0");
    }

    #[test]
    fn a_window_goes_on_until_the_lines_of_the_last_one_are_out() {
        let _alone = crate::cardzones::veprof_test_lock();
        let clear = || *PRESENT_TIMERS.lock().unwrap_or_else(|e| e.into_inner()) = PresentTimers::new();
        clear();
        let start = Instant::now();
        let presents = |nth: u32, last_said| advance_present_timers(start + Duration::from_millis(10) * nth, 0, last_said).1;
        assert_eq!(presents(0, true), None, "the first window begins");
        assert!((1..=75).all(|nth| presents(nth, false).is_none()), "60 frames are over and the last lines are not out");
        let (frames, seconds) = presents(76, true).expect("they are out");
        assert!(frames == 76.0 && (seconds - 0.76).abs() < 1e-6, "none of its frames is lost: {frames} {seconds}");
        assert!((77..=135).all(|nth| presents(nth, true).is_none()));
        assert_eq!(presents(136, true).expect("60 frames later").0, 60.0);
        clear();
    }
}
