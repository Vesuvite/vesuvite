//! The mip handles' work a submission puts ahead of its lists (`crate::mips::Op`): one list for all of it, or as many as it takes to leave a bad texture out ([`super::batches`]).

use std::collections::BTreeSet;
use std::sync::Arc;

use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, LegacyBarrier, ResourceState, TextureBarrier, TextureCopyLocation};

use super::batches::{LISTS, batches, halves};
use super::*;
use crate::mips::{Numbered, Op};
use crate::texevents::Hosted;

struct Seen {
    hosted: Arc<Hosted>,
    image: ImageId,
    state: u32,
    initialized: bool,
}
fn init_layout_for_state(state: u32) -> (u32, u32) {
    if state == ResourceState::COPY_DEST.0 {
        (BarrierLayout::COPY_DEST.0, BarrierAccess::COPY_DEST.0)
    } else if state == ResourceState::COPY_SOURCE.0 {
        (BarrierLayout::COPY_SOURCE.0, BarrierAccess::COPY_SOURCE.0)
    } else if state == ResourceState::ALL_SHADER_RESOURCE.0
        || state == ResourceState::PIXEL_SHADER_RESOURCE.0
        || state == ResourceState::NON_PIXEL_SHADER_RESOURCE.0
    {
        (BarrierLayout::SHADER_RESOURCE.0, BarrierAccess::SHADER_RESOURCE.0)
    } else {
        (BarrierLayout::COMMON.0, BarrierAccess::COMMON.0)
    }
}
fn find(seen: &mut Vec<Seen>, hosted: &Arc<Hosted>) -> Option<usize> {
    if let Some(i) = seen.iter().position(|s| Arc::ptr_eq(&s.hosted, hosted)) {
        return Some(i);
    }
    let &image = hosted.texture(crate::texevents::Maker::Drain)?;
    let initialized = hosted.ready();
    let state = if initialized { hosted.rest() } else { ResourceState::COPY_DEST.0 };
    seen.push(Seen { hosted: hosted.clone(), image, state, initialized });
    Some(seen.len() - 1)
}
fn move_to(
    backend: &'static dyn HostBackend,
    cmd: CmdListHandle,
    seen: &mut [Seen],
    i: usize,
    state: u32,
    barriers: &mut Vec<LegacyBarrier>,
) {
    if !seen[i].initialized {
        if !barriers.is_empty() {
            backend.cmd_legacy_barriers(cmd, &std::mem::take(barriers));
        }
        let (layout, access) = init_layout_for_state(state);
        let init = TextureBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::ALL.0],
            access: [BarrierAccess::COMMON.0, access],
            layout: [BarrierLayout::UNDEFINED.0, layout],
            image: seen[i].image,
            sub: crate::barriers::WHOLE,
            discard: true,
        };
        backend.cmd_barrier(cmd, &[], &[init], &[]);
        seen[i].initialized = true;
        seen[i].state = state;
    } else if seen[i].state != state {
        barriers.push(LegacyBarrier::ImageTransition {
            image: seen[i].image,
            subresource: u32::MAX,
            before: seen[i].state,
            after: state,
        });
        seen[i].state = state;
    }
}

/// The texture an op fills or shows, by address, and the one it copies from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Touches {
    target: usize,
    from: Option<usize>,
}

impl Touches {
    fn of(op: &Op) -> Self {
        let from = match op {
            Op::Copy { from, .. } => Some(Arc::as_ptr(from) as usize),
            Op::Upload { .. } | Op::Shows { .. } => None,
        };
        Self { target: Arc::as_ptr(op.target()) as usize, from }
    }
}

/// The textures none of whose ops may go, `failed` and every one filled from such a one: a texture's work goes whole or not at all, as a list that fills part of a fresh image leaves the rest to one that drops its contents.
fn left_out(ops: &[Touches], failed: BTreeSet<usize>) -> BTreeSet<usize> {
    let mut filled_from: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for op in ops {
        if let Some(from) = op.from {
            filled_from.entry(from).or_default().push(op.target);
        }
    }
    let mut open: Vec<usize> = failed.iter().copied().collect();
    let mut out = failed;
    while let Some(texture) = open.pop() {
        for &target in filled_from.get(&texture).into_iter().flatten() {
            if out.insert(target) {
                open.push(target);
            }
        }
    }
    out
}

/// What became of a list of handle work.
#[derive(Default)]
struct Outcome {
    /// The textures all of whose work went.
    sent: BTreeSet<usize>,
    /// For the next drain.
    back: Vec<Numbered>,
    /// The list's whole work, which the card's side refused to record: some texture of it is bad.
    refused: Vec<Numbered>,
}

fn texture_of((_, op): &Numbered) -> usize {
    Arc::as_ptr(op.target()) as usize
}

impl Host {
    pub(crate) fn mips_send(&self, number: u64) {
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        let ops = crate::mips::without_given_up(ops);
        let mut unsent: BTreeSet<usize> = ops.iter().map(texture_of).collect();
        let mut open = batches(ops, texture_of, |(_, op)| op.target().refusals() > 0);
        let mut back = Vec::new();
        for _ in 0..LISTS {
            let Some(batch) = open.pop() else { break };
            let mut out = self.mips_batch(number, batch, &unsent);
            unsent.retain(|texture| !out.sent.contains(texture));
            back.append(&mut out.back);
            if out.refused.is_empty() {
                continue;
            }
            match halves(out.refused, texture_of) {
                Ok([first, second]) => open.extend([second, first]),
                Err(one) => {
                    let bad = one.iter().map(texture_of).collect();
                    back.append(&mut crate::mips::refused(one, &bad, "a copy the card refuses"));
                }
            }
        }
        back.extend(open.into_iter().flatten());
        crate::mips::requeue(back);
    }

    /// Sends `ops` in one list; `unsent`: the textures with work of this drain not sent yet.
    fn mips_batch(&self, number: u64, mut ops: Vec<Numbered>, unsent: &BTreeSet<usize>) -> Outcome {
        let Ok(cmd) = self.acquire_helper_list(QueueKind::Graphics) else {
            tracing::warn!("host: mips_send failed to create command list");
            return Outcome { back: ops, ..Outcome::default() };
        };
        let mut retile_op_idxs = Vec::new();
        let mut retile_jobs = Vec::new();
        for (op_idx, (_, op)) in ops.iter_mut().enumerate() {
            if let Op::Upload { retile, .. } = op
                && let Some(job) = retile.take()
            {
                retile_op_idxs.push(op_idx);
                retile_jobs.push(job);
            }
        }
        let ok = crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
        let mut extra_held: Vec<OwnedBuffer> = Vec::new();
        let mut refused = BTreeSet::new();
        let mut detiled_by_cpu = vec![false; retile_jobs.len()];
        for (job_i, &op_idx) in retile_op_idxs.iter().enumerate() {
            if ok.get(job_i) {
                continue;
            }
            let Op::Upload { into, buffer, copies, .. } = &mut ops[op_idx].1 else { continue };
            let old_at = retile_jobs[job_i].dst_at();
            let recovered = retile_jobs[job_i]
                .cpu_fallback()
                .filter(|&(_, cpu_at)| rebase_footprints(copies, old_at, cpu_at))
                .map(|(cpu_buf, _)| std::mem::replace(buffer, cpu_buf));
            if let Some(old) = recovered {
                extra_held.push(old);
                detiled_by_cpu[job_i] = true;
            } else {
                refused.insert(Arc::as_ptr(into) as usize);
            }
        }
        let touches: Vec<Touches> = ops.iter().map(|(_, op)| Touches::of(op)).collect();
        let targets: BTreeSet<usize> = touches.iter().map(|t| t.target).collect();
        // A texture filled from one with work still to be sent waits for all of it: the source is whole only then.
        let blocked = touches.iter().filter(|t| t.from.is_some_and(|from| unsent.contains(&from) && !targets.contains(&from))).map(|t| t.target);
        let out = left_out(&touches, blocked.chain(refused.iter().copied()).collect());
        let keep: Vec<bool> = touches.iter().map(|t| !out.contains(&t.target)).collect();
        // Each job with the place among the kept ops it goes back to if the list is not sent (none: the CPU detiled instead).
        let places: Vec<usize> = keep.iter().scan(0, |next, &keep| Some(std::mem::replace(next, *next + usize::from(keep)))).collect();
        let mut jobs: Vec<(Option<usize>, crate::retile::RetileJob)> = Vec::with_capacity(retile_jobs.len());
        for ((op_idx, job), by_cpu) in retile_op_idxs.into_iter().zip(retile_jobs).zip(detiled_by_cpu) {
            if by_cpu {
                jobs.push((None, job));
            } else if keep[op_idx] {
                jobs.push((Some(places[op_idx]), job));
            } else {
                // Recorded again by the next drain, or given up; what this list has of it still reads and writes its memory.
                extra_held.push(job.upload_buffer());
                if let Op::Upload { buffer, .. } = &ops[op_idx].1 {
                    extra_held.push(buffer.clone());
                }
                ops[op_idx].1.with_retile(job);
            }
        }
        let (kept, left): (Vec<_>, Vec<_>) = ops.into_iter().zip(&keep).partition(|(_, keep)| **keep);
        let ops: Vec<Numbered> = kept.into_iter().map(|(op, _)| op).collect();
        let back = crate::mips::refused(left.into_iter().map(|(op, _)| op).collect(), &refused, "a detile neither the card nor the CPU did");
        let mut seen: Vec<Seen> = Vec::new();
        let mut shows = Vec::new();
        self.record_mips(cmd, &ops, &mut seen, &mut shows);
        if seen.is_empty() && shows.is_empty() {
            self.give_back_unsent_helper(QueueKind::Graphics, cmd);
            return Outcome { back, ..Outcome::default() };
        }
        let sent = ops.iter().map(texture_of).collect();
        let drained_hosts: Vec<Arc<Hosted>> = seen.iter().map(|s| s.hosted.clone()).collect();
        let faulted = self.backend.cmd_fault(cmd).is_some();
        if let Err((_, mut ops, jobs, _)) = self.submit_cmd_async(cmd, (seen, ops, jobs, extra_held), "mips") {
            for (op, job) in jobs {
                if let Some(op) = op {
                    ops[op].1.with_retile(job);
                }
            }
            // One that would not close says nothing of its textures.
            if faulted {
                return Outcome { back, refused: ops, ..Outcome::default() };
            }
            return Outcome { back: back.into_iter().chain(ops).collect(), ..Outcome::default() };
        }
        for hosted in drained_hosts {
            hosted.drained();
            hosted.accepted();
        }
        for (handle, hosted) in &shows {
            hosted.set_sent(number);
            crate::texevents::handle_sent(*handle, hosted);
            crate::mips::sent(*handle);
        }
        Outcome { sent, back, refused: Vec::new() }
    }

    /// Records `ops` into `cmd` and leaves every texture they touch in its resting state.
    fn record_mips(&self, cmd: CmdListHandle, ops: &[Numbered], seen: &mut Vec<Seen>, shows: &mut Vec<(u64, Arc<Hosted>)>) {
        let mut barriers: Vec<LegacyBarrier> = Vec::new();
        for (_, op) in ops {
            match op {
                Op::Upload { into, buffer, copies, .. } => {
                    let Some(i) = find(seen, into) else {
                        lost(Loss::UploadSkipped, || op.said());
                        continue;
                    };
                    move_to(self.backend, cmd, seen, i, ResourceState::COPY_DEST.0, &mut barriers);
                    if !barriers.is_empty() {
                        self.backend.cmd_legacy_barriers(cmd, &std::mem::take(&mut barriers));
                    }
                    for &(subresource, footprint) in copies {
                        let dst = TextureCopyLocation::SubresourceIndex { image: seen[i].image, subresource };
                        let src = TextureCopyLocation::PlacedFootprint { buffer: buffer.id(), footprint };
                        self.backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
                        COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                    }
                    into.book().copied(copies.iter().map(|(_, f)| footprint_bytes(f)).sum());
                }
                Op::Copy { from, into, subresources } => {
                    let (Some(f), Some(i)) = (find(seen, from), find(seen, into)) else {
                        lost(Loss::UploadSkipped, || op.said());
                        continue;
                    };
                    into.book().copied(0);
                    move_to(self.backend, cmd, seen, f, ResourceState::COPY_SOURCE.0, &mut barriers);
                    move_to(self.backend, cmd, seen, i, ResourceState::COPY_DEST.0, &mut barriers);
                    if !barriers.is_empty() {
                        self.backend.cmd_legacy_barriers(cmd, &std::mem::take(&mut barriers));
                    }
                    for &(source, destination) in subresources {
                        let dst = TextureCopyLocation::SubresourceIndex {
                            image: seen[i].image,
                            subresource: destination,
                        };
                        let src = TextureCopyLocation::SubresourceIndex {
                            image: seen[f].image,
                            subresource: source,
                        };
                        self.backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
                    }
                }
                Op::Shows { handle, hosted } => {
                    match find(seen, hosted) {
                        None => lost(Loss::UploadSkipped, || op.said()),
                        Some(i) if !seen[i].initialized => lost(Loss::ShownUnfilled, || op.said()),
                        Some(_) => {}
                    }
                    shows.push((*handle, hosted.clone()));
                }
            }
        }
        for i in 0..seen.len() {
            let rest = seen[i].hosted.rest();
            move_to(self.backend, cmd, seen, i, rest, &mut barriers);
        }
        if !barriers.is_empty() {
            self.backend.cmd_legacy_barriers(cmd, &barriers);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops(ops: &[(Option<usize>, usize)]) -> Vec<Touches> {
        ops.iter().map(|&(from, target)| Touches { target, from }).collect()
    }

    #[test]
    fn a_refused_texture_takes_every_texture_filled_from_it_along_and_no_other() {
        // 1 is refused; 2 is filled from it and 3 from 2; 4 only gives 1 a level, and 5 is filled from 4.
        let work = ops(&[(None, 1), (Some(1), 2), (Some(2), 3), (None, 3), (None, 4), (Some(4), 5), (Some(4), 1)]);
        assert_eq!(left_out(&work, BTreeSet::from([1])), BTreeSet::from([1, 2, 3]));
        assert_eq!(left_out(&work, BTreeSet::new()), BTreeSet::new());
    }

    #[test]
    fn a_texture_refused_by_a_later_op_leaves_out_its_earlier_ones_and_those_filled_from_them() {
        // 3 is filled from 2 before 2's source fails.
        let work = ops(&[(None, 2), (Some(2), 3), (Some(1), 2)]);
        assert_eq!(left_out(&work, BTreeSet::from([1])), BTreeSet::from([1, 2, 3]));
    }
}
