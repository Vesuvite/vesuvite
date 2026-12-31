//! Frame generation's turn at every present of the title: the one place that takes the frame's inputs, switches on and off, and says whether a picture goes ahead of the title's own.

use super::*;

/// Two held for a frame, and what the presentation engine keeps for itself.
const SWAPCHAIN_PICTURES: u32 = 6;

/// Second pictures asked for one after another and not given in time, after which it is off.
pub(super) const MOST_WITHOUT_SECOND: u64 = 120;

/// Set as the host shuts down: nothing is generated or switched on from there on.
static CLOSED: AtomicBool = AtomicBool::new(false);
/// How the swapchain's pictures were when one was acquired last.
static SHOWN_AS: Mutex<Option<ShownAs>> = Mutex::new(None);

/// Size and format of a picture of the swapchain.
pub(crate) type ShownAs = ([u32; 2], vesuvite_gpu_abi::DxgiFormat);

static OWNER: Mutex<Option<Owner>> = Mutex::new(None);
static WITHOUT_SECOND: AtomicU64 = AtomicU64::new(0);

/// A few loads while it is off.
#[inline]
fn engaged() -> bool {
    generated_each() != 0 || wanted().1 != 0
}

fn wish(images: u32) -> vesuvite_gpu_abi::BackendResult<()> {
    crate::backend::backend().map_or(Ok(()), |b| b.swapchain_wish_images(images))
}

fn no_further_pictures(error: &vesuvite_gpu_abi::BackendError) {
    give_up(Generator::Dlss, WhyOff::GaveUpSwapchain, &format!("the swapchain gives no further pictures: {error}"));
}

fn off(owner: &mut Option<Owner>) {
    let Some(gone) = owner.take() else { return };
    screen::off();
    GENERATED_EACH.store(0, Relaxed);
    SWITCHED.fetch_add(1, Relaxed);
    RUNNING.store(0, Relaxed);
    if let Err(error) = wish(0) {
        tracing::error!(%error, "frame generation: the swapchain keeps its further pictures");
    }
    last_attempt(None);
    crate::hudless::forget();
    forget_inputs();
    // The lists, the feature and the pictures: the card may still have them.
    crate::frame::retire(gone);
    tracing::info!("frame generation: off; the title's frames are presented as they are");
}

/// Whether it is on from here on.
fn switch(owner: &mut Option<Owner>) -> bool {
    let (generator, each) = wanted();
    if each == 0 || generator != Generator::Dlss || CLOSED.load(Relaxed) {
        off(owner);
        return false;
    }
    if owner.is_some() {
        return true;
    }
    if let Err(e) = wish(SWAPCHAIN_PICTURES) {
        no_further_pictures(&e);
        return false;
    }
    match Owner::new() {
        Ok(made) => {
            forget_inputs();
            *owner = Some(made);
            WITHOUT_SECOND.store(0, Relaxed);
            *held(&SHOWN_AS) = None;
            GENERATED_EACH.store(1, Relaxed);
            SWITCHED.fetch_add(1, Relaxed);
            RUNNING.store(generator.index() as u32 + 1, Relaxed);
            tracing::info!("frame generation: on, {} 2x", generator.name());
            true
        }
        Err(why) => {
            give_up_failing(generator, &why, &why.why);
            if let Err(error) = wish(0) {
                tracing::error!(%error, "frame generation: the swapchain keeps its further pictures");
            }
            false
        }
    }
}

/// What a present got; to be kept until its pictures were handed over or given back.
#[derive(Default)]
pub(crate) struct Turn {
    pub(crate) between: Option<Between>,
    /// While it is held no other present generates or switches. `None` while frame generation is off, and for a present that went past another's turn.
    _hold: Option<one_turn::Hold>,
}

/// To be called once at EVERY present of the title, `frame` as that present carries it, once every list of the frame is with the host: the queue's gate says so. `nr`: its number in the log. `bypass`: the frame is shown as it is, and its inputs go all the same. `commit` makes the swapchain what the frame is shown in, and is asked ahead of a generation and not else.
pub(crate) fn turn(host: &Host, (shown, encoding): (&Arc<crate::resource::HostTexture>, crate::hdr::Encoding), laid_over: bool, frame: crate::titlecopy::Frame, nr: u64, bypass: impl FnOnce() -> bool, commit: impl FnOnce() -> bool) -> Turn {
    if !engaged() {
        return Turn::default();
    }
    let Some(hold) = one_turn::take(one_turn::MOST_WAIT) else {
        went_past(shown, frame);
        return Turn::default();
    };
    let between = in_turn(host, (shown, encoding), laid_over, frame, nr, bypass, commit);
    Turn { between, _hold: Some(hold) }
}

/// The frame is shown alone, beside the turn of another; what it leaves is taken all the same.
fn went_past(shown: &crate::resource::HostTexture, frame: crate::titlecopy::Frame) {
    count(|c| c.real += 1);
    refused(Refused::WentPast);
    drop(held(&HANDED).for_present(frame));
    drop(crate::hudless::for_present(shown.image, frame));
    history::breaks();
    let nth = counts().refused[Refused::WentPast as usize];
    if nth.is_power_of_two() {
        tracing::warn!(nth, waited = ?one_turn::MOST_WAIT, "frame generation: the turn of another present did not end in time, this frame goes past it alone (said at powers of two)");
    }
}

fn in_turn(host: &Host, (shown, encoding): (&Arc<crate::resource::HostTexture>, crate::hdr::Encoding), laid_over: bool, frame: crate::titlecopy::Frame, nr: u64, bypass: impl FnOnce() -> bool, commit: impl FnOnce() -> bool) -> Option<Between> {
    let mut owner = held(&OWNER);
    if !switch(&mut owner) {
        return None;
    }
    let owner = owner.as_mut()?;
    let _zone = vesuvite_tracy::zone!("frame generation: present");
    if !history::goes_on(host.backend().swapchain_answers().real_refused) {
        owner.passed_by();
    }
    count(|c| c.real += 1);
    let now = Instant::now();
    screen::frame(now);
    for line in line_due(now, || host.backend().swapchain_pacing()).into_iter().flatten() {
        tracing::info!("{line}");
    }
    let inputs = held(&HANDED).for_present(frame);
    let hudless = crate::hudless::for_present(shown.image, frame);
    let made = if bypass() {
        Err((Refused::Bypassed, None))
    } else {
        inputs
            .and_then(|inputs| match &hudless {
                // Any other reason costs the interface's stillness alone, this one would be asked again with every frame.
                Err(crate::hudless::Why::NoMemory) if !laid_over => Err((Refused::NoCopies, Some(Failure { why: "no card memory for the picture without the interface".to_owned(), memory: true }))),
                _ => Ok(inputs),
            })
            .and_then(|inputs| if commit() { Ok(inputs) } else { Err((Refused::NoPicture, None)) })
            .and_then(|inputs| owner.generate(host, &Shown { texture: shown, encoding, hudless: hudless.ok(), laid_over, nr }, inputs))
    };
    match made {
        Ok(between) => Some(between),
        Err((why, said)) => {
            refused(why);
            if why != Refused::Anew {
                owner.passed_by();
            }
            if let Some(failure) = said {
                last_attempt(Some(&failure));
                let said = &failure.why;
                let in_a_row = owner.failed_again();
                if in_a_row.is_power_of_two() {
                    tracing::warn!(in_a_row, "frame generation: failed, the title's frame is shown as it is (said at powers of two): {said}");
                }
                if gives_up(in_a_row) {
                    // Off at the next present.
                    give_up_failing(Generator::Dlss, &failure, &failures_in_a_row(said));
                }
            }
            None
        }
    }
}

/// Asked behind every first acquire while it is on, `wanted` or not: a wish the swapchain refused since is known by this alone. The second picture for one frame, where it is wanted and the first is as the one before was.
pub(crate) fn second<T>(wanted: bool, shown_as: ShownAs, acquire: impl FnOnce() -> vesuvite_gpu_abi::BackendResult<T>) -> Option<T> {
    let changed = held(&SHOWN_AS).replace(shown_as).is_some_and(|before| before != shown_as);
    // Without the wish an acquire would wait long.
    if let Err(e) = wish(SWAPCHAIN_PICTURES) {
        if wanted {
            refused(Refused::NoSecond);
        }
        no_further_pictures(&e);
        return None;
    }
    if !wanted {
        return None;
    }
    if changed {
        history::breaks();
        refused(Refused::Anew);
        return None;
    }
    match acquire() {
        Ok(got) => {
            WITHOUT_SECOND.store(0, Relaxed);
            Some(got)
        }
        Err(e) => {
            refused(Refused::NoSecond);
            // One is mended by the rebuild behind this frame, the other ends all showing and is said there: neither says that the swapchain has too few pictures.
            if e.is_out_of_date() || e.is_for_good() {
                tracing::debug!(error = %e, "frame generation: no second picture of a swapchain that is out of date or gone");
                return None;
            }
            let in_a_row = WITHOUT_SECOND.fetch_add(1, Relaxed) + 1;
            if in_a_row.is_power_of_two() {
                tracing::warn!(error = %e, in_a_row, "frame generation: no second picture of the swapchain, the title's frame is shown alone (said at powers of two)");
            }
            if in_a_row >= MOST_WITHOUT_SECOND {
                give_up(Generator::Dlss, WhyOff::GaveUpSwapchain, &format!("{in_a_row} times one after another the swapchain gave no second picture in time, the last: {e}"));
            }
            None
        }
    }
}

/// The end of it all, as the host shuts down and before it waits for the card: no turn begins to generate any more, and what the owner has goes when the card is through. False when a present still has the turn; then nothing is let go.
pub(crate) fn close() -> bool {
    CLOSED.store(true, Relaxed);
    let Some(_hold) = one_turn::take(one_turn::MOST_WAIT) else { return false };
    off(&mut held(&OWNER));
    true
}

/// What of one frame was queued to the present worker, asked only while it is on. What becomes of it is the driver's to say ([`counts`]).
pub(crate) fn queued(real: bool, generated: bool) {
    count(|c| {
        c.real_queued += u64::from(real);
        c.generated_queued += u64::from(generated);
    });
}

/// Presents the driver accepted since this was asked last.
pub(crate) fn newly_accepted(backend: &dyn vesuvite_gpu_abi::HostBackend) -> u64 {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let answers = backend.swapchain_answers();
    let all = answers.real + answers.generated;
    all.saturating_sub(SEEN.fetch_max(all, Relaxed))
}

/// A generated picture was submitted for a frame whose pictures went back unshown.
pub(crate) fn not_shown() {
    refused(Refused::NotShown);
}

#[cfg(test)]
pub(crate) fn off_for_test() {
    GENERATED_EACH.store(0, Relaxed);
}
