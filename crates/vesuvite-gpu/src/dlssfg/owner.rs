//! Our side of the card while frame generation is on: the lists that generate, the pictures they write, the feature. Whatever a list has goes to `crate::frame::retire` with its submission, which lets it go when the card is through, and never by time.

use super::*;

/// Lists of ours the card may have at once; more means it stands still.
const MOST_LISTS: usize = 8;

/// A picture of ours between two of the title's, ready for the card to read behind every list sent so far.
#[derive(Clone)]
pub(crate) struct Between {
    /// In the encoding of the frames it is between.
    pub(crate) picture: crate::planes::Source,
    /// To be kept until the card has read it.
    pub(crate) kept: Arc<dyn std::any::Any + Send + Sync>,
}

pub(super) struct Owner {
    lists: Vec<OwnList>,
    fence: Arc<Signalled>,
    sent: u64,
    pictures: Option<Arc<Pictures>>,
    feature: Option<Arc<Feature>>,
    earlier: Option<View>,
    /// The generator has not seen the frame before this one.
    pub(super) anew: bool,
    failures: u32,
    frame_index: u64,
    /// Pictures were asked for.
    proof: Option<proof::Watch>,
}

/// What our lists signal; it goes with the last that may still do so.
struct Signalled(vesuvite_gpu_abi::FenceHandle);

impl Drop for Signalled {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_fence(self.0);
        }
    }
}

/// A frame that is shown.
pub(super) struct Shown<'a> {
    pub(super) texture: &'a Arc<crate::resource::HostTexture>,
    pub(super) encoding: crate::hdr::Encoding,
    /// Its colour without the interface, where a copy of it was made.
    pub(super) hudless: Option<Arc<crate::hudless::Picture>>,
    /// The interface comes in planes of its own.
    pub(super) laid_over: bool,
    /// Its number in the log.
    pub(super) nr: u64,
}

/// Why there is no picture, and the failure where an attempt was one: those are counted towards giving up.
pub(super) type No = (Refused, Option<Failure>);

/// Our list did not go to the card, as far as anybody can say.
struct NotSent {
    why: Failure,
    card_may_have_it: bool,
}

fn failed(why: impl Into<Failure>) -> No {
    (Refused::Failed, Some(why.into()))
}

/// Whether the camera jumped although the title's dispatch said no reset, counted.
fn cut(now: &View, earlier: Option<&View>) -> bool {
    static CUTS: AtomicU64 = AtomicU64::new(0);
    let cut = earlier.is_some_and(|earlier| now.cut_from(earlier));
    if cut {
        let nth = CUTS.fetch_add(1, Relaxed) + 1;
        tracing::debug!(nth, "frame generation: the camera jumped, no picture from the frame before");
    }
    cut
}

fn turns(backend: &dyn vesuvite_gpu_abi::HostBackend, cmd: vesuvite_gpu_abi::CmdListHandle, image: vesuvite_gpu_abi::ImageId, before: u32, after: u32) {
    backend.cmd_legacy_barriers(cmd, &[vesuvite_gpu_abi::LegacyBarrier::ImageTransition { image, subresource: u32::MAX, before, after }]);
}

impl Owner {
    pub(super) fn new() -> Result<Self, Failure> {
        let backend = crate::backend::backend().ok_or_else(|| "no backend".to_owned())?;
        let fence = Arc::new(Signalled(backend.create_fence(0).map_err(|e| Failure::of("no fence", &e))?));
        Ok(Self {
            lists: Vec::new(),
            fence,
            sent: 0,
            pictures: None,
            feature: None,
            earlier: None,
            anew: true,
            failures: 0,
            frame_index: 0,
            proof: proof::Watch::asked(),
        })
    }

    /// The next frame starts anew: this one the generator does not see.
    pub(super) fn passed_by(&mut self) {
        self.anew = true;
        self.earlier = None;
    }

    /// How often in a row it failed, this one among them.
    pub(super) fn failed_again(&mut self) -> u32 {
        self.failures += 1;
        self.failures
    }

    /// The picture between the frame before and this one. The generator sees every frame that has its inputs, also one that starts anew, whose picture is only a copy.
    pub(super) fn generate(&mut self, host: &Host, shown: &Shown, mut inputs: Inputs) -> Result<Between, No> {
        let backend = host.backend();
        let desc = backend.image_desc(shown.texture.image);
        let plain = desc.dimension == 3 && desc.depth_or_array_size == 1 && desc.mip_levels == 1 && desc.sample_desc.count <= 1;
        let format = crate::host::swap_format(desc.format).filter(|_| plain).ok_or((Refused::NoPicture, None))?;
        let size = [desc.width as u32, desc.height];
        let view = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)).ok_or((Refused::NoCamera, None))?;
        inputs.reset |= cut(&view, self.earlier.as_ref());
        let wanted = made_with(Generator::Dlss, &inputs, size, format, shown.encoding.is_pq(), 1);
        let there = self.feature.clone().filter(|f| f.made_for.serves(&wanted));
        let earlier = self.earlier.as_ref().filter(|_| goes_on(self.anew, inputs.reset, there.is_some()));
        let reset = earlier.is_none();
        let matrices = view.matrices(earlier).ok_or((Refused::NoCamera, None))?;
        let pictures = self.pictures_for(size, format).map_err(failed)?;
        let hudless = match &shown.hudless {
            _ if shown.laid_over => Some(pictures.kept),
            Some(copy) if copy.size == size && copy.format == format => Some(copy.image),
            _ => None,
        };
        self.frame_index += 1;
        let of = Call { backbuffer: pictures.kept, hudless, output: pictures.generated, size, index: 1, count: 1, reset, frame_index: self.frame_index };
        let eval = told(&view, &inputs, matrices, &of);
        let mut feature = there;
        let ran = self.run(host, |cmd, txn| {
            let handle = match &feature {
                Some(there) => there.handle,
                None => {
                    let handle = backend.framegen_create(cmd, &wanted.desc).map_err(|e| Failure::of("no feature", &e))?;
                    feature = Some(Arc::new(Feature { handle, made_for: wanted }));
                    handle
                }
            };
            let (read, unread) = crate::barriers::bracket(shown.texture, crate::barriers::ACCESS_COPY_SOURCE, txn, 0);
            crate::barriers::record_textures(cmd, &read);
            turns(backend, cmd, pictures.kept, PICTURE_REST, STATE_COPY_DEST);
            backend.cmd_copy_image_whole(cmd, pictures.kept, shown.texture.image);
            crate::barriers::record_textures(cmd, &unread);
            turns(backend, cmd, pictures.kept, STATE_COPY_DEST, INPUT_REST);
            turns(backend, cmd, pictures.generated, PICTURE_REST, STATE_UAV);
            backend.framegen_evaluate(cmd, handle, &eval).map_err(|e| Failure::of("the call", &e))?;
            turns(backend, cmd, pictures.generated, STATE_UAV, PICTURE_REST);
            turns(backend, cmd, pictures.kept, INPUT_REST, PICTURE_REST);
            Ok(())
        });
        let uses = (shown.texture.clone(), shown.hudless.clone(), inputs.copies.clone(), pictures.clone(), feature.clone());
        match ran {
            Ok(goes_on) => {
                crate::frame::retire(uses);
                if !goes_on {
                    return Err(failed("the driver took our list and the host ended behind it: all it uses is kept until the card is through".to_owned()));
                }
            }
            Err(NotSent { why, card_may_have_it }) => {
                if card_may_have_it {
                    kept::for_good("pictures and feature", uses);
                }
                // A feature made in a list that did not run is none: it goes here.
                return Err(failed(why));
            }
        }
        if let Some(new) = feature.filter(|new| !self.feature.as_ref().is_some_and(|old| Arc::ptr_eq(old, new))) {
            count(|c| c.features += 1);
            tracing::info!(made_for = ?new.made_for.desc, "frame generation: a feature is made");
            // The card may still have the one before in an earlier list, which holds it.
            self.feature = Some(new);
        }
        self.failures = 0;
        last_attempt(None);
        self.anew = false;
        self.earlier = Some(view);
        if !reset {
            count(|c| c.made += 1);
        }
        if let Some(proof) = &mut self.proof {
            proof.look(host, &proof::Seen { frame: shown.nr, nth: (!reset).then(|| counts().made), pictures: &pictures, size, format, inputs: &inputs, matrices: &eval.matrices });
        }
        if reset {
            return Err((Refused::Anew, None));
        }
        Ok(Between { picture: crate::planes::Source { image: pictures.generated, format, encoding: shown.encoding }, kept: pictures })
    }

    /// Records a list of ours and gives it to the card, behind all that was sent before: whether the host goes on behind it.
    fn run(&mut self, host: &Host, record: impl FnOnce(vesuvite_gpu_abi::CmdListHandle, &mut crate::resource::LayoutTxn) -> Result<(), Failure>) -> Result<bool, NotSent> {
        let not = |why| NotSent { why, card_may_have_it: false };
        let backend = host.backend();
        let finished = backend.fence_completed_value(self.fence.0);
        let mut own = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => self.lists.swap_remove(i),
            None if self.lists.len() >= MOST_LISTS => return Err(not(format!("the card still has {MOST_LISTS} lists of ours").into())),
            None => OwnList { list: backend.create_cmd_list(vesuvite_gpu_abi::QueueKind::Graphics, false).map_err(|e| not(Failure::of("no list", &e)))?, sent: 0 },
        };
        let (list, next) = (own.list, self.sent + 1);
        let mut why = None;
        let sent = host.submit_frame_generation(list, (self.fence.0, next), |txn| {
            let recorded = backend.open_cmd_list(list).map_err(|e| Failure::of("the list did not open", &e)).and_then(|()| record(list, txn));
            // Closed also after an error: a list that is let go must not be open.
            let closed = backend.close_cmd_list(list).map_err(|e| Failure::of("the list did not close", &e));
            let refused = recorded.and(closed).and_then(|()| match backend.cmd_fault(list) {
                Some(fault) => {
                    backend.discard_cmd_list(list);
                    Err(format!("a recording call was refused: {fault:?}").into())
                }
                None => Ok(()),
            });
            why = refused.err();
            why.is_none()
        });
        match (sent, why) {
            (Ok(sent), _) => {
                self.sent = next;
                own.sent = next;
                self.lists.push(own);
                Ok(sent.host_goes_on)
            }
            // The card never had it, so it may go at once.
            (Err(_), Some(why)) => Err(not(why)),
            (Err(e @ vesuvite_gpu_abi::BackendError::DeviceLost(_)), None) => {
                self.sent = next;
                kept::for_good("list and what it signals", (own, self.fence.clone()));
                Err(NotSent { why: Failure::of("our list was sent to a lost device", &e), card_may_have_it: true })
            }
            (Err(e), None) => Err(not(Failure::of("our list was not sent", &e))),
        }
    }

    fn pictures_for(&mut self, size: [u32; 2], format: vesuvite_gpu_abi::DxgiFormat) -> Result<Arc<Pictures>, Failure> {
        let made_for = (size[0], size[1], format.0);
        if let Some(p) = self.pictures.as_ref().filter(|p| p.made_for == made_for) {
            return Ok(p.clone());
        }
        let desc = vesuvite_gpu_abi::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(size[0]),
            height: size[1],
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: vesuvite_gpu_abi::SampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0x4,
        };
        let kept = make_image(&desc, PICTURE_REST)?;
        let generated = make_image(&desc, PICTURE_REST).inspect_err(|_| {
            if let Some(backend) = crate::backend::backend() {
                backend.destroy_image(kept);
            }
        })?;
        let made = Arc::new(Pictures { kept, generated, made_for });
        // Lists and presents the card still has hold those of before.
        self.pictures = Some(made.clone());
        Ok(made)
    }
}
