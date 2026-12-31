//! Whether a pipeline's shaders have a form that reads the title's descriptors as the records in its own tables (`vesuvite_gpu_abi::interface`). Chosen once, when the pipeline is created, for all of its stages: a pipeline without that form is not made, and its draws are left out.
//!
//! A shader under records is a [`Shader`] of its own, reached from the title's by [`Shader::records`]. So whatever takes a pipeline's shaders takes its interface with them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::graphics_heap::FED;
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::records_limits::MOST_ENDS;
use vesuvite_shader::SelectFailure;
use vesuvite_shader::emit_spirv::{SpirvShader, quad_mask_ps_under};

use super::Shader;
use crate::descriptor::cardrec;
use super::host::{GraphicsState, ps_uses_dual_src};
use crate::shader_interface::StartRefused;
use crate::shader_cache::{Kept, ProfileCacheStore, SpirvProfile, global_store};

// What the compiler and the backends call the bindings of set 0, each for itself.
const _: () = {
    use vesuvite_gpu_abi as host;
    use vesuvite_shader::emit_spirv as shader;
    assert!(shader::BIND_SAMPLED_IMAGE == host::BIND_SAMPLED_IMAGE && shader::BIND_STORAGE_IMAGE == host::BIND_STORAGE_IMAGE);
    assert!(shader::BIND_STORAGE_BUFFER == host::BIND_STORAGE_BUFFER && shader::BIND_UNIFORM_TEXEL == host::BIND_UNIFORM_TEXEL);
    assert!(shader::BIND_SAMPLER_HEAP == host::BIND_SAMPLER_HEAP && shader::BIND_TLAS == host::BIND_TLAS && shader::BIND_STORAGE_TEXEL == host::BIND_STORAGE_TEXEL);
};

mod layout;
mod programs;
pub(crate) use layout::{Layout, PipelineLayout, checks_picks, driver_key_bytes_in, driver_key_text, kept_name_text, key_bytes, mode_of_name, mode_under, plain_layout_of_name};
#[cfg(test)]
pub(crate) use layout::{driver_key_bytes_of, driver_key_text_of};

const fn fault_counter(name: &'static str, what: &'static str) -> FaultCounter {
    FaultCounter::new(FaultKind::Fault, "gpu.shader_interface", name).what(what)
}
pub(crate) static PLAN_FAULTS: FaultCounter = fault_counter("plan_fault", "a stage or pipeline under records without a push plan that holds: it is not made");
static REPLACEMENT_LOST: FaultCounter = fault_counter("replacement_refused", "replaced programs chosen for records whose own form did not come through its first use: their pipelines are not made");
static NO_RECORDS: FaultCounter = fault_counter("no_records", "records were asked for and this run cannot have them: its start is refused");
static LEFT_IN_MEMORY: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    Records,
    /// No pipeline is made of it, and its draws are left out.
    LeftOut(Why),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Why {
    NotAsked,
    /// A stage is one of our replacements.
    Replacement,
    RayStructure,
    /// A stage has reads that can leave the card's memory if the title's data is wrong (`StagePlan::far_root_reads`).
    OpenReads,
    /// The compiler refused a stage, or we have no stage of ours for it.
    Refused(&'static str),
    /// The stages together ask for more constants with an end than a bind has room to set right ([`MOST_ENDS`]).
    TooManyChecks,
    /// A stage does not translate, or its push plan does not hold ([`PLAN_FAULTS`]).
    PlanFault,
    /// The whole run.
    Device(&'static str),
}

impl std::fmt::Display for Why {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAsked => f.write_str("not asked for"),
            Self::Replacement => f.write_str("a replaced stage"),
            Self::RayStructure => f.write_str("a stage that reads a ray structure"),
            Self::OpenReads => f.write_str("a program with reads that nothing keeps inside the card's memory"),
            Self::Refused(why) => write!(f, "refused: {why}"),
            Self::TooManyChecks => write!(f, "too_many_checks: over {MOST_ENDS} constants with an end, alone or with its partner"),
            Self::PlanFault => f.write_str("a stage without a push plan that holds"),
            Self::Device(why) => write!(f, "this device: {why}"),
        }
    }
}

/// Whether a [`Shader`] is the title's program, which is not translated, or its form under records, and what is known of it there.
pub(crate) enum Under {
    Title(OfTitle),
    Records(OfRecords),
}

impl Default for Under {
    fn default() -> Self {
        Self::Title(OfTitle::default())
    }
}

#[derive(Default)]
pub(crate) struct OfTitle {
    /// Does not hold this one: a preparation lets go of both once its workers have the plan.
    records: OnceLock<Arc<Shader>>,
    reads_structure: OnceLock<bool>,
}

pub(crate) struct OfRecords {
    k_high: u32,
    name: String,
    reads_structure: OnceLock<bool>,
    kept: [OnceLock<Kept>; 4],
    refused: [OnceLock<&'static str>; 4],
}

/// What can be said of one variant of a shader without translating it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Known {
    Layout(Layout),
    Refused(&'static str),
    Fault(String),
    Unknown,
}

impl Known {
    /// Constants with an end that the variant asks for, as far as it is known.
    fn ends(&self) -> usize {
        if let Self::Layout(Layout(plan)) = self { vesuvite_gpu_abi::records_limits::ends(plan) } else { 0 }
    }
}

/// What a shader's plan says against records, if it is known yet: a shader of which nothing is known has nothing against it. The constants with an end it asks for go into `ends`.
fn by_plan<'a>(shader: &'a Arc<Shader>, known: Known, ends: &mut Vec<(&'a Arc<Shader>, usize)>) -> Option<Why> {
    match known {
        Known::Refused(reason) => return Some(Why::Refused(reason)),
        Known::Layout(Layout(ref plan)) if plan.far_root_reads > 0 => return Some(Why::OpenReads),
        _ => {}
    }
    ends.push((shader, known.ends()));
    None
}

/// The stage of `ends` that asks for the most constants, if all of them ask for too many.
fn too_many_checks<'a>(ends: &[(&'a Arc<Shader>, usize)]) -> Option<&'a Arc<Shader>> {
    let all: usize = ends.iter().map(|(_, ends)| ends).sum();
    ends.iter().filter(|_| all > MOST_ENDS).max_by_key(|(_, ends)| ends).map(|&(shader, _)| shader)
}

const fn variant(quad: bool, dual_src: bool) -> usize {
    quad as usize | (dual_src as usize) << 1
}

impl Shader {
    /// How its code is bound; `None` for the title's program, which is not translated.
    pub(crate) fn interface(&self) -> Option<ShaderInterface> {
        match &self.under {
            Under::Title(_) => None,
            Under::Records(own) => Some(ShaderInterface::Records { k_high: own.k_high }),
        }
    }

    /// Its hash, and under records a mark beside it: what stage libraries are grouped by.
    pub(crate) fn name(&self) -> &str {
        match &self.under {
            Under::Title(_) => &self.hash,
            Under::Records(own) => &own.name,
        }
    }

    /// The records form of our replacement of this program, if it runs one.
    pub(super) fn records_replacement(&self) -> Option<&'static crate::shader_replace::RecordsForm> {
        takes_replacement(self, false, false).then(|| crate::shader_replace::records_form(&self.hash, self.stage).ok()).flatten()
    }

    /// The form under records of a title's shader, if it was ever asked for.
    pub(super) fn under_records(&self) -> Option<&Arc<Shader>> {
        match &self.under {
            Under::Title(own) => own.records.get(),
            Under::Records(_) => None,
        }
    }

    /// The same program under records.
    pub(super) fn records(self: &Arc<Self>, k_high: u32) -> Arc<Shader> {
        let Under::Title(own) = &self.under else {
            return Arc::clone(self);
        };
        let interface = ShaderInterface::Records { k_high };
        let make = || Arc::new(Shader {
            stage: self.stage,
            hash: self.hash.clone(),
            container: Arc::clone(&self.container),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            dual_src: OnceLock::new(),
            quad_dual_src: OnceLock::new(),
            under: Under::Records(OfRecords {
                k_high,
                name: format!("{}{}", self.hash, driver_key_text(interface)),
                reads_structure: own.reads_structure.clone(),
                kept: Default::default(),
                refused: Default::default(),
            }),
        });
        let records = Arc::clone(own.records.get_or_init(make));
        debug_assert_eq!(records.interface(), Some(interface), "K is one for the run");
        records
    }

    /// Notes that the compiler refused a variant under records.
    pub(super) fn note_refused(&self, quad: bool, dual_src: bool, reason: &'static str) {
        if let Under::Records(own) = &self.under {
            let _ = own.refused[variant(quad, dual_src)].set(reason);
        }
    }

    /// Our replacement of this program under records did not come through its first use, though it was chosen: as if the compiler had refused the program, so [`settled`] keeps its pipelines from being made.
    pub(super) fn replacement_refused(&self) {
        const WHY: &str = "our replacement of it did not come through its first use";
        let nth = REPLACEMENT_LOST.hit();
        tracing::error!(shader = ?self, nth, "shader_interface: {WHY} on records; its pipelines are not made");
        self.note_refused(false, false, WHY);
        say_once(self, (false, false), Why::Refused(WHY));
    }

    /// `(quad, dual_src)` as they concern this stage.
    fn own_variant(&self, quad: bool, dual_src: bool) -> (bool, bool) {
        if self.stage == "pixel" { (quad, dual_src) } else { (false, false) }
    }

    fn known(&self, quad: bool, dual_src: bool) -> Known {
        self.known_in(global_store(), SpirvProfile::active, quad, dual_src)
    }

    fn known_in(&self, store: &ProfileCacheStore, profile: impl FnOnce() -> SpirvProfile, quad: bool, dual_src: bool) -> Known {
        let Under::Records(own) = &self.under else {
            return Known::Fault(format!("{self:?}: a program of the title's, not its form under records"));
        };
        let interface = ShaderInterface::Records { k_high: own.k_high };
        let (quad, dual_src) = self.own_variant(quad, dual_src);
        let at = variant(quad, dual_src);
        if let Some(&reason) = own.refused[at].get() {
            return Known::Refused(reason);
        }
        match [&self.translated, &self.quad, &self.dual_src, &self.quad_dual_src][at].get() {
            Some(Some(made)) => return Known::Layout(made.layout.clone()),
            Some(None) => return Known::Fault(format!("{self:?} does not translate under records")),
            None => {}
        }
        if self.container.is_empty() {
            return Known::Unknown;
        }
        if takes_replacement(self, quad, dual_src) {
            // Its layout comes with its code, which is made from a file and not kept.
            return if self.records_replacement().is_some() { Known::Unknown } else { Known::Fault(format!("{self:?}: a replacement without a records form")) };
        }
        let kept = own.kept[at].get_or_init(|| store.kept(&self.container, quad, dual_src, profile().under(interface)));
        match kept {
            Kept::Entry { stage, plan, roots } => match Layout::of(interface, *stage, plan.as_ref(), roots) {
                Ok(layout) => Known::Layout(layout),
                Err(why) => Known::Fault(format!("{self:?} in the shader cache: {why}")),
            },
            Kept::Refused(reason) => {
                self.note_refused(quad, dual_src, reason);
                Known::Refused(reason)
            }
            Kept::Nothing => Known::Unknown,
        }
    }

    /// Whether the program tests rays against a structure itself.
    fn reads_structure(&self) -> bool {
        let read = || {
            super::translate::programs_of(&self.container).is_ok_and(|programs| {
                programs.iter().any(|program| {
                    vesuvite_shader::gfx10::decode(&program.code)
                        .is_ok_and(|code| code.iter().any(|i| i.name().is_some_and(|name| name.contains("bvh"))))
                })
            })
        };
        match &self.under {
            Under::Title(own) => *own.reads_structure.get_or_init(read),
            Under::Records(own) => *own.reads_structure.get_or_init(read),
        }
    }
}

/// Whether the variant of `shader` would run a replacement. A pixel stage's variants never do: they are the title's own program.
pub(crate) fn takes_replacement(shader: &Shader, quad: bool, dual_src: bool) -> bool {
    shader.own_variant(quad, dual_src) == (false, false) && crate::shader_replace::has_candidate(&shader.hash, shader.stage)
}

/// Whether the variant of `shader` runs a replacement that has a records form fit to run.
fn runs_records_replacement(shader: &Shader, quad: bool, dual_src: bool) -> bool {
    takes_replacement(shader, quad, dual_src) && shader.records_replacement().is_some()
}

/// What speaks against records for the program of `shader` if one of our replacements runs in its place.
fn by_replacement(shader: &Shader, quad: bool, dual_src: bool) -> Option<Why> {
    use crate::shader_replace::{NoRecords, records_form};
    if !takes_replacement(shader, quad, dual_src) {
        return None;
    }
    match records_form(&shader.hash, shader.stage) {
        Ok(_) => None,
        Err(NoRecords::NotReady) => Some(Why::Replacement),
        Err(NoRecords::Structure) => Some(Why::RayStructure),
    }
}

/// The upper word of K on the device the title runs on, with the final set made there; else what is missing.
fn title_device(backend: &dyn vesuvite_gpu_abi::HostBackend) -> Result<u32, String> {
    cardrec::make_final_set()?;
    let heap = backend.graphics_heap().ok_or("the card has no graphics heap at the title's address")?;
    if heap.usable_for_records() {
        return Ok(0);
    }
    if !heap.at_title_address() {
        return Ok(((heap.card.wrapping_sub(FED.at) >> 32) as u32).max(1));
    }
    // The view heap's copy and the tables' versions lie in front of and behind the heap: without them a pick or a persistent table reads nothing of the title's.
    heap.front.map(|_| 0).ok_or_else(|| "the card has no memory for its copy of the view heap".into())
}

/// The upper word of K where this device can run records; else what is missing.
fn device() -> Result<u32, String> {
    let backend = crate::backend::backend().ok_or("no device when the first pipeline was created")?;
    // The game's device will have the title's memory and the set; this one answers for the game's.
    let k_high = if backend.makes_only_pipelines() { 0 } else { title_device(backend)? };
    backend.check_records(k_high, cardrec::slots::SLOTS).map_err(|e| e.to_string())?;
    Ok(k_high)
}

/// `refused`: what the start found before the first pipeline asked (`crate::shader_interface`).
fn decide(refused: Option<&'static str>, device: impl FnOnce() -> Result<u32, String>) -> Result<u32, Why> {
    if let Some(why) = refused {
        NO_RECORDS.hit();
        tracing::error!(why, "shader_interface: no records for this run, as its start found");
        return Err(Why::Device(why));
    }
    let k_high = device().map_err(|why| {
        NO_RECORDS.hit();
        tracing::error!(why, "shader_interface: no records for this run");
        Why::Device(Box::leak(why.into_boxed_str()))
    })?;
    let check_picks = checks_picks(ShaderInterface::Records { k_high });
    tracing::info!(k_high, slots = cardrec::slots::SLOTS, check_picks, "shader_interface = records (check_picks: VSV_CHECK_PICKS, part of the keys, so the preparation and the game must say the same)");
    Ok(k_high)
}

/// What a run that has records goes by.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    /// The upper word of K.
    k_high: u32,
}

static RUN: OnceLock<Result<Run, Why>> = OnceLock::new();

/// A run whose pipelines take records, if the device can.
fn begin() -> Result<Run, Why> {
    // Known before the first bind. A run that cannot have records ends at its start and keeps nothing.
    let k_high = decide(crate::shader_interface::refused_by_card(), device)?;
    Ok(Run { k_high })
}

/// The run's one answer: what it goes by, or why no pipeline is made. No `vesuvite_shader::SWITCHES` entry says it: the interface is in every key by itself.
pub(crate) fn run() -> Result<Run, Why> {
    *RUN.get_or_init(begin)
}

/// What the top of the screen says of this run for a while, if it is not as a player expects.
pub(crate) fn notice() -> Option<[&'static str; 2]> {
    crate::draw::records_report::has_left_out().then(|| ["overlay.left_out_run", "overlay.left_out_why"].map(vesuvite_core::i18n::text))
}

/// For a start, before it makes anything: why its run cannot have records.
pub(crate) fn as_asked() -> Result<(), StartRefused> {
    match run() {
        Ok(_) => Ok(()),
        Err(Why::Device(why)) => Err(StartRefused::new(why)),
        Err(why) => Err(StartRefused::new(&why.to_string())),
    }
}

/// Never translates. A shader of which nothing is known yet counts as one that has records; [`settled`] answers when it was translated.
fn choose(run: Result<Run, Why>, shaders: &[Arc<Shader>], quad: bool, dual_src: bool) -> Choice {
    match run {
        Ok(run) => choose_under(run.k_high, shaders, quad, dual_src),
        Err(why) => Choice::LeftOut(why),
    }
}

fn choose_under(k_high: u32, shaders: &[Arc<Shader>], quad: bool, dual_src: bool) -> Choice {
    let ruled_out = |shader: &Shader| {
        if !matches!(shader.stage, "vertex" | "mesh" | "pixel" | "compute") {
            Some(Why::Refused("a stage kind that is not translated"))
        } else {
            if k_high != 0 && takes_replacement(shader, quad, dual_src) {
                // Its module is compiled for cards that have the title's memory at the title's addresses.
                return Some(Why::Replacement);
            }
            // Of a replaced program that may run here the title's own code says nothing.
            by_replacement(shader, quad, dual_src).or_else(|| (!runs_records_replacement(shader, quad, dual_src) && shader.reads_structure()).then_some(Why::RayStructure))
        }
    };
    // What else speaks against our own quad mask stage is a fault, which its maker says.
    if quad
        && !shaders.iter().any(|s| s.stage == "pixel")
        && let Some(first) = shaders.first()
        && let Err(SelectFailure::Refused { obligation, .. }) = quad_stage(&first.records(k_high))
    {
        let why = Why::Refused(obligation);
        say_once(first, (quad, dual_src), why);
        return Choice::LeftOut(why);
    }
    let mut ends = Vec::with_capacity(shaders.len());
    for shader in shaders {
        let why = ruled_out(shader).or_else(|| by_plan(shader, shader.records(k_high).known(quad, dual_src), &mut ends));
        if let Some(why) = why {
            say_once(shader, (quad, dual_src), why);
            return Choice::LeftOut(why);
        }
    }
    if let Some(shader) = too_many_checks(&ends) {
        say_once(shader, (quad, dual_src), Why::TooManyChecks);
        return Choice::LeftOut(Why::TooManyChecks);
    }
    Choice::Records
}

/// Our pixel stage for a quad mask in a pipeline without one, behind its first stage and under that stage's interface.
pub(super) fn quad_stage(first: &Shader) -> Result<SpirvShader, SelectFailure> {
    let interface = first.interface().ok_or(SelectFailure::Options("a quad mask stage behind the title's program, which has no form of its own"))?;
    quad_mask_ps_under(&first.container, Some(interface))
}

/// Says, once for each variant and reason, that pipelines which run the `(quad, dual_src)` variant of `shader` are not made.
pub(super) fn say_once(shader: &Shader, (quad, dual_src): (bool, bool), why: Why) {
    static SAID: Mutex<Option<HashSet<(String, usize, Why)>>> = Mutex::new(None);
    let (quad, dual_src) = shader.own_variant(quad, dual_src);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.get_or_insert_with(HashSet::new).insert((shader.hash.clone(), variant(quad, dual_src), why)) {
        tracing::warn!(stage = shader.stage, hash = %shader.hash, quad, dual_src, %why, "shader_interface: pipelines with this shader are not made, and their draws are left out");
    }
}

fn dual_src_of(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "pixel") && graphics.is_some_and(|g| ps_uses_dual_src(&g.blend, &g.targets))
}

/// The choice for a pipeline of `shaders`, and their forms under records if the run has any.
pub(super) fn chosen(run: Result<Run, Why>, shaders: Vec<Arc<Shader>>, graphics: Option<&GraphicsState>, quad: bool) -> (Vec<Arc<Shader>>, Choice) {
    let k_high = match run {
        Ok(run) => run.k_high,
        Err(why) => return (shaders, Choice::LeftOut(why)),
    };
    let choice = choose(run, &shaders, quad, dual_src_of(&shaders, graphics));
    (shaders.iter().map(|s| s.records(k_high)).collect(), choice)
}

/// The interface all of `shaders` are of; `None` if they are not of one, or one is the title's program.
pub(crate) fn one(shaders: &[Arc<Shader>]) -> Option<ShaderInterface> {
    let (first, rest) = shaders.split_first()?;
    rest.iter().all(|s| s.interface() == first.interface()).then(|| first.interface())?
}

/// [`one`] where a key is made: the first stage speaks, as making refuses a mix.
pub(crate) fn of(shaders: &[Arc<Shader>]) -> Option<ShaderInterface> {
    shaders.first()?.interface()
}

/// What the compiler and the plans have against a pipeline of `shaders`, by what is known.
fn against<'a>(shaders: &'a [Arc<Shader>], quad: bool, dual_src: bool) -> Option<(&'a Arc<Shader>, Why)> {
    let mut ends = Vec::with_capacity(shaders.len());
    shaders
        .iter()
        .find_map(|s| by_plan(s, s.known(quad, dual_src), &mut ends).map(|why| (s, why)))
        .or_else(|| too_many_checks(&ends).map(|s| (s, Why::TooManyChecks)))
}

/// Whether a pipeline of `shaders` may be made, asked by its maker, on a thread that may translate: not where the compiler refuses a stage, or the plans speak against them ([`by_plan`], too many constants). From the next start on [`choose`] knows it.
pub(crate) fn settled(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool, key: Option<&str>) -> Result<(), Why> {
    let dual_src = dual_src_of(shaders, graphics);
    for shader in shaders {
        let (quad, dual_src) = shader.own_variant(quad, dual_src);
        let _ = shader.ps_translated(quad, dual_src);
    }
    settled_already(shaders, graphics, quad, key)
}

/// [`settled`] by what is known, without a translation.
pub(crate) fn settled_already(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool, key: Option<&str>) -> Result<(), Why> {
    let dual_src = dual_src_of(shaders, graphics);
    let Some((shader, why)) = against(shaders, quad, dual_src) else { return Ok(()) };
    say_once(shader, (quad, dual_src), why);
    if let Some(key) = key {
        tally().change(key, Choice::LeftOut(why));
        programs::note(run(), key, Choice::LeftOut(why), shaders, quad, dual_src);
    }
    Err(why)
}

/// Why a pipeline of `shaders` that was not made has no form to be drawn in, for a draw that finds none; `None` where neither the compiler nor a plan is the reason.
pub(crate) fn why_not_made(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool) -> Option<Why> {
    let known = against(shaders, quad, dual_src_of(shaders, graphics)).map(|(_, why)| why);
    known.or_else(|| matches!(at_creation(shaders, graphics, quad), AtCreation::Fault(_)).then_some(Why::PlanFault))
}

/// What the plans of a pipeline say when the title creates it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum AtCreation {
    /// Plans that hold.
    Checked,
    /// A stage was never translated: a worker does it now ([`plan_now`]).
    Unknown,
    Fault(String),
}

/// Checks the plans of a pipeline without a translation.
pub(crate) fn at_creation(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool) -> AtCreation {
    let dual_src = dual_src_of(shaders, graphics);
    let mut layouts = Vec::new();
    let mut unknown = false;
    for shader in shaders {
        match shader.known(quad, dual_src) {
            Known::Layout(layout) => layouts.push((shader.stage, layout)),
            Known::Fault(why) => return AtCreation::Fault(why),
            // One known at the choice left the pipeline out; one that came since is settled by the maker.
            Known::Unknown | Known::Refused(_) => unknown = true,
        }
    }
    if unknown {
        return AtCreation::Unknown;
    }
    let pixel = layouts.iter().find(|(stage, _)| *stage == "pixel").map(|(_, layout)| layout);
    match layouts.iter().find(|(stage, _)| *stage != "pixel") {
        None => AtCreation::Fault("a pixel stage alone".into()),
        Some((_, first)) => match Layout::join(first, pixel) {
            Ok(_) => AtCreation::Checked,
            Err(why) => AtCreation::Fault(why),
        },
    }
}

/// The check of [`at_creation`] with the translations it needs, for a worker. Whether the pipeline can be made.
pub(crate) fn plan_now(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool, key: &str) -> bool {
    if settled(shaders, graphics, quad, Some(key)).is_err() {
        return false;
    }
    match at_creation(shaders, graphics, quad) {
        AtCreation::Checked => true,
        AtCreation::Fault(why) => {
            fault(key, shaders, &why);
            false
        }
        AtCreation::Unknown => {
            fault(key, shaders, "a stage was not translated, and nobody said why");
            false
        }
    }
}

/// Says and counts a pipeline or stage under records that is not made, by our fault.
pub(crate) fn fault(key: &str, shaders: &[Arc<Shader>], why: &str) {
    let nth = PLAN_FAULTS.hit();
    tracing::error!(key, ?shaders, why, nth, "shader_interface: no pipeline is made without its push plan");
}

/// Notes a pipeline that was made.
pub(crate) fn note_made(layout: &PipelineLayout) {
    let plan = layout.plan();
    let stages = plan.first.iter().chain(&plan.pixel);
    LEFT_IN_MEMORY.fetch_add(stages.map(|stage| u64::from(stage.left_in_memory)).sum(), Ordering::Relaxed);
}

/// The pipelines of the run by their choice.
#[derive(Default)]
struct Tally {
    /// Every one that was asked, by its key.
    chosen: HashMap<String, Choice>,
    counts: Choices,
}

/// How many pipelines have which choice, kept as they are noted, so that the line never walks them.
#[derive(Clone, Default)]
struct Choices {
    records: u64,
    /// The ones left out, by reason; none that is 0.
    why: BTreeMap<Why, u64>,
}

fn tally() -> std::sync::MutexGuard<'static, Tally> {
    static ALL: OnceLock<Mutex<Tally>> = OnceLock::new();
    ALL.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

impl Tally {
    fn change(&mut self, key: &str, choice: Choice) {
        if choice == Choice::LeftOut(Why::NotAsked) {
            self.counts.add(choice);
            return;
        }
        if let Some(before) = self.chosen.insert(key.to_owned(), choice) {
            self.counts.take_back(before);
        }
        self.counts.add(choice);
    }
}

impl Choices {
    fn add(&mut self, choice: Choice) {
        match choice {
            Choice::Records => self.records += 1,
            Choice::LeftOut(why) => *self.why.entry(why).or_default() += 1,
        }
    }

    fn take_back(&mut self, choice: Choice) {
        match choice {
            Choice::Records => self.records -= 1,
            Choice::LeftOut(why) => {
                let n = self.why.get_mut(&why).expect("it was counted");
                *n -= 1;
                if *n == 0 {
                    self.why.remove(&why);
                }
            }
        }
    }

    fn line(&self) -> String {
        let Self { records, why } = self;
        let open_reads = why.get(&Why::OpenReads).copied().unwrap_or(0);
        let left_out: u64 = why.values().sum();
        let why: Vec<String> = why.iter().map(|(why, n)| format!("{why} {n}")).collect();
        format!(
            "shader_interface[records={records} left_out={left_out} why=[{}] open_reads={open_reads} plan_faults={} left_in_memory={}]",
            why.join(", "),
            PLAN_FAULTS.get(),
            LEFT_IN_MEMORY.load(Ordering::Relaxed),
        )
    }
}

/// Counts a new pipeline, its quad mask variant with `quad`; under records the counts are logged at every doubling.
pub(crate) fn note(key: &str, choice: Choice, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, quad: bool) {
    programs::note(run(), key, choice, shaders, quad, dual_src_of(shaders, graphics));
    let counts = {
        let mut tally = tally();
        tally.change(key, choice);
        let due = choice != Choice::LeftOut(Why::NotAsked) && should_warn_pow2(tally.chosen.len() as u64);
        due.then(|| tally.counts.clone())
    };
    if let Some(counts) = counts {
        tracing::info!("{}", counts.line());
        log_programs(false);
    }
}

/// Says how many programs run on records and how many are left out, and why: where that changed since it was said, and at the end.
pub(crate) fn log_programs(end: bool) {
    let mut programs = programs::programs();
    let counts = if end { Some(programs.counts()) } else { programs.news() };
    drop(programs);
    if let Some(counts) = counts {
        tracing::info!("{}{}", if end { "at the end: " } else { "" }, counts.line());
    }
}

/// The counts so far.
pub(crate) fn log_line() -> String {
    let counts = tally().counts.clone();
    counts.line()
}

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(all(test, target_os = "linux"))]
mod card_tests;
