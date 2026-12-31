//! What a translated stage and a finished pipeline say of their bindings: a push plan that was checked.

use vesuvite_gpu_abi::identity::CacheModeSet;
use vesuvite_gpu_abi::interface::{ShaderInterface, compiled_numbers, digest};
use vesuvite_gpu_abi::push_plan::{PushPlan, RootKind, Side, StagePlan, place_roots};
use vesuvite_gpu_abi::records_layout::RecordsLayout;
use vesuvite_shader::HwStage;

/// How a translated stage is bound. Every [`Translated`](super::super::Translated) has one, and only [`Layout::of`] makes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout(pub(crate) StagePlan);

/// How a pipeline is bound. The plan has no other home, so whoever has it has its pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PipelineLayout(pub(crate) PushPlan);

impl PipelineLayout {
    /// What the walk of a bind fills in.
    pub(crate) fn plan(&self) -> &PushPlan {
        &self.0
    }
}

/// The place in the push data of a stage that has a translation.
pub(crate) fn side_of(stage: HwStage) -> Option<Side> {
    match stage {
        HwStage::Vs | HwStage::Ms => Some(Side::First),
        HwStage::Ps => Some(Side::Pixel),
        HwStage::Cs => Some(Side::Compute),
        _ => None,
    }
}

impl Layout {
    /// The layout of a `stage` under `interface`: `plan` is what its module came with, `roots` are its program's own root parameters. An error is a fault of the compiler or of a cache, never repaired.
    pub(crate) fn of(
        interface: impl Into<Option<ShaderInterface>>,
        stage: HwStage,
        plan: Option<&StagePlan>,
        roots: &[(u8, RootKind)],
    ) -> Result<Self, String> {
        let Some(ShaderInterface::Records { .. }) = interface.into() else {
            return Err("a stage without the records interface, which nothing binds".into());
        };
        let plan = plan.ok_or("no push plan under the records interface")?;
        plan.check().map_err(|fault| format!("push plan: {fault:?}"))?;
        if side_of(stage) != Some(plan.side) {
            return Err(format!("the push plan of a {:?} stage beside a {stage:?} module", plan.side));
        }
        let own = place_roots(roots.iter().copied()).map_err(|fault| format!("root signature: {fault:?}"))?;
        if own != plan.roots {
            return Err(format!("a push plan with the root words {:?} for a program with {own:?}", plan.roots));
        }
        Ok(Self(plan.clone()))
    }

    /// The layout of a pipeline of these stages. `pixel` is `None` where the pixel stage is none, or ours and reads the quad mask alone.
    pub(crate) fn join(first: &Self, pixel: Option<&Self>) -> Result<PipelineLayout, String> {
        PushPlan::join(Some(first.0.clone()), pixel.map(|pixel| pixel.0.clone()))
            .map(PipelineLayout)
            .map_err(|fault| format!("the push plans do not join: {fault:?}"))
    }
}

/// Whether shaders under `interface` count their picks of views (`crate::loopreport::picks`), which is code of theirs.
pub(crate) fn checks_picks(interface: impl Into<Option<ShaderInterface>>) -> bool {
    interface.into().is_some() && crate::loopreport::picks::on()
}

/// What the key of a translated shader holds of `interface`: nothing where none is named. A driver binary's names hold more ([`driver_key_bytes_of`]).
pub(crate) fn key_bytes(interface: impl Into<Option<ShaderInterface>>) -> Vec<u8> {
    let interface = interface.into();
    key_bytes_with(interface, checks_picks(interface))
}

pub(super) fn key_bytes_with(interface: impl Into<Option<ShaderInterface>>, checks_picks: bool) -> Vec<u8> {
    let Some(ShaderInterface::Records { k_high }) = interface.into() else { return Vec::new() };
    let check: &[u8] = if checks_picks { b"checks picks" } else { b"" };
    [&b"vesuvite-records"[..], &k_high.to_le_bytes(), &digest(&compiled_numbers()), check].concat()
}

const RECORDS_MARK: &str = " records ";

/// The mode the driver's binaries of a shader called `name` ([`Shader::name`](super::Shader::name)) are kept under.
pub(crate) fn mode_of_name(name: &str, mode: CacheModeSet) -> CacheModeSet {
    // K has no part in it.
    mode_under(name.contains(RECORDS_MARK).then_some(ShaderInterface::Records { k_high: 0 }), mode)
}

/// The mode a pipeline of `interface` is made and kept under; the device's own where none is named.
pub(crate) fn mode_under(interface: Option<ShaderInterface>, mode: CacheModeSet) -> CacheModeSet {
    interface.map_or(mode.with_plain_records(false), |interface| mode.under(interface))
}

/// What the layout of a records shader called `name` is made of where its sets are plain ones: its name is of the other layout.
pub(crate) fn plain_layout_of_name(name: &str, mode: CacheModeSet) -> Option<[u8; 32]> {
    let layout = mode.records_layout();
    // K stands in the name.
    (name.contains(RECORDS_MARK) && *layout == RecordsLayout::PLAIN).then(|| layout.digest(0))
}

/// What a name made under `mode` holds of its layout: [`driver_key_bytes_of`] the one that mode has.
pub(crate) fn driver_key_bytes_in(interface: impl Into<Option<ShaderInterface>>, mode: CacheModeSet) -> Vec<u8> {
    driver_key_bytes_of(interface, mode.records_layout())
}

/// What every name of a driver binary holds of `interface` where the binary is found without its code: what its shaders' keys hold, and what its pipeline layout is made of, as the content key does. Without the second a binary made for another layout would be taken for the one that is asked for. Nothing for lists.
pub(crate) fn driver_key_bytes_of(interface: impl Into<Option<ShaderInterface>>, layout: &RecordsLayout) -> Vec<u8> {
    let interface = interface.into();
    let mut bytes = key_bytes(interface);
    if let Some(ShaderInterface::Records { k_high }) = interface {
        bytes.extend(layout.digest(k_high));
    }
    bytes
}

/// [`driver_key_bytes_of`] for names made of text. A name that is a shader's, of the layout in descriptor buffers: what is stored under it adds the mode's own ([`driver_key_bytes_in`]).
pub(crate) fn driver_key_text(interface: impl Into<Option<ShaderInterface>>) -> String {
    driver_key_text_of(interface, &RecordsLayout::OURS)
}

/// [`driver_key_text`] for names that are looked up in what an earlier run left, without the mode of the device: they say themselves which kind of set it has.
pub(crate) fn kept_name_text(interface: impl Into<Option<ShaderInterface>>) -> String {
    kept_name_text_of(interface, crate::backend::backend().is_some_and(|backend| backend.plain_records()))
}

pub(super) fn kept_name_text_of(interface: impl Into<Option<ShaderInterface>>, plain: bool) -> String {
    driver_key_text_of(interface, RecordsLayout::ours(plain))
}

pub(crate) fn driver_key_text_of(interface: impl Into<Option<ShaderInterface>>, layout: &RecordsLayout) -> String {
    let Some(interface @ ShaderInterface::Records { .. }) = interface.into() else { return String::new() };
    format!("{RECORDS_MARK}{}", &blake3::hash(&driver_key_bytes_of(interface, layout)).to_hex()[..16])
}
