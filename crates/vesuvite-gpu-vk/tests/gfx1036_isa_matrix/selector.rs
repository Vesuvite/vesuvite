//! Compiler selection for the Vulkan test harnesses; V2 is the only compiler and a refusal is never retried.

use std::sync::OnceLock;

use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, FloatContract, NativeProgram, Selected};

pub fn selected_compiler() -> CompilerProvenance {
    CompilerProvenance::V2
}

pub fn host_width(wave: u32) -> Width {
    match wave {
        32 => Width::W32,
        64 => Width::W64,
        _ => panic!("host wave {wave} is neither 32 nor 64"),
    }
}

pub fn compiler_name(compiler: CompilerProvenance) -> &'static str {
    match compiler {
        CompilerProvenance::V2 => "v2",
    }
}

/// `opts` with the selected compiler and an explicit host width matching `wave`.
pub fn options(opts: SpirvOptions, wave: u32) -> SpirvOptions {
    SpirvOptions {
        compiler: selected_compiler(),
        host_wave: Some(host_width(wave)),
        ..opts
    }
}

/// Requires `selected` to come from `requested` with the identity that compiler must carry.
pub fn check_provenance(selected: &Selected, requested: CompilerProvenance) -> Result<(), String> {
    if selected.compiler != requested {
        return Err(format!(
            "requested {} but {} translated",
            compiler_name(requested),
            compiler_name(selected.compiler)
        ));
    }
    if selected.translation_identity.is_none() {
        return Err(format!("{} translation identity missing", compiler_name(requested)));
    }
    Ok(())
}

pub const STRICT_FLOAT_ENV: &str = "VSV_STRICT_FLOAT";

/// The harness treats PCI vendor 0x10DE as the NV proprietary driver production keys on (`vesuvite-gpu` `shader_cache::float_contract`).
pub const VENDOR_NVIDIA: u32 = 0x10DE;

/// Mirror of `vesuvite-gpu` `shader_cache::float_contract`: `NvObservation` iff NV at host wave 32 and `strict_env != Some("1")`, else `Exact`.
pub fn float_contract(vendor_id: u32, host_wave: u32, strict_env: Option<&str>) -> FloatContract {
    if vendor_id == VENDOR_NVIDIA && host_wave == 32 && strict_env != Some("1") {
        FloatContract::NvObservation
    } else {
        FloatContract::Exact
    }
}

/// `VSV_STRICT_FLOAT`, read once per process.
pub fn strict_float_env() -> Option<&'static str> {
    static STRICT: OnceLock<Option<String>> = OnceLock::new();
    STRICT.get_or_init(|| std::env::var(STRICT_FLOAT_ENV).ok()).as_deref()
}

/// The contract a run on (`vendor_id`, `host_wave`) requests under `compiler`.
pub fn contract_for(compiler: CompilerProvenance, vendor_id: u32, host_wave: u32, strict_env: Option<&str>) -> FloatContract {
    match compiler {
        CompilerProvenance::V2 => float_contract(vendor_id, host_wave, strict_env),
    }
}

/// The contract this process requests on (`vendor_id`, `host_wave`): the selected compiler and `VSV_STRICT_FLOAT` applied. Comparators read it to pick relaxed vs exact expectations.
pub fn run_float_contract(vendor_id: u32, host_wave: u32) -> FloatContract {
    contract_for(selected_compiler(), vendor_id, host_wave, strict_float_env())
}

/// NV's generated f32 NaN, which `NvObservation` emits where the guest would keep a NaN payload.
pub const NV_CANONICAL_NAN32: u32 = 0x7fff_ffff;
/// NV's generated f16 NaN.
pub const NV_CANONICAL_NAN16: u16 = 0x7fff;

/// How comparators hold a device readback: `NvObservation` only for an NV device whose dispatch was translated under `FloatContract::NvObservation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatCompare {
    Strict,
    NvObservation,
}

impl FloatCompare {
    pub fn for_run(vendor_id: u32, contract: FloatContract) -> Self {
        if vendor_id == VENDOR_NVIDIA && contract == FloatContract::NvObservation {
            FloatCompare::NvObservation
        } else {
            FloatCompare::Strict
        }
    }

    /// A NaN-payload row (`expected` is a NaN) also accepts NV's canonical NaN under `NvObservation`.
    pub fn accepts_nan32(self, expected: u32, got: u32) -> bool {
        self == FloatCompare::NvObservation && f32::from_bits(expected).is_nan() && got == NV_CANONICAL_NAN32
    }

    pub fn accepts_nan16(self, expected: u16, got: u16) -> bool {
        let nan = |h: u16| h & 0x7c00 == 0x7c00 && h & 0x03ff != 0;
        self == FloatCompare::NvObservation && nan(expected) && got == NV_CANONICAL_NAN16
    }
}

/// Requires a v2 translation to carry exactly the `requested` float contract.
pub fn attest_float_contract(selected: &Selected, requested: FloatContract) -> Result<(), String> {
    match (selected.compiler, selected.translation_identity.as_ref()) {
        (CompilerProvenance::V2, None) => Err("v2 translation carries no identity to attest the float contract".into()),
        (CompilerProvenance::V2, Some(id)) if id.options.float != requested => {
            Err(format!("requested float contract {requested:?} but v2 translated {:?}", id.options.float))
        }
        (CompilerProvenance::V2, Some(_)) => Ok(()),
    }
}

/// Container translation with the selected compiler at host width `wave`; `opts.float_contract` is requested and attested.
pub fn translate(container: &[u8], opts: SpirvOptions, wave: u32) -> Result<Selected, String> {
    let opts = options(opts, wave);
    let selected = vesuvite_shader::translate_selected_with(container, &opts, vesuvite_shader::Validation::Required).map_err(|e| e.to_string())?;
    check_provenance(&selected, opts.compiler)?;
    attest_float_contract(&selected, opts.float_contract)?;
    Ok(selected)
}

/// Raw translation of exactly `native` with the selected compiler at host width `wave`.
pub fn translate_raw(
    container: &[u8],
    native: &NativeProgram,
    opts: SpirvOptions,
    wave: u32,
) -> Result<Selected, String> {
    let opts = options(opts, wave);
    let selected =
        vesuvite_shader::translate_raw_selected_with(container, native, &opts, vesuvite_shader::Validation::Required).map_err(|e| e.to_string())?;
    check_provenance(&selected, opts.compiler)?;
    attest_float_contract(&selected, opts.float_contract)?;
    Ok(selected)
}
