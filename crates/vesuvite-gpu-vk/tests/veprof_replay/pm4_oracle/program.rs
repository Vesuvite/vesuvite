//! From a captured shader container to the machine code and launch registers of its compute program.

use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};
use vesuvite_shader::{Container, FourCC, FssmDynamicHeapAccess, HwStage, RootParam, UsedResource, native_programs};

use super::SkipReason;
use super::isa_scan::{CodeFacts, scan};
use super::pm4::resource_registers;
use super::pointers::Addresses;
use super::rewrite::{self, RewrittenLaunch};
use super::types::{Launch, RAW_DX10_CLAMP, RAW_FLOAT_MODE, RAW_IEEE_MODE, Wave};

/// User-data dwords a compute dispatch has registers for.
pub const USER_SGPRS: u8 = 16;

/// `COMPUTE_PGM_RSRC2` bits this oracle sets up nothing for: `SCRATCH_EN`, `TRAP_PRESENT`, every exception enable, and bit 31.
const RSRC2_REFUSED: u32 = 1 | 1 << 6 | 0b11 << 13 | 0xff << 24;

/// One captured compute program as the hardware runs it.
///
/// Heap pointers: a `Table`, `ResourceHeap` or `SamplerHeap` parameter is one SGPR, the low half of an address whose
/// high half the code zeroes itself (`s_mov_b32 s5, 0` before `s_load_dwordx4 s[0:3], s[4:5]` in title shader
/// `4848dd3d7139514c`), so these targets must lie below 4 GiB. `heap_pointers_have_a_zero_high_half` checks it for
/// every load of the corpus whose base it can trace to such a parameter. Most other scalar loads, and the GLOBAL loads of
/// programs without ray queries, read constant tables inside `code` relative to the program counter.
///
/// Spilled user data: `s0` and `s1 & 0xff` hold a 40-bit address, and the parameter declared at user-data dword
/// `N >= 16` is at byte `4 * (N - 16)` of that table, in the width it would have in SGPRs. No program of the title's
/// corpus is spilled; the layout was measured on the console's BVH builder (`vesuvite-shader/src/spill.rs` before c446e398).
#[derive(Debug, Clone)]
pub struct NativeLaunch {
    pub code: Vec<u8>,
    pub wave64: bool,
    pub vgprs: u16,
    /// Built, not captured: the container stores no `COMPUTE_PGM_RSRC1`. Its `FLOAT_MODE` 0xc0 matches the dword at +0x44
    /// of all 2,682 compute records of the corpus. `WGP_MODE` is 0: no program of the corpus holds the `buffer_gl0_inv`
    /// that waves on two CUs need after a barrier, and `0aa7934094794dbf` passes buffer data between the waves of a group
    /// on `s_barrier` alone, which reads stale lines when its group spans both CUs. `DX10_CLAMP`, `IEEE` and `MEM_ORDERED`
    /// have no witness.
    pub rsrc1: u32,
    /// The guest's own `COMPUTE_PGM_RSRC2`.
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub user_sgprs: u8,
    pub layout: Vec<RootParam>,
    /// As [`NativeProgram::used`], with the dynamic-heap sentinel [`NativeLaunch::resources`] leaves out.
    pub used: Vec<UsedResource>,
    pub spilled: bool,
    pub facts: CodeFacts,
}

impl NativeLaunch {
    /// The descriptor ranges the program reads.
    pub fn resources(&self) -> impl Iterator<Item = &UsedResource> {
        self.used.iter().filter(|u| !FssmDynamicHeapAccess::is_meta_sentinel(u))
    }
}

/// The one compute program of a DXBC container, refused when the oracle cannot launch it faithfully.
pub fn native_launch(container: &[u8]) -> Result<NativeLaunch, SkipReason> {
    launch_program(compute_program(container)?)
}

/// The program of `container` with its `v_mad_f32`, `v_mac_f32` and `v_madak_f32` rewritten for the iGPU, and its addresses.
///
/// `None` unless one of the three is what [`native_launch`] refuses first, whose own reason stands in that case.
pub fn rewritten_mad_launch(container: &[u8]) -> Result<Option<RewrittenLaunch>, SkipReason> {
    compute_program(container).map_or(Ok(None), rewritten_mad_program)
}

fn compute_program(container: &[u8]) -> Result<NativeProgram, SkipReason> {
    let missing = SkipReason::NoNativeProgram;
    let parsed = Container::parse(container).map_err(|e| missing(format!("container: {e}")))?;
    let dxil = parsed.part(FourCC::DXIL).ok_or_else(|| missing("no DXIL part".into()))?;
    let programs = native_programs(dxil.data).map_err(|e| missing(format!("native programs: {e}")))?;
    let count = programs.len();
    let [program]: [NativeProgram; 1] =
        programs.try_into().map_err(|_| missing(format!("{count} native programs, expected one")))?;
    Ok(program)
}

/// `COMPUTE_PGM_RSRC1.WGP_MODE`, which spreads a group over two CUs with an L0 cache each.
pub(super) const WGP_MODE: u32 = 1 << 29;

/// Why a group can never start on one CU, whose two SIMDs hold 16 waves and 1024 wave32 or 512 wave64 VGPRs each.
fn exceeds_one_cu(threads: [u32; 3], wave64: bool, vgprs: u16) -> Option<String> {
    let (lanes, granule, file) = if wave64 { (64, 8, 512) } else { (32, 16, 1024) };
    let per_simd = threads.iter().product::<u32>().div_ceil(lanes).div_ceil(2);
    let held = per_simd * u32::from(vgprs).next_multiple_of(granule);
    (per_simd > 16 || held > file).then(|| format!("{threads:?} threads put {per_simd} waves and {held} VGPRs on a SIMD of {file}"))
}

pub(super) fn launch_program(program: NativeProgram) -> Result<NativeLaunch, SkipReason> {
    let (cs, vgpr_count) = launch_state(&program)?;
    let facts = scan(&program.code, program.wave64, program.vgprs)?;
    assemble(program, cs, vgpr_count, facts)
}

pub(super) fn rewritten_mad_program(program: NativeProgram) -> Result<Option<RewrittenLaunch>, SkipReason> {
    let Ok((cs, vgpr_count)) = launch_state(&program) else { return Ok(None) };
    let (wave64, vgprs) = (program.wave64, program.vgprs);
    match scan(&program.code, wave64, vgprs) {
        Err(SkipReason::UnsupportedOpcode(why)) if rewrite::names_first_site(&program.code, &why) => {}
        _ => return Ok(None),
    }
    let rewritten = rewrite::rewrite_mads(&program.code, wave64, vgprs, vgpr_count)?;
    let scratch_end = rewritten.stats.scratch_vgpr.map(|v| v + 1);
    if let Some(why) = scratch_end.and_then(|end| exceeds_one_cu(cs.threads, wave64, end)) {
        return Err(SkipReason::MadRewrite(format!("with a scratch VGPR, {why}")));
    }
    let mut launch = assemble(program, cs, scratch_end.unwrap_or(vgpr_count), rewritten.facts)?;
    // The original code bounds its PC-relative loads; the stubs behind it must not.
    let addresses = Addresses::of(&launch).map_err(SkipReason::UnprovenAddress)?;
    rewrite::refuse_sites_read_as_data(&launch)?;
    launch.code = rewritten.code;
    launch.vgprs = scratch_end.unwrap_or(vgprs);
    Ok(Some(RewrittenLaunch { launch, addresses, stats: rewritten.stats }))
}

/// Refuses launch state the oracle does not set up; returns the rest with the VGPRs a wave needs.
fn launch_state(program: &NativeProgram) -> Result<(ComputeIo, u16), SkipReason> {
    let (HwStage::Cs, StageIo::Cs(cs)) = (program.stage, &program.io) else {
        return Err(SkipReason::NoNativeProgram(format!("the native program is a {:?} stage", program.stage)));
    };
    let refuse = |why: String| Err(SkipReason::LaunchState(why));
    let user_sgprs = cs.user_sgprs();
    if cs.rsrc2 & RSRC2_REFUSED != 0 {
        return refuse(format!("COMPUTE_PGM_RSRC2 {:#010x} enables scratch, traps or exceptions", cs.rsrc2));
    }
    if user_sgprs > USER_SGPRS {
        return refuse(format!("{user_sgprs} user SGPRs"));
    }
    if cs.thread_id_vgprs() > 3 {
        return refuse(format!("COMPUTE_PGM_RSRC2 {:#010x} asks for a fourth thread id", cs.rsrc2));
    }
    if !program.is_spilled() && let Some(p) = program.layout.iter().find(|p| p.sgprs > 0 && u32::from(p.user_data) + p.sgprs > user_sgprs.into())
    {
        return refuse(format!("root slot {} lies past the {user_sgprs} user SGPRs", p.slot));
    }
    let vgpr_count = program.vgprs.max(cs.thread_id_vgprs().into());
    if let Some(why) = exceeds_one_cu(cs.threads, program.wave64, vgpr_count) {
        return refuse(why);
    }
    Ok((cs.clone(), vgpr_count))
}

fn assemble(program: NativeProgram, cs: ComputeIo, vgpr_count: u16, facts: CodeFacts) -> Result<NativeLaunch, SkipReason> {
    let spilled = program.is_spilled();
    let NativeProgram { wave64, vgprs, layout, used, code, .. } = program;
    let user_sgprs = cs.user_sgprs();
    let [rsrc1, _] = resource_registers(&Launch {
        guest_wave: if wave64 { Wave::W64 } else { Wave::W32 },
        threads: cs.threads,
        groups: [1; 3],
        vgpr_count,
        sgpr_count: 0,
        lds_bytes: cs.lds_bytes(),
        user_sgpr_count: user_sgprs,
        float_mode: RAW_FLOAT_MODE,
        dx10_clamp: RAW_DX10_CLAMP,
        ieee_mode: RAW_IEEE_MODE,
    })
    .map_err(|e| SkipReason::LaunchState(e.detail))?;
    Ok(NativeLaunch {
        code,
        wave64,
        vgprs,
        rsrc1: rsrc1 & !WGP_MODE,
        rsrc2: cs.rsrc2,
        threads: cs.threads,
        user_sgprs,
        layout,
        used,
        spilled,
        facts,
    })
}
