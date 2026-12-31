//! Frame generation between presented frames via `HostBackend` (Vulkan).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::host::{Host, HostList};
use crate::object::This;

/// The setting's highest choice, 6x.
const MOST_ASKED: u32 = 5;
/// What vesuvite makes to one frame of the title at most, whatever NVIDIA's library offers: 2x.
const MOST_MADE: u32 = 1;

const INPUT_REST: u32 = 0x40;
const PICTURE_REST: u32 = 0x800 | 0x80;
const STATE_COPY_DEST: u32 = 0x400;
const STATE_UAV: u32 = 0x8;

const FAILURES_TO_GIVE_UP: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    Dlss,
    Fsr,
    Mvfg,
    Ditto,
}

impl Generator {
    const ALL: [Generator; 4] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
        }
    }
}

static ASKED: AtomicU32 = AtomicU32::new(0);
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);
static OFFERED: [OnceLock<Result<u32, WhyOff>>; 4] = [const { OnceLock::new() }; 4];
static GAVE_UP: [OnceLock<WhyOff>; 4] = [const { OnceLock::new() }; 4];

/// The most generated to one frame by it, or why there is none.
fn most(generator: Generator) -> Result<u32, &'static WhyOff> {
    let at = generator.index();
    match (GAVE_UP[at].get(), OFFERED[at].get()) {
        (Some(why), _) | (None, Some(Err(why))) => Err(why),
        (None, Some(Ok(offered))) => Ok((*offered).min(MOST_MADE)),
        (None, None) => Err(&WhyOff::NotReadied),
    }
}

fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        _ => Generator::Dlss,
    }
}

/// Generated to each frame of the title from its next present on, where it can be: 0 is off.
pub fn ask(count: u32) {
    ASKED.store(count.min(MOST_ASKED), Relaxed);
    say_less();
}

pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
    say_less();
}

fn wanted() -> (Generator, u32) {
    let asked = ASKED.load(Relaxed);
    if asked == 0 {
        return (Generator::Dlss, 0);
    }
    let generator = chosen();
    let count = if crate::dlss::dlss_runs() { most(generator).map_or(0, |most| asked.min(most)) } else { 0 };
    (generator, count)
}

static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// How often it went on or off: rates counted over such a change are of neither.
static SWITCHED: AtomicU32 = AtomicU32::new(0);

pub(crate) fn switched() -> u32 {
    SWITCHED.load(Relaxed)
}

pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks once what there is, and says it and what it starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let offered = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(cfg!(windows)),
            other => Err(WhyOff::OnlyDlss(other)),
        });
        // The others are not in this vesuvite at all: the menu says so to who picks one.
        if generator == Generator::Dlss {
            lines.push(match offered {
                Ok(most) => format!("frame generation by DLSS available: NVIDIA's library offers at most {most} generated to each frame of the title, vesuvite makes at most {MOST_MADE}"),
                Err(why) => format!("frame generation by DLSS not there: {}", why.text()),
            });
        }
    }
    say_less();
    lines.push(match ASKED.load(Relaxed) {
        0 => "frame generation off at the start; changed in the layer's menu".to_owned(),
        asked => match (chosen(), most(chosen())) {
            (generator, Ok(most)) => format!("frame generation by {} asked at the start: {}x, from the first present on that DLSS upscales for", generator.name(), asked.min(most) + 1),
            (generator, Err(why)) => format!("frame generation by {} asked at the start, and stays off: {}", generator.name(), why.text()),
        },
    });
    lines
}

fn available_dlss(windows: bool) -> Result<u32, WhyOff> {
    if windows {
        return Err(WhyOff::NotOnWindows);
    }
    if CAMERA_SOURCE.get().is_none() {
        return Err(WhyOff::NoCamera);
    }
    let caps = crate::backend::backend().ok_or(WhyOff::NotReadied)?.framegen_caps();
    if caps.dlss_max_generated != 0 {
        return Ok(caps.dlss_max_generated);
    }
    if caps.dlss_file_unfound
        && let Some(missing) = vesuvite_core::dlss_files::missing_in(vesuvite_core::dlss_files::searched(), vesuvite_core::dlss_files::FRAME_GENERATION)
    {
        return Err(WhyOff::FileMissing(missing));
    }
    Err(WhyOff::NotOffered(caps.reason.unwrap_or_else(|| "NVIDIA's library gave no reason".to_owned())))
}

#[allow(dead_code)]
fn models_place(folder_named: bool) -> &'static str {
    if folder_named {
        "the model folder VSV_DLSS_PATH"
    } else {
        "vesuvite.exe's folder, as VSV_DLSS_PATH names no model folder"
    }
}

#[cfg(test)]
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[allow(dead_code)]
fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

#[allow(dead_code)]
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    match (loaded, in_folder) {
        (Some(version), _) => format!("the nvngx_dlssg.dll loaded is version {}", dotted(version)),
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            dotted(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

#[allow(dead_code)]
fn dlssg_version() -> String {
    const FILE: &str = "nvngx_dlssg.dll";
    let in_folder = crate::dlss::model_folder()
        .and_then(|folder| std::fs::read(std::path::Path::new(&folder).join(FILE)).ok())
        .and_then(|bytes| file_version(&bytes));
    dlssg_version_said(None, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests;

pub(crate) struct Dispatched {
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub reset: bool,
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// What one upscaler dispatch of the title gives frame generation.
#[allow(dead_code)]
pub(crate) struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

static COPIES: Mutex<Option<Ring>> = Mutex::new(None);
/// Whether [`COPIES`] may have any: all a dispatch asks while frame generation is off.
static COPIES_ANY: AtomicBool = AtomicBool::new(false);
static HANDED: Mutex<Handed> = Mutex::new(Handed::new());


fn describe_image(image: vesuvite_gpu_abi::ImageId) -> Option<(vesuvite_gpu_abi::ResourceDesc, (u64, u32, u32))> {
    let desc = crate::backend::backend()?.image_desc(image);
    Some((desc, (desc.width, desc.height, desc.format.0)))
}

fn make_image(desc: &vesuvite_gpu_abi::ResourceDesc, initial_layout: u32) -> Result<vesuvite_gpu_abi::ImageId, Failure> {
    let backend = crate::backend::backend().ok_or_else(|| Failure::from("no backend".to_owned()))?;
    match backend.create_image(vesuvite_gpu_abi::MemoryPool::FrameGen, desc, initial_layout, &[], None) {
        Ok(id) => Ok(id),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(error = %e, width = desc.width, height = desc.height, format = desc.format.0, "frame generation: image creation failed (said once)");
            }
            Err(Failure::of("a picture of our own", &e))
        }
    }
}

pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

mod copies;
use copies::*;

mod dispatch;
#[allow(unused_imports)]
pub use dispatch::*;

mod frames;
#[allow(unused_imports)]
pub use frames::*;

mod call;
use call::*;

mod screen;
pub use screen::screen_too_slow;

mod counts;
mod lateness;
#[cfg(test)]
pub(crate) use counts::counts;
use counts::*;

mod proof;
#[cfg(test)]
pub(crate) use proof::read_for_test;

mod owner;
pub(crate) use owner::Between;
use owner::*;

mod history;
pub(crate) use history::real_shown;

mod kept;
#[cfg(test)]
pub(crate) use kept::kept_for_test;

mod one_turn;
pub(crate) use one_turn::{handing_over, overtaken};
#[cfg(test)]
pub(crate) use one_turn::{MEANWHILE, stepped_back_for_test, waiting_for_test};

mod turn;
#[cfg(test)]
pub(crate) use turn::off_for_test;
pub(crate) use turn::{close, newly_accepted, not_shown, queued, second, turn};

#[cfg(test)]
mod copies_tests;

#[cfg(test)]
mod handed_tests;

#[cfg(all(test, target_os = "linux"))]
mod on_card_tests;

#[cfg(test)]
mod matrices_tests;

#[cfg(test)]
mod give_up_tests;

#[cfg(test)]
mod status_tests;

mod failure;
use failure::*;

mod status;
pub use status::*;

mod give_up;
#[allow(unused_imports)]
pub use give_up::*;
