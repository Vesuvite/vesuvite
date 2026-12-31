//! A start that ends because its run cannot have records: why, in the log's words and in a sentence for the player.

use vesuvite_gpu_abi::records_limits::{NO_HEAP, ONLY_RAM};

pub use vesuvite_core::EXIT_START_REFUSED as EXIT_NO_RECORDS;

/// What a player can do something about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalKind {
    /// The card does not give the title's addresses.
    Addresses,
    /// The driver maps no memory at an address of our choice.
    PlacedMaps,
    /// Other programs hold the card memory.
    Memory,
    /// The title's graphics heap, one large block, was not made.
    GraphicsHeap,
    /// Something in this process lies where the title's memory must: no sentence of ours is short and true, so the log's own line is what is said.
    Taken,
    /// The card shows no pictures in the window: the sentence names the card, and is made where that is known.
    Window,
    /// The package lacks shaders that replace the title's: the detail is the sentence.
    Replacements,
    /// A switch asks for what this build does not have.
    Switch,
    /// The title's buffers or command lists have no memory at their own addresses.
    TitleMemory,
    /// The card or its driver lacks something else.
    Device,
}

/// The sentences of the engine and of its backends that refuse records, by a part that stays the same. The first one found counts: a refused address says so before the driver's error in it does.
const SORTED: [(&str, RefusalKind); 40] = [
    (NO_HEAP, RefusalKind::GraphicsHeap),
    ("VK_KHR_ray_tracing_position_fetch", RefusalKind::Device),
    (ONLY_RAM, RefusalKind::Memory),
    ("no graphics heap", RefusalKind::Memory),
    ("no memory for its copy of the view heap", RefusalKind::Memory),
    ("no card memory kind available", RefusalKind::Memory),
    // Before the reason of the driver or the system that ends this sentence.
    ("nor does it take RAM of ours at", RefusalKind::PlacedMaps),
    ("VK_EXT_map_memory_placed", RefusalKind::PlacedMaps),
    ("bufferDeviceAddressCaptureReplay", RefusalKind::Addresses),
    ("the driver refuses the address", RefusalKind::Addresses),
    ("the driver puts memory for", RefusalKind::Addresses),
    ("the driver puts the contiguous graphics heap", RefusalKind::Addresses),
    ("K is not 0", RefusalKind::Addresses),
    ("no memory at their own addresses", RefusalKind::TitleMemory),
    ("nor its command lists have memory at their own addresses", RefusalKind::TitleMemory),
    ("out of memory: ", RefusalKind::Memory),
    ("ERROR_OUT_OF_DEVICE_MEMORY", RefusalKind::Memory),
    ("the device offers ", RefusalKind::Device),
    ("residencyNonResidentStrict", RefusalKind::Device),
    ("it needs a descriptor buffer", RefusalKind::Device),
    ("a descriptor buffer needs VK_EXT_descriptor_buffer", RefusalKind::Device),
    ("no descriptor buffers", RefusalKind::Device),
    ("(descriptor buffer)", RefusalKind::Device),
    ("buffers start on ", RefusalKind::Device),
    ("the device has no null descriptors", RefusalKind::Device),
    ("bytes of descriptors", RefusalKind::Device),
    ("uniform descriptors of ", RefusalKind::Device),
    ("host encode limit", RefusalKind::Device),
    ("Resizable BAR is off", RefusalKind::Device),
    ("the CPU cannot write its memory", RefusalKind::Device),
    ("create the final set 0", RefusalKind::Device),
    ("allocate the final set 0", RefusalKind::Device),
    ("a second set", RefusalKind::Device),
    ("the engine hands out ", RefusalKind::Device),
    ("the final set 0 has ", RefusalKind::Device),
    ("no final set 0", RefusalKind::Device),
    ("no backend to make it", RefusalKind::Device),
    ("no device when the first pipeline was created", RefusalKind::Device),
    ("no records interface", RefusalKind::Device),
    ("create sampler", RefusalKind::Device),
];

/// The kind of `why`; `None` for a sentence nobody sorted.
fn sorted(why: &str) -> Option<RefusalKind> {
    SORTED.iter().find(|(part, _)| why.contains(part)).map(|&(_, kind)| kind)
}

/// As [`sorted`], where one that nobody sorted is the device's, and said.
fn classify(why: &str) -> RefusalKind {
    sorted(why).unwrap_or_else(|| {
        tracing::error!(why, "start refused for a reason that nobody sorted: the player is told of the card and its driver");
        RefusalKind::Device
    })
}

/// Why a start ended before the title ran. Whoever starts passes it on as it is: the process ends with [`EXIT_NO_RECORDS`] and [`Self::player_message`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartRefused {
    pub kind: RefusalKind,
    /// In the words of the log.
    pub detail: String,
}

impl StartRefused {
    /// Says it in the log too, so it is made once in a start.
    pub(crate) fn new(why: &str) -> Self {
        let kind = classify(why);
        tracing::error!(?kind, detail = why, "start refused: cannot run records");
        Self { kind, detail: why.into() }
    }

    /// The start asks by a switch for what this build does not have; said in the log as [`Self::new`] says its own.
    pub(super) fn by_switch(why: String) -> Self {
        tracing::error!(detail = why, "start refused: a switch asks for what this build does not have");
        Self { kind: RefusalKind::Switch, detail: why }
    }

    /// A refusal whose kind its caller knows; said in the log here.
    pub fn of(kind: RefusalKind, why: String) -> Self {
        tracing::error!(?kind, detail = why, "start refused: the title's memory could not be prepared");
        Self { kind, detail: why }
    }

    /// One sentence in the player's language; of [`RefusalKind::Taken`], [`RefusalKind::Window`] and [`RefusalKind::Replacements`] what it was made with, on one line.
    pub fn player_message(&self) -> &str {
        vesuvite_core::i18n::text(match self.kind {
            RefusalKind::Taken | RefusalKind::Window | RefusalKind::Replacements => return self.detail.lines().next().unwrap_or_default(),
            RefusalKind::Addresses => "start.no_records_addresses",
            RefusalKind::PlacedMaps => "start.no_records_placed_maps",
            RefusalKind::Memory => "start.no_records_memory",
            RefusalKind::GraphicsHeap => "start.no_records_graphics_heap",
            RefusalKind::Switch => "start.no_records_switch",
            RefusalKind::TitleMemory => "start.no_records_title_memory",
            RefusalKind::Device => "start.no_records_device",
        })
    }
}

impl std::fmt::Display for StartRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the start is refused: {}", self.detail)
    }
}

impl std::error::Error for StartRefused {}

#[cfg(test)]
mod tests;
