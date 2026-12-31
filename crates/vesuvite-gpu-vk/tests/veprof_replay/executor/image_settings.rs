//! What each way of creating and using render targets costs on one device: clears, depth, g-buffer, sampling, storage and copies at the title's sizes and formats.

use super::attachments::{ALL, SHADER_RW};
use super::*;

mod passes;
pub mod placement;
mod report;

pub(super) use passes::compile_shader;
pub use report::run;

const VIEW_EXTENT: vk::Extent2D = vk::Extent2D { width: 2560, height: 1440 };
const SHADOW_EXTENT: vk::Extent2D = vk::Extent2D { width: 2048, height: 8192 };

/// The formats an image is made viewable in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Views {
    /// `MUTABLE_FORMAT` and the whole typeless family, integer formats included, as the backend lists it.
    Family,
    /// `MUTABLE_FORMAT` and only the sRGB twin.
    SrgbTwin,
    /// `MUTABLE_FORMAT` and no list.
    Unlisted,
    /// No `MUTABLE_FORMAT`.
    Fixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Memory {
    /// Offsets in one block, as the backend's texture slabs.
    Slab,
    /// A slab in which every image starts on, and the block ends on, a 2 MiB page.
    WholePages,
    /// A slab a buffer also covers, to read the same memory without the images.
    Probed,
    /// A slab, with the `ALIAS` flag.
    Aliased,
    Own,
    Dedicated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Settings {
    pub(super) name: &'static str,
    pub(super) views: Views,
    pub(super) extended_usage: bool,
    pub(super) storage_everywhere: bool,
    pub(super) optimal_layouts: bool,
    pub(super) clear_by_load_op: bool,
    pub(super) memory: Memory,
}

const GAME: Settings = Settings {
    name: "game",
    views: Views::Family,
    extended_usage: true,
    storage_everywhere: false,
    optimal_layouts: false,
    clear_by_load_op: true,
    memory: Memory::Slab,
};

/// The backend's settings, the same again as the noise floor, one change at a time, and every change at once.
pub(super) const SETTINGS: [Settings; 13] = [
    GAME,
    Settings { name: "game-again", ..GAME },
    Settings { name: "dedicated", memory: Memory::Dedicated, ..GAME },
    Settings { name: "own-memory", memory: Memory::Own, ..GAME },
    Settings { name: "aliased", memory: Memory::Aliased, ..GAME },
    Settings { name: "no-mutable", views: Views::Fixed, ..GAME },
    Settings { name: "srgb-list", views: Views::SrgbTwin, ..GAME },
    Settings { name: "no-list", views: Views::Unlisted, ..GAME },
    Settings { name: "no-extended", extended_usage: false, ..GAME },
    Settings { name: "storage-everywhere", storage_everywhere: true, ..GAME },
    Settings { name: "optimal-layouts", optimal_layouts: true, ..GAME },
    Settings { name: "clear-command", clear_by_load_op: false, ..GAME },
    Settings {
        name: "all-lean",
        views: Views::Fixed,
        extended_usage: false,
        storage_everywhere: false,
        optimal_layouts: true,
        clear_by_load_op: true,
        memory: Memory::Dedicated,
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    Color0,
    Color1,
    Color2,
    Color3,
    Color4,
    Color5,
    Depth,
    Hdr,
    LinearZ,
    Mask,
    Packed,
    Shadow,
    Depth24,
    HdrCopy,
    DepthCopy,
}

impl Target {
    pub(super) const COLORS: [Self; 6] = [Self::Color0, Self::Color1, Self::Color2, Self::Color3, Self::Color4, Self::Color5];
    pub(super) const EVERY: [Self; 15] = [
        Self::Color0,
        Self::Color1,
        Self::Color2,
        Self::Color3,
        Self::Color4,
        Self::Color5,
        Self::Depth,
        Self::Hdr,
        Self::LinearZ,
        Self::Mask,
        Self::Packed,
        Self::Shadow,
        Self::Depth24,
        Self::HdrCopy,
        Self::DepthCopy,
    ];

    /// The format of the image and of its attachment and shader views.
    pub(super) fn formats(self) -> (vk::Format, vk::Format) {
        let same = |f| (f, f);
        match self {
            Self::Color0 => (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB),
            Self::Color1 | Self::Color2 | Self::Color3 | Self::Color5 => same(vk::Format::R8G8B8A8_UNORM),
            Self::Color4 => same(vk::Format::R16G16_SFLOAT),
            Self::Depth | Self::DepthCopy => same(vk::Format::D32_SFLOAT_S8_UINT),
            Self::Depth24 => same(vk::Format::D24_UNORM_S8_UINT),
            Self::Shadow => same(vk::Format::D16_UNORM),
            Self::Hdr | Self::HdrCopy => same(vk::Format::R16G16B16A16_SFLOAT),
            Self::LinearZ => same(vk::Format::R32_SFLOAT),
            Self::Mask => same(vk::Format::R8_UNORM),
            Self::Packed => same(vk::Format::B10G11R11_UFLOAT_PACK32),
        }
    }

    pub(super) fn is_depth(self) -> bool {
        matches!(self, Self::Depth | Self::DepthCopy | Self::Depth24 | Self::Shadow)
    }

    pub(super) fn extent(self) -> vk::Extent2D {
        if self == Self::Shadow { SHADOW_EXTENT } else { VIEW_EXTENT }
    }

    fn usage(self) -> vk::ImageUsageFlags {
        let own = match self {
            _ if self.is_depth() => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            Self::Hdr | Self::HdrCopy => vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE,
            Self::LinearZ | Self::Mask | Self::Packed => vk::ImageUsageFlags::STORAGE,
            _ => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
        own | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
    }
}

/// One set of targets made with one set of settings.
pub(super) struct Targets {
    pub(super) settings: Settings,
    pub(super) images: Vec<DevImage>,
    /// A view of the depth plane alone where the format has two.
    pub(super) sampled: Vec<vk::ImageView>,
    pub(super) layouts: Vec<vk::ImageLayout>,
    pub(super) requirements: Vec<String>,
}

impl Targets {
    pub(super) fn new(scope: &mut Scope<'_>, settings: Settings) -> Result<Self, String> {
        let d = scope.d();
        let mut made = Vec::new();
        for target in Target::EVERY {
            let image = create_image(d, settings, target)?;
            scope.owned.images.push(DevImage {
                image,
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
                format: target.formats().1,
                aspect: vk_format_aspect(target.formats().0),
                usage: target.usage(),
                mips: 1,
                layers: 1,
                rule: ImageRule::Plain,
            });
            made.push(scope.owned.images.len() - 1);
        }
        let mut needs = Vec::new();
        for &i in &made {
            let mut dedicated = vk::MemoryDedicatedRequirements::default();
            let mut req = vk::MemoryRequirements2::default().push_next(&mut dedicated);
            let info = vk::ImageMemoryRequirementsInfo2::default().image(scope.owned.images[i].image);
            unsafe { d.get_image_memory_requirements2(&info, &mut req) };
            let req = req.memory_requirements;
            needs.push((req, dedicated.prefers_dedicated_allocation == vk::TRUE, dedicated.requires_dedicated_allocation == vk::TRUE));
        }
        let (used, started) = (video_memory_used(scope.dev), std::time::Instant::now());
        bind(scope, settings, &made, &needs.iter().map(|n| n.0).collect::<Vec<_>>())?;
        let taken = started.elapsed();
        let mut sampled = Vec::new();
        for (&i, target) in made.iter().zip(Target::EVERY) {
            let of = scope.owned.images[i];
            scope.owned.images[i].view = create_view(d, &of, of.aspect)?;
            let depth_only = of.aspect & !vk::ImageAspectFlags::STENCIL;
            let view = create_view(d, &of, depth_only)?;
            scope.owned.image_views.push(view);
            sampled.push(view);
            debug_assert_eq!(of.format, target.formats().1);
        }
        let asked: u64 = needs.iter().map(|n| n.0.size).sum();
        let grew = video_memory_used(scope.dev).saturating_sub(used);
        let mut requirements = vec![format!("memory: {asked} bytes asked, {grew} used, made in {taken:?}")];
        requirements.extend(Target::EVERY
            .iter()
            .zip(&needs)
            .map(|(t, (r, prefers, requires))| {
                format!("{t:?} size={} align={} types={:#x} prefers_dedicated={prefers} requires_dedicated={requires}", r.size, r.alignment, r.memory_type_bits)
            }));
        let images = made.iter().map(|&i| scope.owned.images[i]).collect();
        Ok(Self { settings, images, sampled, layouts: vec![vk::ImageLayout::UNDEFINED; Target::EVERY.len()], requirements })
    }

    pub(super) fn image(&self, target: Target) -> &DevImage {
        &self.images[target as usize]
    }

    /// The layout `wanted` stands for: itself, or `GENERAL` where the settings keep images there.
    pub(super) fn layout(&self, wanted: vk::ImageLayout) -> vk::ImageLayout {
        if self.settings.optimal_layouts { wanted } else { vk::ImageLayout::GENERAL }
    }

    /// Orders everything before against everything after, moving `uses` into their layouts.
    pub(super) fn barrier(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, uses: &[(Target, vk::ImageLayout)]) {
        let mut moves = Vec::new();
        for &(target, wanted) in uses {
            let (old, new) = (self.layouts[target as usize], self.layout(wanted));
            if old != new {
                moves.push(image_barrier(self.image(target), old, new, (ALL, SHADER_RW), (ALL, SHADER_RW)));
                self.layouts[target as usize] = new;
            }
        }
        let all = [vk::MemoryBarrier2::default()
            .src_stage_mask(ALL)
            .src_access_mask(SHADER_RW)
            .dst_stage_mask(ALL)
            .dst_access_mask(SHADER_RW)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all).image_memory_barriers(&moves)) };
    }
}

/// Bytes of video memory this process uses, as `VK_EXT_memory_budget` counts them.
fn video_memory_used(dev: &TargetDevice) -> u64 {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe { dev.instance().get_physical_device_memory_properties2(dev.pd, &mut props) };
    let heaps = props.memory_properties;
    let local = |i: &usize| heaps.memory_heaps[*i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
    (0..heaps.memory_heap_count as usize).filter(local).map(|i| budget.heap_usage[i]).sum()
}

/// The format, flags, usage and format list of a target's image.
pub(super) fn image_plan(settings: Settings, target: Target) -> (vk::Format, vk::ImageCreateFlags, vk::ImageUsageFlags, Vec<vk::Format>) {
    let (mut format, view) = target.formats();
    let mut flags = vk::ImageCreateFlags::empty();
    let list = match settings.views {
        Views::Family => backend_view_formats(format, &[]).expect("every target has a DXGI format"),
        Views::SrgbTwin if view != format => vec![format, view],
        Views::SrgbTwin => vec![format],
        Views::Unlisted | Views::Fixed => Vec::new(),
    };
    if settings.views == Views::Fixed {
        format = view;
    } else {
        flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
    }
    if settings.extended_usage {
        flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
    }
    if settings.memory == Memory::Aliased {
        flags |= vk::ImageCreateFlags::ALIAS;
    }
    let mut usage = target.usage();
    if settings.storage_everywhere && !target.is_depth() {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    (format, flags, usage, list)
}

fn create_image(d: &ash::Device, settings: Settings, target: Target) -> Result<vk::Image, String> {
    let (format, flags, usage, list) = image_plan(settings, target);
    let vk::Extent2D { width, height } = target.extent();
    let mut listed = vk::ImageFormatListCreateInfo::default().view_formats(&list);
    let mut info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width, height, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage);
    if !list.is_empty() {
        info = info.push_next(&mut listed);
    }
    unsafe { d.create_image(&info, None) }.map_err(|e| format!("{} {target:?}: create image: {e:?}", settings.name))
}

fn create_view(d: &ash::Device, of: &DevImage, aspect: vk::ImageAspectFlags) -> Result<vk::ImageView, String> {
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(of.usage);
    let info = vk::ImageViewCreateInfo::default()
        .image(of.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(of.format)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1))
        .push_next(&mut usage);
    unsafe { d.create_image_view(&info, None) }.map_err(|e| format!("view {of:?}: {e:?}"))
}

fn bind(scope: &mut Scope<'_>, settings: Settings, made: &[usize], needs: &[vk::MemoryRequirements]) -> Result<(), String> {
    let (dev, d) = (scope.dev, scope.d());
    let allocate = |size: u64, types: u32, dedicated: Option<vk::Image>| {
        let index = dev.memory_type(types, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no video memory type for a target")?;
        let mut only = vk::MemoryDedicatedAllocateInfo::default().image(dedicated.unwrap_or_default());
        let mut address = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(index);
        if dedicated.is_some() {
            info = info.push_next(&mut only);
        }
        if settings.memory == Memory::Probed {
            info = info.push_next(&mut address);
        }
        unsafe { d.allocate_memory(&info, None) }.map_err(|e| format!("{}: allocate {size} bytes: {e:?}", settings.name))
    };
    let placed = |image: vk::Image, memory: vk::DeviceMemory, at: u64| {
        unsafe { d.bind_image_memory(image, memory, at) }.map_err(|e| format!("{}: bind: {e:?}", settings.name))
    };
    if matches!(settings.memory, Memory::Slab | Memory::WholePages | Memory::Probed | Memory::Aliased) {
        let types = needs.iter().fold(u32::MAX, |bits, r| bits & r.memory_type_bits);
        let page = if settings.memory == Memory::WholePages { 2 << 20 } else { 1 };
        let mut end = 0u64;
        let offsets: Vec<u64> = needs
            .iter()
            .map(|r| {
                let at = end.next_multiple_of(r.alignment.max(page));
                end = at + r.size;
                at
            })
            .collect();
        let memory = allocate(end.next_multiple_of(page), types, None)?;
        scope.owned.shared_memory.push(memory);
        for (&i, at) in made.iter().zip(offsets) {
            placed(scope.owned.images[i].image, memory, at)?;
        }
        return Ok(());
    }
    for (&i, r) in made.iter().zip(needs) {
        let image = scope.owned.images[i].image;
        let memory = allocate(r.size, r.memory_type_bits, (settings.memory == Memory::Dedicated).then_some(image))?;
        scope.owned.images[i].memory = memory;
        placed(image, memory, 0)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_setting_but_the_first_two_and_the_last_changes_one_thing() {
        let changes = |s: Settings| {
            usize::from(s.views != GAME.views)
                + usize::from(s.extended_usage != GAME.extended_usage)
                + usize::from(s.storage_everywhere != GAME.storage_everywhere)
                + usize::from(s.optimal_layouts != GAME.optimal_layouts)
                + usize::from(s.clear_by_load_op != GAME.clear_by_load_op)
                + usize::from(s.memory != GAME.memory)
        };
        let counts: Vec<usize> = SETTINGS.iter().map(|&s| changes(s)).collect();
        assert_eq!(counts, [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4]);
    }

    #[test]
    fn a_fixed_format_is_the_format_its_view_reads() {
        for target in Target::EVERY {
            let (format, flags, _, list) = image_plan(SETTINGS[5], target);
            assert_eq!(format, target.formats().1);
            assert!(!flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) && list.is_empty());
        }
    }
}
