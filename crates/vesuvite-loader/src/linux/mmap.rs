use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, RwLock, Weak};

use anyhow::{Context, Result, anyhow, bail};
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_pe::{ImageInfo, ImportSymbol, RelocKind, layout};

use crate::thunks::{ImportSite, UnimplementedPolicy};

const PAGE_SIZE: usize = 4096;
const GRANULE: usize = 0x1_0000;
const FALLBACK_LOW: usize = 0x1_0000_0000;
const FALLBACK_HIGH: usize = 0x00FF_0000_0000;
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const SCN_MEM_READ: u32 = 0x4000_0000;
const SCN_MEM_WRITE: u32 = 0x8000_0000;
const LOAD_CONFIG_SECURITY_COOKIE: usize = 0x58;
const LOAD_CONFIG_MIN_COOKIE_SIZE: u32 = 0x60;
const MSVC_DEFAULT_SECURITY_COOKIE: u64 = 0x0000_2B99_2DDFA232;
const THUNK_SIZE: usize = 32;

#[derive(Clone)]
enum ImageVisibility {
    AlwaysVisible,
    PendingStage,
    Registry(Weak<crate::ModuleRegistry>),
}

struct MappedImage {
    base: usize,
    size: usize,
    name: String,
    info: ImageInfo,
    visibility: ImageVisibility,
}

static LOADED_IMAGES: LazyLock<RwLock<Vec<MappedImage>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));
static MAIN_EXE_BASE: AtomicUsize = AtomicUsize::new(0);
static EXTERNAL_VMA_QUERY: AtomicUsize = AtomicUsize::new(0);
static IMAGE_MAPPED_OBSERVER: AtomicUsize = AtomicUsize::new(0);
static IMAGE_UNMAPPED_OBSERVER: AtomicUsize = AtomicUsize::new(0);
static IMAGE_REPROTECT_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "loader", "image_reprotect_failed")
        .what("image page mprotect/munmap failures");

fn note_reprotect_failure(op: &str, addr: usize, error: &std::io::Error) {
    if should_warn_pow2(IMAGE_REPROTECT_FAILED.hit()) {
        tracing::warn!(
            op,
            addr = format_args!("{addr:#x}"),
            %error,
            "image page protection restore failed"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageRun {
    pub offset: usize,
    pub len: usize,
    pub prot: libc::c_int,
}

pub type ImageMappedFn = fn(base: usize, len: usize, runs: &[ImageRun]);
pub type ImageUnmappedFn = fn(base: usize, len: usize);

pub fn set_image_observer(mapped: ImageMappedFn, unmapped: ImageUnmappedFn) {
    IMAGE_MAPPED_OBSERVER.store(mapped as usize, Ordering::Release);
    IMAGE_UNMAPPED_OBSERVER.store(unmapped as usize, Ordering::Release);
}

fn image_mapped_observer() -> Option<ImageMappedFn> {
    match IMAGE_MAPPED_OBSERVER.load(Ordering::Acquire) {
        0 => None,
        f => Some(unsafe { std::mem::transmute::<usize, ImageMappedFn>(f) }),
    }
}

fn image_unmapped_observer() -> Option<ImageUnmappedFn> {
    match IMAGE_UNMAPPED_OBSERVER.load(Ordering::Acquire) {
        0 => None,
        f => Some(unsafe { std::mem::transmute::<usize, ImageUnmappedFn>(f) }),
    }
}

struct MmapGuard {
    base: usize,
    len: usize,
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.base as *mut c_void, self.len);
        }
    }
}

pub fn map_pe_image(bytes: &[u8], info: &ImageInfo, name: &str) -> Result<usize> {
    map_pe_image_with_visibility(bytes, info, name, ImageVisibility::AlwaysVisible)
}

pub(crate) fn map_pe_image_staged(bytes: &[u8], info: &ImageInfo, name: &str) -> Result<usize> {
    map_pe_image_with_visibility(bytes, info, name, ImageVisibility::PendingStage)
}

pub(crate) fn set_image_registry(base: usize, registry: Weak<crate::ModuleRegistry>) {
    let mut images = LOADED_IMAGES.write().unwrap_or_else(|e| e.into_inner());
    if let Some(img) = images.iter_mut().find(|img| img.base == base) {
        img.visibility = ImageVisibility::Registry(registry);
    }
}

fn map_pe_image_with_visibility(
    bytes: &[u8],
    info: &ImageInfo,
    name: &str,
    visibility: ImageVisibility,
) -> Result<usize> {
    let aligned_size = (info.size_of_image as usize).next_multiple_of(PAGE_SIZE);
    if aligned_size == 0 {
        bail!("PE image {name} has zero SizeOfImage");
    }

    let base = reserve_image_space(
        info.image_base as usize,
        aligned_size,
        info.has_relocations,
        name,
    )?;
    let guard = MmapGuard {
        base,
        len: aligned_size,
    };

    if unsafe {
        libc::mprotect(
            base as *mut c_void,
            aligned_size,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    } != 0
    {
        bail!(
            "mprotect(RW) for {name} failed: {}",
            std::io::Error::last_os_error()
        );
    }

    let size_of_headers = info.layout.size_of_headers as usize;
    let headers = bytes
        .get(..size_of_headers)
        .filter(|_| size_of_headers <= aligned_size)
        .ok_or_else(|| anyhow!("{name}: SizeOfHeaders {size_of_headers:#x} is outside the file"))?;
    unsafe {
        std::ptr::copy_nonoverlapping(headers.as_ptr(), base as *mut u8, headers.len());
    }

    for section in &info.sections {
        let extent = match section.virtual_size {
            0 => section.file_size,
            vs => vs,
        } as usize;
        let copy_len = (section.file_size as usize).min(extent);
        if copy_len == 0 {
            continue;
        }
        let rva = section.rva as usize;
        let file_off = section.file_offset as usize;
        let raw = file_off
            .checked_add(copy_len)
            .and_then(|end| bytes.get(file_off..end))
            .filter(|_| rva.checked_add(copy_len).is_some_and(|end| end <= aligned_size))
            .ok_or_else(|| {
                anyhow!(
                    "{name}: section {} ({file_off:#x}+{copy_len:#x} -> {rva:#x}) is outside the file or image",
                    section.name
                )
            })?;
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), (base + rva) as *mut u8, copy_len);
        }
    }

    let delta = (base as i64).wrapping_sub(info.image_base as i64);
    if delta != 0 {
        apply_relocations(bytes, info, base, delta)
            .with_context(|| format!("relocating {name}"))?;
    }

    init_security_cookie(bytes, base, aligned_size);

    let runs = apply_section_protections(base, aligned_size, size_of_headers, info)?;

    {
        let mut images = LOADED_IMAGES.write().unwrap_or_else(|e| e.into_inner());
        let pos = images.partition_point(|img| img.base < base);
        images.insert(
            pos,
            MappedImage {
                base,
                size: aligned_size,
                name: name.to_owned(),
                info: info.clone(),
                visibility,
            },
        );
    }

    if let Some(mapped) = image_mapped_observer() {
        mapped(base, aligned_size, &runs);
    }

    if let Some((pdata_rva, pdata_size)) = read_data_dir(bytes, layout::dir::EXCEPTION) {
        super::seh::register_image(base, aligned_size, pdata_rva, pdata_size, name.to_owned());
    }

    if info.tls.is_some() {
        super::teb::register_static_tls(base, info);
    }

    if !info.is_dll() {
        MAIN_EXE_BASE.store(base, Ordering::Release);
        super::teb::set_peb_image_base(base);
    }

    std::mem::forget(guard);
    Ok(base)
}

pub fn unmap_pe_image(base: usize, size: usize) {
    {
        let mut images = LOADED_IMAGES.write().unwrap_or_else(|e| e.into_inner());
        images.retain(|img| img.base != base);
    }
    super::seh::unregister_image(base);
    super::teb::unregister_static_tls(base);
    let aligned = size.next_multiple_of(PAGE_SIZE);
    if aligned > 0 {
        if unsafe { libc::munmap(base as *mut c_void, aligned) } != 0 {
            note_reprotect_failure("munmap", base, &std::io::Error::last_os_error());
            return;
        }
        if let Some(unmapped) = image_unmapped_observer() {
            unmapped(base, aligned);
        }
    }
}

pub fn section_prot_for_rva(info: &ImageInfo, rva: u32) -> libc::c_int {
    for s in &info.sections {
        let len = if s.virtual_size != 0 {
            s.virtual_size
        } else {
            s.file_size
        };
        if rva >= s.rva && rva < s.rva.saturating_add(len) {
            return section_prot_from_chars(s.characteristics);
        }
    }
    libc::PROT_READ
}

pub fn write_image_slots(base: usize, info: &ImageInfo, slots: &[(u32, usize)]) -> Result<()> {
    let image_len = (info.size_of_image as usize).next_multiple_of(PAGE_SIZE);
    for &(rva, address) in slots {
        let end = (rva as usize).checked_add(8);
        if !end.is_some_and(|e| e <= image_len) {
            bail!("IAT slot {rva:#x} is outside the image");
        }
        let addr = base + rva as usize;
        let page = addr & !(PAGE_SIZE - 1);
        let span = (addr + 8).next_multiple_of(PAGE_SIZE) - page;
        let restore = section_prot_for_rva(info, rva);
        if unsafe {
            libc::mprotect(
                page as *mut c_void,
                span,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        } != 0
        {
            bail!(
                "mprotect(IAT slot {rva:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        unsafe {
            (addr as *mut u64).write_volatile(address as u64);
        }
        if unsafe { libc::mprotect(page as *mut c_void, span, restore) } != 0 {
            let error = std::io::Error::last_os_error();
            note_reprotect_failure("mprotect", page, &error);
            bail!("restoring protection of IAT slot {rva:#x} failed: {error}");
        }
    }
    Ok(())
}

pub fn write_image_pointer(
    base: usize,
    info: &ImageInfo,
    rva: u32,
    value: usize,
) -> std::result::Result<(), super::SlotError> {
    if !rva
        .checked_add(8)
        .is_some_and(|end| end <= info.size_of_image)
    {
        return Err(super::SlotError::OutsideImage { rva });
    }
    if !rva.is_multiple_of(8) {
        return Err(super::SlotError::Misaligned { rva });
    }
    if in_code(info, rva, 8) != Some(false) {
        return Err(super::SlotError::NotData { rva });
    }
    let addr = base + rva as usize;
    let page = addr & !(PAGE_SIZE - 1);
    let restore = section_prot_for_rva(info, rva);
    if unsafe {
        libc::mprotect(
            page as *mut c_void,
            PAGE_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    } != 0
    {
        return Err(super::SlotError::Unwritable {
            rva,
            error: std::io::Error::last_os_error(),
        });
    }
    unsafe {
        (addr as *mut usize).write_volatile(value);
    }
    if unsafe { libc::mprotect(page as *mut c_void, PAGE_SIZE, restore) } != 0 {
        let error = std::io::Error::last_os_error();
        note_reprotect_failure("mprotect", page, &error);
        return Err(super::SlotError::Unwritable { rva, error });
    }
    Ok(())
}

fn visibility_allows_current_thread(
    base: usize,
    visibility: &ImageVisibility,
    batch_bases: &[usize],
) -> bool {
    if batch_bases.contains(&base) {
        return true;
    }
    match visibility {
        ImageVisibility::AlwaysVisible => {
            !crate::global_registry().is_hidden_from_current_thread(base)
        }
        ImageVisibility::PendingStage => false,
        ImageVisibility::Registry(weak) => weak
            .upgrade()
            .is_some_and(|reg| reg.is_visible_to_current_thread(base)),
    }
}

fn is_base_visible_to_current_thread(base: usize, batch_bases: &[usize]) -> bool {
    if batch_bases.contains(&base) {
        return true;
    }
    let visibility = {
        let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
        images
            .iter()
            .find(|img| img.base == base)
            .map(|img| img.visibility.clone())
    };
    match visibility {
        Some(vis) => visibility_allows_current_thread(base, &vis, batch_bases),
        None => !crate::global_registry().is_hidden_from_current_thread(base),
    }
}

fn find_visible_image_by_name(name: &str, batch_bases: &[usize]) -> Option<(usize, ImageInfo)> {
    let with_dll = format!("{name}.dll");
    let candidates: Vec<(bool, usize, ImageInfo, ImageVisibility)> = {
        let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
        images
            .iter()
            .filter_map(|img| {
                if img.name.eq_ignore_ascii_case(name) {
                    Some((true, img.base, img.info.clone(), img.visibility.clone()))
                } else if img.name.eq_ignore_ascii_case(&with_dll) {
                    Some((false, img.base, img.info.clone(), img.visibility.clone()))
                } else {
                    None
                }
            })
            .collect()
    };
    if let Some((_, base, info, _)) = candidates.iter().find(|(exact, base, _, vis)| {
        *exact && visibility_allows_current_thread(*base, vis, batch_bases)
    }) {
        return Some((*base, info.clone()));
    }
    candidates
        .into_iter()
        .find(|(exact, base, _, vis)| {
            !*exact && visibility_allows_current_thread(*base, vis, batch_bases)
        })
        .map(|(_, base, info, _)| (base, info))
}

pub fn lookup_export(base: usize, info: &ImageInfo, symbol: &ImportSymbol) -> Option<usize> {
    lookup_export_depth(base, info, symbol, &[], 8)
}

pub fn lookup_export_in_batch(
    base: usize,
    info: &ImageInfo,
    symbol: &ImportSymbol,
    batch_bases: &[usize],
) -> Option<usize> {
    lookup_export_depth(base, info, symbol, batch_bases, 8)
}

pub fn find_loaded_image_by_name(name: &str) -> Option<(usize, ImageInfo)> {
    find_visible_image_by_name(name, &[])
}

pub fn find_loaded_image_containing(addr: usize) -> Option<(usize, usize, String)> {
    let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = images.partition_point(|img| img.base <= addr);
    if idx == 0 {
        return None;
    }
    let img = &images[idx - 1];
    (addr < img.base + img.size).then(|| (img.base, img.size, img.name.clone()))
}

pub fn main_exe_base() -> usize {
    MAIN_EXE_BASE.load(Ordering::Acquire)
}

pub fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let alloc_len = len.max(PAGE_SIZE).next_multiple_of(PAGE_SIZE);
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(alloc_len.next_multiple_of(GRANULE) + k * GRANULE),
            above.checked_add(k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            if hint < GRANULE {
                continue;
            }
            let p = unsafe {
                libc::mmap(
                    hint as *mut c_void,
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED && p as usize == hint {
                return Ok(p.cast());
            }
            if p != libc::MAP_FAILED {
                unsafe {
                    libc::munmap(p, alloc_len);
                }
            }
        }
    }
    bail!("no free page near the image")
}

pub fn set_external_vma_query(f: fn(usize) -> Option<(usize, usize, u32, u32)>) {
    EXTERNAL_VMA_QUERY.store(f as usize, Ordering::Release);
}

pub fn query_vma(addr: usize) -> Option<(usize, usize, u32, u32)> {
    let ext = EXTERNAL_VMA_QUERY.load(Ordering::Acquire);
    if ext != 0 {
        let query: fn(usize) -> Option<(usize, usize, u32, u32)> =
            unsafe { std::mem::transmute(ext) };
        if let Some(found) = query(addr) {
            return Some(found);
        }
    }
    let images = LOADED_IMAGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = images.partition_point(|img| img.base <= addr);
    if idx == 0 {
        return None;
    }
    let img = &images[idx - 1];
    if addr >= img.base + img.size {
        return None;
    }
    let rva = (addr - img.base) as u32;
    let win32_prot = posix_to_win32_prot(section_prot_for_rva(&img.info, rva));
    Some((img.base, img.size, 0x1000, win32_prot))
}

pub struct LinuxThunkBlock {
    base: *mut u8,
    len: usize,
    used: usize,
    sites: Vec<*mut ImportSite>,
}

pub struct SealedStubs {
    base: *mut u8,
    len: usize,
    sites: Vec<*mut ImportSite>,
}

unsafe impl Send for SealedStubs {}
unsafe impl Sync for SealedStubs {}

impl SealedStubs {
    pub fn base(&self) -> usize {
        self.base as usize
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn site_count(&self) -> usize {
        self.sites.len()
    }

    pub fn commit(mut self) {
        let _ = std::mem::take(&mut self.sites);
        std::mem::forget(self);
    }
}

impl Drop for SealedStubs {
    fn drop(&mut self) {
        if !self.base.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.base.cast(), self.len);
            }
        }
        for site in self.sites.drain(..) {
            unsafe { drop(Box::from_raw(site)) };
        }
    }
}

impl LinuxThunkBlock {
    pub fn new(count: usize) -> Result<Self> {
        let len = (count.max(1) * THUNK_SIZE).next_multiple_of(PAGE_SIZE);
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            bail!(
                "mmap for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(Self {
            base: base.cast(),
            len,
            used: 0,
            sites: Vec::with_capacity(count),
        })
    }

    pub fn emit(&mut self, site: ImportSite) -> Result<usize> {
        if self.used + THUNK_SIZE > self.len {
            bail!("import stub block is full");
        }
        let raw = Box::into_raw(Box::new(site));
        let mut code = [0xCC_u8; THUNK_SIZE];
        code[0..2].copy_from_slice(&[0x48, 0xB9]);
        code[2..10].copy_from_slice(&(raw as u64).to_le_bytes());
        code[10..12].copy_from_slice(&[0x48, 0xB8]);
        let handler = unimplemented_import_linux as extern "win64" fn(*const ImportSite) -> u64;
        code[12..20].copy_from_slice(&(handler as *const () as u64).to_le_bytes());
        code[20..22].copy_from_slice(&[0xFF, 0xE0]);
        let at = unsafe {
            let at = self.base.add(self.used);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, THUNK_SIZE);
            at
        };
        self.sites.push(raw);
        self.used += THUNK_SIZE;
        Ok(at as usize)
    }

    pub fn seal(mut self) -> Result<SealedStubs> {
        let rc = unsafe {
            libc::mprotect(
                self.base.cast(),
                self.len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if rc != 0 {
            bail!(
                "mprotect for import stubs failed: {}",
                std::io::Error::last_os_error()
            );
        }
        let base = std::mem::replace(&mut self.base, std::ptr::null_mut());
        let len = std::mem::replace(&mut self.len, 0);
        let sites = std::mem::take(&mut self.sites);
        Ok(SealedStubs { base, len, sites })
    }
}

impl Drop for LinuxThunkBlock {
    fn drop(&mut self) {
        if !self.base.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.base.cast(), self.len);
            }
        }
        for site in self.sites.drain(..) {
            unsafe { drop(Box::from_raw(site)) };
        }
    }
}

extern "win64" fn unimplemented_import_linux(site: *const ImportSite) -> u64 {
    let site = unsafe { &*site };
    let previous = site.calls.fetch_add(1, Ordering::Relaxed);
    match site.policy {
        UnimplementedPolicy::ReturnZero => {
            if previous == 0 {
                tracing::warn!(
                    dll = %site.dll,
                    symbol = %site.symbol,
                    "unimplemented import: called, returning 0"
                );
            }
            0
        }
        UnimplementedPolicy::Trap => {
            tracing::error!(
                dll = %site.dll,
                symbol = %site.symbol,
                "unimplemented import: called"
            );
            let text = format!(
                "vesuvite: unimplemented import {}!{} called",
                site.dll, site.symbol
            );
            crate::log_crash(&text);
            std::process::abort();
        }
    }
}

fn try_reserve_fixed(addr: usize, len: usize) -> Option<usize> {
    let p = unsafe {
        libc::mmap(
            addr as *mut c_void,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    if p as usize == addr {
        Some(addr)
    } else {
        unsafe {
            libc::munmap(p, len);
        }
        None
    }
}

fn reserve_image_space(
    preferred: usize,
    aligned_size: usize,
    has_relocations: bool,
    name: &str,
) -> Result<usize> {
    if preferred != 0
        && let Some(base) = try_reserve_fixed(preferred, aligned_size)
    {
        return Ok(base);
    }
    if !has_relocations {
        bail!("preferred base {preferred:#x} unavailable for {name} and image has no relocations");
    }

    let max_start = FALLBACK_HIGH.saturating_sub(aligned_size) & !(GRANULE - 1);
    if max_start >= FALLBACK_LOW {
        let anchor = preferred.clamp(FALLBACK_LOW, max_start) & !(GRANULE - 1);
        let mut step = 1usize;
        loop {
            let delta = step.saturating_mul(GRANULE);
            let up = anchor.checked_add(delta).filter(|&a| a <= max_start);
            let down = anchor.checked_sub(delta).filter(|&a| a >= FALLBACK_LOW);
            if up.is_none() && down.is_none() {
                break;
            }
            if let Some(cand) = up
                && let Some(base) = try_reserve_fixed(cand, aligned_size)
            {
                return Ok(base);
            }
            if let Some(cand) = down
                && let Some(base) = try_reserve_fixed(cand, aligned_size)
            {
                return Ok(base);
            }
            step += 1;
        }
    }

    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            aligned_size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        bail!(
            "mmap({name}, {aligned_size:#x}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(p as usize)
}

fn read_data_dir(bytes: &[u8], index: usize) -> Option<(u32, u32)> {
    let off = layout::data_directory_offset(bytes, index)?;
    let rva = layout::read_u32(bytes, off)?;
    let size = layout::read_u32(bytes, off + 4)?;
    (rva != 0 && size != 0).then_some((rva, size))
}

fn apply_relocations(bytes: &[u8], info: &ImageInfo, base: usize, delta: i64) -> Result<()> {
    for reloc in info.base_relocations(bytes)? {
        let at = base + reloc.rva as usize;
        unsafe {
            match reloc.kind {
                RelocKind::High => {
                    let ptr = at as *mut u16;
                    ptr.write_unaligned(
                        ptr.read_unaligned()
                            .wrapping_add(((delta as u64) >> 16) as u16),
                    );
                }
                RelocKind::Low => {
                    let ptr = at as *mut u16;
                    ptr.write_unaligned(ptr.read_unaligned().wrapping_add(delta as u16));
                }
                RelocKind::HighLow => {
                    let ptr = at as *mut u32;
                    ptr.write_unaligned(ptr.read_unaligned().wrapping_add(delta as u32));
                }
                RelocKind::Dir64 => {
                    let ptr = at as *mut u64;
                    ptr.write_unaligned(ptr.read_unaligned().wrapping_add(delta as u64));
                }
            }
        }
    }
    Ok(())
}

fn init_security_cookie(bytes: &[u8], base: usize, aligned_size: usize) {
    let Some((lc_rva, lc_size)) = read_data_dir(bytes, layout::dir::LOAD_CONFIG) else {
        return;
    };
    let lc_off = lc_rva as usize;
    if lc_size < LOAD_CONFIG_MIN_COOKIE_SIZE
        || lc_off + (LOAD_CONFIG_MIN_COOKIE_SIZE as usize) > aligned_size
    {
        return;
    }
    let struct_size = unsafe { ((base + lc_off) as *const u32).read_unaligned() };
    if struct_size < LOAD_CONFIG_MIN_COOKIE_SIZE {
        return;
    }
    let cookie_va =
        unsafe { ((base + lc_off + LOAD_CONFIG_SECURITY_COOKIE) as *const u64).read_unaligned() }
            as usize;
    if cookie_va < base
        || cookie_va
            .checked_add(8)
            .is_none_or(|e| e > base + aligned_size)
    {
        return;
    }
    let slot = cookie_va as *mut u64;
    let current = unsafe { slot.read_unaligned() };
    if current != MSVC_DEFAULT_SECURITY_COOKIE {
        return;
    }
    let mut buf = [0u8; 8];
    let got = unsafe { libc::getrandom(buf.as_mut_ptr().cast(), buf.len(), 0) };
    let mut cookie = if got == 8 {
        u64::from_le_bytes(buf)
    } else {
        (base as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    };
    // MSVC /GS requires the top 16 bits of the 64-bit security cookie to be zero.
    cookie &= 0x0000_FFFF_FFFF_FFFF;
    if cookie == 0 || cookie == MSVC_DEFAULT_SECURITY_COOKIE {
        cookie = MSVC_DEFAULT_SECURITY_COOKIE + 1;
    }
    unsafe {
        slot.write_unaligned(cookie);
    }
}

fn apply_section_protections(
    base: usize,
    aligned_size: usize,
    size_of_headers: usize,
    info: &ImageInfo,
) -> Result<Vec<ImageRun>> {
    let num_pages = aligned_size / PAGE_SIZE;
    let mut page_prots = vec![0 as libc::c_int; num_pages];

    let header_pages = size_of_headers
        .next_multiple_of(PAGE_SIZE)
        .min(aligned_size)
        / PAGE_SIZE;
    for prot in &mut page_prots[..header_pages] {
        *prot |= libc::PROT_READ;
    }

    for section in &info.sections {
        let len = if section.virtual_size != 0 {
            section.virtual_size
        } else {
            section.file_size
        } as usize;
        if len == 0 {
            continue;
        }
        let start_page = (section.rva as usize) / PAGE_SIZE;
        let end_page = (section.rva as usize)
            .saturating_add(len)
            .next_multiple_of(PAGE_SIZE)
            / PAGE_SIZE;
        let end_page = end_page.min(num_pages);
        if start_page >= end_page {
            continue;
        }
        let prot = section_prot_from_chars(section.characteristics);
        for p in &mut page_prots[start_page..end_page] {
            *p |= prot;
        }
    }

    let mut runs = Vec::new();
    let mut start = 0;
    while start < num_pages {
        let prot = page_prots[start];
        let mut end = start + 1;
        while end < num_pages && page_prots[end] == prot {
            end += 1;
        }
        let addr = base + start * PAGE_SIZE;
        let len = (end - start) * PAGE_SIZE;
        if unsafe { libc::mprotect(addr as *mut c_void, len, prot) } != 0 {
            bail!(
                "mprotect({addr:#x}, {len:#x}, {prot:#x}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        runs.push(ImageRun {
            offset: start * PAGE_SIZE,
            len,
            prot,
        });
        start = end;
    }
    Ok(runs)
}

fn section_prot_from_chars(characteristics: u32) -> libc::c_int {
    let mut prot = 0;
    if characteristics & SCN_MEM_READ != 0 {
        prot |= libc::PROT_READ;
    }
    if characteristics & SCN_MEM_WRITE != 0 {
        prot |= libc::PROT_WRITE;
    }
    if characteristics & SCN_MEM_EXECUTE != 0 {
        prot |= libc::PROT_EXEC;
    }
    if prot == 0 { libc::PROT_READ } else { prot }
}

fn posix_to_win32_prot(prot: libc::c_int) -> u32 {
    let r = prot & libc::PROT_READ != 0;
    let w = prot & libc::PROT_WRITE != 0;
    let x = prot & libc::PROT_EXEC != 0;
    match (x, w, r) {
        (true, true, _) => 0x40,
        (true, false, true) => 0x20,
        (true, false, false) => 0x10,
        (false, true, _) => 0x04,
        (false, false, true) => 0x02,
        (false, false, false) => 0x01,
    }
}

fn in_code(info: &ImageInfo, rva: u32, len: u32) -> Option<bool> {
    let end = rva.checked_add(len)?;
    info.sections
        .iter()
        .find(|section| {
            let section_end = section.rva.checked_add(section.virtual_size);
            rva >= section.rva && section_end.is_some_and(|section_end| end <= section_end)
        })
        .map(|section| section.characteristics & SCN_MEM_EXECUTE != 0)
}

fn lookup_export_depth(
    base: usize,
    info: &ImageInfo,
    symbol: &ImportSymbol,
    batch_bases: &[usize],
    depth: usize,
) -> Option<usize> {
    if depth == 0 || !is_base_visible_to_current_thread(base, batch_bases) {
        return None;
    }
    let export = match symbol {
        ImportSymbol::Name { name, .. } => info
            .exports
            .iter()
            .find(|e| e.name.as_deref() == Some(name.as_str())),
        ImportSymbol::Ordinal(ord) => info.exports.iter().find(|e| e.ordinal == *ord),
    }?;
    if let Some(rva) = export.rva {
        return Some(base + rva as usize);
    }
    let forward = export.forward.as_deref()?;
    let (dll, target) = forward.split_once('.')?;
    let (fwd_base, fwd_info) = find_visible_image_by_name(dll, batch_bases)?;
    let fwd_sym = if let Some(ord) = target.strip_prefix('#') {
        ImportSymbol::Ordinal(ord.parse::<u16>().ok()?)
    } else {
        ImportSymbol::Name {
            hint: 0,
            name: target.to_owned(),
        }
    };
    lookup_export_depth(fwd_base, &fwd_info, &fwd_sym, batch_bases, depth - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::tests::{
        DATA_RAW, IMAGE_BASE, SIZE_OF_IMAGE, TLS_CALLBACKS_RVA, reloc_block, synthetic_pe,
    };

    #[test]
    fn map_rejects_truncated_section() {
        let bytes = synthetic_pe(&reloc_block(0x2000, &[0xA100, 0]), false);
        let info = ImageInfo::parse(&bytes).expect("valid image parses");
        let len = SIZE_OF_IMAGE as usize;
        let blocker = try_reserve_fixed(IMAGE_BASE as usize, len);
        let base = map_pe_image(&bytes, &info, "l7-full.dll").expect("full image maps");
        assert_ne!(
            base, IMAGE_BASE as usize,
            "the preferred base is taken, so it relocates"
        );
        let slot = unsafe { ((base + TLS_CALLBACKS_RVA as usize) as *const u64).read_unaligned() };
        assert_eq!(slot, base as u64 + 0x1000);
        unmap_pe_image(base, len);
        if let Some(at) = blocker {
            assert_eq!(unsafe { libc::munmap(at as *mut c_void, len) }, 0);
        }

        let truncated = &bytes[..DATA_RAW + 0x100];
        assert!(
            ImageInfo::parse(truncated).is_err(),
            "parse must reject the truncated file"
        );
        let err = map_pe_image(truncated, &info, "l7-truncated.dll").expect_err("must not map");
        assert!(err.to_string().contains("section .data"), "{err:#}");
    }
}
