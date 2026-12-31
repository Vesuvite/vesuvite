//! Executable mappings of this process and the ELF images behind them.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use object::read::ReadCache;

use super::own_memory;
use super::symbols::ElfImage;

const DELETED: &str = " (deleted)";
const VDSO: &str = "[vdso]";
const RUNNING_EXE: &str = "/proc/self/exe";

/// One executable line of `/proc/self/maps`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Mapping {
    pub start: u64,
    end: u64,
    file_offset: u64,
    device: (u32, u32),
    inode: u64,
    pub path: Arc<str>,
}

impl Mapping {
    pub(super) fn is_image(&self) -> bool {
        self.path.starts_with('/') || &*self.path == VDSO
    }

    pub(super) fn file_offset_of(&self, address: u64) -> u64 {
        address - self.start + self.file_offset
    }
}

/// The executable mappings, sorted by address.
#[derive(Default)]
pub(super) struct AddressSpace {
    mappings: Vec<Mapping>,
}

impl AddressSpace {
    pub(super) fn read() -> io::Result<Self> {
        let text = std::fs::read("/proc/self/maps")?;
        Ok(Self {
            mappings: parse_maps(&String::from_utf8_lossy(&text)),
        })
    }

    pub(super) fn find(&self, address: u64) -> Option<&Mapping> {
        let after = self.mappings.partition_point(|m| m.start <= address);
        let mapping = &self.mappings[after.checked_sub(1)?];
        (address < mapping.end).then_some(mapping)
    }
}

fn parse_maps(text: &str) -> Vec<Mapping> {
    text.lines().filter_map(parse_mapping).collect()
}

/// `None` for a mapping that cannot be executed.
fn parse_mapping(line: &str) -> Option<Mapping> {
    let mut rest = line;
    let mut field = || {
        let (field, tail) = rest.split_once(' ').unwrap_or((rest, ""));
        rest = tail;
        field
    };
    let (range, permissions, offset, device, inode) = (field(), field(), field(), field(), field());
    if permissions.as_bytes().get(2) != Some(&b'x') {
        return None;
    }
    let (start, end) = range.split_once('-')?;
    let (major, minor) = device.split_once(':')?;
    Some(Mapping {
        start: u64::from_str_radix(start, 16).ok()?,
        end: u64::from_str_radix(end, 16).ok()?,
        file_offset: u64::from_str_radix(offset, 16).ok()?,
        device: (
            u32::from_str_radix(major, 16).ok()?,
            u32::from_str_radix(minor, 16).ok()?,
        ),
        inode: inode.parse().ok()?,
        path: rest.trim_start().into(),
    })
}

/// A mapped file (or the vDSO) and its functions, if it could be parsed.
pub(super) struct Module {
    pub name: Arc<str>,
    pub image: Option<ElfImage>,
}

/// Every module seen so far; each is opened and parsed once.
#[derive(Default)]
pub(super) struct Modules {
    loaded: HashMap<((u32, u32), u64, Arc<str>), Module>,
}

impl Modules {
    pub(super) fn of(&mut self, mapping: &Mapping) -> &Module {
        self.loaded
            .entry((mapping.device, mapping.inode, mapping.path.clone()))
            .or_insert_with(|| load(mapping))
    }
}

fn load(mapping: &Mapping) -> Module {
    let path = mapping.path.strip_suffix(DELETED).unwrap_or(&mapping.path);
    let name: Arc<str> = path.rsplit('/').next().unwrap_or(path).into();
    let image = read_image(mapping, path);
    match &image {
        Err(error) => {
            tracing::warn!(module = %mapping.path, %error, "module has no readable symbols; its CPU samples are named by page");
        }
        Ok(image) => {
            tracing::debug!(module = %mapping.path, retained_bytes = image.retained_bytes(), "module symbols loaded");
            if let Some(gap) = &image.gap {
                tracing::warn!(module = %mapping.path, gap, "module has incomplete symbols; its CPU samples are only partly named");
            }
        }
    }
    Module {
        name,
        image: image.ok(),
    }
}

fn read_image(mapping: &Mapping, path: &str) -> Result<ElfImage, String> {
    if path == VDSO {
        let mut bytes = vec![0; (mapping.end - mapping.start) as usize];
        own_memory::read(mapping.start as usize, &mut bytes).map_err(|e| e.to_string())?;
        return ElfImage::parse(&*bytes);
    }
    let file = open_mapped(mapping, path)?;
    read_unchanged(&file, |file| ElfImage::parse(&ReadCache::new(file)))
}

/// Opens the file behind `mapping`, or fails if the path now names something else.
fn open_mapped(mapping: &Mapping, path: &str) -> Result<File, String> {
    let mut refusal = "it is not a regular file".to_owned();
    // A rebuilt binary has a new inode; `/proc/self/exe` still opens the one that is running.
    for path in [path, RUNNING_EXE] {
        // Opening a device can have side effects, so its type is checked first.
        if !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
            continue;
        }
        match File::open(path) {
            Ok(file) if is_mapped_file(mapping, &file).map_err(|e| e.to_string())? => {
                return Ok(file);
            }
            Ok(_) => refusal = "the file was replaced on disk".into(),
            Err(error) => refusal = error.to_string(),
        }
    }
    Err(refusal)
}

fn is_mapped_file(mapping: &Mapping, file: &File) -> io::Result<bool> {
    let metadata = file.metadata()?;
    if metadata.ino() != mapping.inode {
        return Ok(false);
    }
    let device = (libc::major(metadata.dev()), libc::minor(metadata.dev()));
    Ok(device == mapping.device || mount_device(file)? == Some(mapping.device))
}

/// The device of the file's mount, which is what maps shows on btrfs, unlike `st_dev`.
fn mount_device(file: &File) -> io::Result<Option<(u32, u32)>> {
    let info = std::fs::read_to_string(format!("/proc/self/fdinfo/{}", file.as_raw_fd()))?;
    let mount = info.lines().find_map(|line| line.strip_prefix("mnt_id:"));
    let mounts = std::fs::read_to_string("/proc/self/mountinfo")?;
    Ok(mounts.lines().find_map(|line| {
        let mut fields = line.split(' ');
        if fields.next() != mount.map(str::trim) {
            return None;
        }
        let (major, minor) = fields.nth(1)?.split_once(':')?;
        Some((major.parse().ok()?, minor.parse().ok()?))
    }))
}

/// Runs `read` and discards its result if the file was written to in the meantime.
fn read_unchanged<T>(
    file: &File,
    read: impl FnOnce(&File) -> Result<T, String>,
) -> Result<T, String> {
    let stamp = || {
        let metadata = file.metadata().map_err(|e| e.to_string())?;
        Ok::<_, String>((metadata.len(), metadata.mtime(), metadata.mtime_nsec()))
    };
    let before = stamp()?;
    let result = read(file);
    if stamp()? != before {
        return Err("the file changed while it was read".into());
    }
    result
}

/// How many shared objects were ever loaded and unloaded; a change means addresses were remapped.
pub(super) fn loader_counts() -> (u64, u64) {
    unsafe extern "C" fn first(
        info: *mut libc::dl_phdr_info,
        _size: usize,
        counts: *mut c_void,
    ) -> c_int {
        // SAFETY: glibc passes a valid record, and `counts` is the tuple below.
        unsafe { *counts.cast::<(u64, u64)>() = ((*info).dlpi_adds, (*info).dlpi_subs) };
        1
    }
    let mut counts = (0u64, 0u64);
    // SAFETY: the callback only writes the tuple, which outlives the call.
    unsafe { libc::dl_iterate_phdr(Some(first), (&raw mut counts).cast()) };
    counts
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn only_executable_lines_are_kept_and_paths_keep_their_spaces() {
        let space = AddressSpace {
            mappings: parse_maps(
                "1000-3000 r-xp 00004000 00:23 77                         /opt/my game/lib a.so (deleted)\n\
                 3000-4000 rw-p 00006000 00:23 77                         /opt/my game/lib a.so (deleted)\n\
                 5000-6000 rwxp 00000000 00:00 0 \n\
                 7ff0-8ff0 r-xp 00000000 00:00 0                          [vdso]\n",
            ),
        };
        assert_eq!(space.mappings.len(), 3);
        let library = space.find(0x2fff).unwrap();
        assert_eq!(&*library.path, "/opt/my game/lib a.so (deleted)");
        assert_eq!(
            (library.inode, library.file_offset_of(0x2010)),
            (77, 0x5010)
        );
        assert!(library.is_image());
        assert_eq!(space.find(0x3000), None);
        assert_eq!(space.find(0xfff), None);
        assert!(!space.find(0x5000).unwrap().is_image());
        assert!(space.find(0x7ff0).unwrap().is_image());
    }

    /// A private copy of a system library, mapped executable the way the loader would.
    struct MappedCopy {
        path: PathBuf,
        base: *mut c_void,
        len: usize,
    }

    impl MappedCopy {
        fn new(tag: &str) -> Self {
            let library = AddressSpace::read().unwrap();
            let library = library
                .mappings
                .iter()
                .find(|m| m.path.contains("libgcc_s"));
            let library = &library.expect("Rust binaries link libgcc_s").path;
            // Next to the test binary, because a temporary directory can be mounted noexec.
            let path = std::env::current_exe().unwrap();
            let path = path.with_file_name(format!("mapped-{tag}-{}.so", std::process::id()));
            std::fs::copy(&**library, &path).unwrap();
            let file = File::open(&path).unwrap();
            let len = file.metadata().unwrap().len() as usize;
            let (access, flags) = (libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE);
            // SAFETY: a fresh mapping that only this test uses, and never reads or runs.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    access,
                    flags,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(base, libc::MAP_FAILED);
            Self { path, base, len }
        }

        fn mapping(&self) -> Mapping {
            let space = AddressSpace::read().unwrap();
            space.find(self.base as u64).unwrap().clone()
        }

        fn truncate(&self) {
            File::options()
                .write(true)
                .open(&self.path)
                .unwrap()
                .set_len(0)
                .unwrap();
        }
    }

    impl Drop for MappedCopy {
        fn drop(&mut self) {
            // SAFETY: unmaps exactly what `new` mapped.
            unsafe { libc::munmap(self.base, self.len) };
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn names(image: &ElfImage, len: usize) -> Vec<String> {
        let offsets = (0..len as u64).step_by(16);
        offsets
            .filter_map(|offset| image.function_at(offset)?.name)
            .collect()
    }

    #[test]
    fn a_library_truncated_after_loading_keeps_its_names() {
        let copy = MappedCopy::new("truncated-later");
        let mapping = copy.mapping();
        let mut modules = Modules::default();
        let before = names(modules.of(&mapping).image.as_ref().unwrap(), copy.len);
        assert!(before.iter().any(|name| name.starts_with("_Unwind_")));
        copy.truncate();
        let after = names(modules.of(&mapping).image.as_ref().unwrap(), copy.len);
        assert_eq!(before, after);
    }

    #[test]
    fn a_library_truncated_before_loading_has_no_names_and_no_crash() {
        let copy = MappedCopy::new("truncated-first");
        let mapping = copy.mapping();
        copy.truncate();
        assert!(load(&mapping).image.is_none());
        let past_the_end = own_memory::read(copy.base as usize, &mut [0; 8]);
        assert_eq!(past_the_end.unwrap_err().raw_os_error(), Some(libc::EFAULT));
    }

    #[test]
    fn a_library_replaced_on_disk_is_refused() {
        let copy = MappedCopy::new("replaced");
        let mapping = copy.mapping();
        let twin = copy.path.with_extension("new");
        std::fs::copy(&copy.path, &twin).unwrap();
        std::fs::rename(&twin, &copy.path).unwrap();
        let error = read_image(&mapping, copy.path.to_str().unwrap()).unwrap_err();
        assert!(error.contains("replaced"), "{error}");
        let other_device = Mapping {
            device: (0, 0),
            ..Mapping::clone(&AddressSpace::read().unwrap().mappings[0])
        };
        assert!(open_mapped(&other_device, &other_device.path).is_err());
    }

    #[test]
    fn a_file_written_to_while_it_is_read_is_refused() {
        let copy = MappedCopy::new("rewritten");
        let file = File::open(&copy.path).unwrap();
        assert_eq!(read_unchanged(&file, |_| Ok(7)), Ok(7));
        let raced = read_unchanged(&file, |_| {
            copy.truncate();
            Ok(7)
        });
        assert!(raced.unwrap_err().contains("changed"));
    }

    #[test]
    fn a_deleted_binary_is_found_through_the_running_process() {
        let space = AddressSpace::read().unwrap();
        let own = std::fs::canonicalize(RUNNING_EXE).unwrap();
        let own = space
            .mappings
            .iter()
            .find(|m| *m.path == *own.to_str().unwrap());
        let mapping = Mapping {
            path: "/gone/vesuvite (deleted)".into(),
            ..own.unwrap().clone()
        };
        let module = load(&mapping);
        assert_eq!(&*module.name, "vesuvite");
        assert!(module.image.is_some());
    }

    #[test]
    fn the_vdso_is_named_from_memory() {
        let space = AddressSpace::read().unwrap();
        let vdso = space.mappings.iter().find(|m| &*m.path == VDSO).unwrap();
        let module = load(vdso);
        let image = module
            .image
            .as_ref()
            .expect("the vdso is a whole ELF image");
        let names: Vec<_> = (0..vdso.end - vdso.start)
            .step_by(16)
            .filter_map(|offset| image.function_at(offset)?.name)
            .collect();
        assert!(
            names.iter().any(|n| n.contains("clock_gettime")),
            "{names:?}"
        );
    }
}
