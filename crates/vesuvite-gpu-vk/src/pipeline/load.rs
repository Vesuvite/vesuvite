use std::ffi::c_void;
use std::fs::File;
use std::ops::Deref;
#[cfg(unix)]
use std::os::fd::AsRawFd as _;
#[cfg(windows)]
use std::os::windows::io::AsRawHandle as _;
use std::sync::MutexGuard;
use std::thread::JoinHandle;
#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY,
    UnmapViewOfFile,
};

use super::*;

pub(super) struct MappedCacheFile {
    ptr: *mut c_void,
    len: usize,
    #[cfg(windows)]
    mapping: HANDLE,
}

// SAFETY: the mapping is read-only and private, so sharing the pointer across threads is read-only.
unsafe impl Send for MappedCacheFile {}
unsafe impl Sync for MappedCacheFile {}

impl MappedCacheFile {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::from(io::ErrorKind::InvalidData))?;
        if len == 0 {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        Self::map_file(&file, len)
    }

    #[cfg(unix)]
    fn map_file(file: &File, len: usize) -> io::Result<Self> {
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    #[cfg(windows)]
    fn map_file(file: &File, len: usize) -> io::Result<Self> {
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle() as HANDLE,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(mapping);
            }
            return Err(err);
        }
        Ok(Self {
            ptr: view.Value,
            len,
            mapping,
        })
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Deref for MappedCacheFile {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Drop for MappedCacheFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
        #[cfg(windows)]
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr });
            CloseHandle(self.mapping);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoadPhase {
    Idle,
    Loading,
    Ready,
}

struct LoadState {
    phase: LoadPhase,
    target: Option<PathBuf>,
    generation: u64,
    handle: Option<JoinHandle<()>>,
}

pub(super) struct CacheLoadLatch {
    state: Mutex<LoadState>,
    changed: Condvar,
}

impl CacheLoadLatch {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(LoadState {
                phase: LoadPhase::Idle,
                target: None,
                generation: 0,
                handle: None,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, LoadState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait_while_loading<'a>(&self, st: MutexGuard<'a, LoadState>) -> MutexGuard<'a, LoadState> {
        self.changed
            .wait_while(st, |s| s.phase == LoadPhase::Loading)
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn begin_load(&self, target: &Path) -> bool {
        let mut st = self.lock();
        loop {
            if st.target.as_deref() == Some(target) {
                return false;
            }
            if st.phase == LoadPhase::Loading {
                st = self.wait_while_loading(st);
                continue;
            }
            if let Some(previous) = st.handle.take() {
                drop(st);
                let _ = previous.join();
                st = self.lock();
                continue;
            }
            st.phase = LoadPhase::Loading;
            st.target = Some(target.to_path_buf());
            st.generation += 1;
            return true;
        }
    }

    pub(super) fn finish(&self, generation: u64, loaded: bool) {
        let mut st = self.lock();
        if st.generation == generation {
            st.phase = LoadPhase::Ready;
            if !loaded {
                st.target = None;
            }
        }
        drop(st);
        self.changed.notify_all();
    }

    pub(super) fn wait_ready(&self) {
        drop(self.wait_while_loading(self.lock()));
    }

    pub(super) fn join(&self) {
        let handle = self.wait_while_loading(self.lock()).handle.take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }

    fn set_handle(&self, handle: JoinHandle<()>) {
        self.lock().handle = Some(handle);
    }

    #[cfg(test)]
    fn phase(&self) -> LoadPhase {
        self.lock().phase
    }

    pub(super) fn start(&self, job: LoadJob) {
        let slot = Arc::new(Mutex::new(Some(job)));
        let thread_slot = Arc::clone(&slot);
        let spawned = std::thread::Builder::new()
            .name("vesuvite-vk-cache-load".into())
            .spawn(move || {
                let job = thread_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(job) = job {
                    job.run();
                }
            });
        match spawned {
            Ok(handle) => self.set_handle(handle),
            Err(e) => {
                tracing::warn!(error = %e, "failed to spawn vesuvite-vk-cache-load; loading synchronously");
                let job = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(job) = job {
                    job.run();
                }
            }
        }
    }
}

pub(super) struct LoadGuard {
    latch: Arc<CacheLoadLatch>,
    generation: u64,
    loaded: bool,
}

impl LoadGuard {
    pub(super) fn new(latch: Arc<CacheLoadLatch>) -> Self {
        let generation = latch.lock().generation;
        Self {
            latch,
            generation,
            loaded: false,
        }
    }

    fn complete(mut self) {
        self.loaded = true;
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        self.latch.finish(self.generation, self.loaded);
    }
}

pub(super) struct LoadJob {
    pub(super) device: Arc<VkDevice>,
    pub(super) cache: Arc<RwLock<Option<Arc<OwnedPipelineCache>>>>,
    pub(super) loaded_bytes: Arc<AtomicU64>,
    pub(super) dir: PathBuf,
    pub(super) path: PathBuf,
    pub(super) mode: CacheModeSet,
    pub(super) guard: LoadGuard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Installed {
    Alone,
    Merged,
    MergeFailed(vk::Result),
}

/// Makes `loaded` the main cache and merges the cache it replaces into it; a failed merge keeps the disk-loaded cache alone.
fn install_loaded<C>(
    main: &mut Option<C>,
    loaded: C,
    merge: impl FnOnce(&C, &C) -> Result<(), vk::Result>,
) -> (Option<C>, Installed) {
    let installed = match main.as_ref() {
        None => Installed::Alone,
        Some(prev) => match merge(&loaded, prev) {
            Ok(()) => Installed::Merged,
            Err(e) => Installed::MergeFailed(e),
        },
    };
    (main.replace(loaded), installed)
}

fn elapsed_ms(since: Instant) -> u64 {
    since.elapsed().as_millis() as u64
}

impl LoadJob {
    fn run(self) {
        let Self {
            device,
            cache,
            loaded_bytes,
            dir,
            path,
            mode,
            guard,
        } = self;
        let instance = &device.instance;

        let read_start = Instant::now();
        let (_, mapped) = load_initial_pipeline_cache(
            &dir,
            instance.vendor_id,
            instance.device_id,
            &instance.pipeline_cache_uuid,
            mode,
        );
        let read_ms = elapsed_ms(read_start);
        let loaded = mapped.as_ref().map_or(0, |m| m.len());

        let create_start = Instant::now();
        let created = {
            let info = match mapped.as_ref() {
                Some(m) => vk::PipelineCacheCreateInfo::default().initial_data(m.as_bytes()),
                None => vk::PipelineCacheCreateInfo::default(),
            };
            unsafe { device.raw.create_pipeline_cache(&info, None) }
        };
        drop(mapped);
        let create_ms = elapsed_ms(create_start);

        match created {
            Ok(raw) => {
                let merge_start = Instant::now();
                let new_cache = Arc::new(OwnedPipelineCache {
                    device: Arc::clone(&device),
                    raw,
                });
                let (old, installed) = {
                    let mut main = cache.write().unwrap_or_else(|e| e.into_inner());
                    install_loaded(&mut main, new_cache, |dst, src| unsafe {
                        device.raw.merge_pipeline_caches(dst.raw, &[src.raw])
                    })
                };
                if let Installed::MergeFailed(error) = installed {
                    tracing::warn!(
                        path = %path.display(),
                        ?error,
                        "vkMergePipelineCaches failed: continuing with the fresh disk-loaded Vulkan pipeline cache alone; pipelines compiled before the load are not persisted this run"
                    );
                }
                drop(old);
                let merge_ms = elapsed_ms(merge_start);
                loaded_bytes.store(loaded as u64, Ordering::Relaxed);
                tracing::info!(
                    path = %path.display(),
                    bytes = loaded,
                    maintenance8 = mode.has(CacheModeBit::Maint8),
                    descriptor_buffer = mode.has(CacheModeBit::Descbuf),
                    read_ms,
                    create_ms,
                    merge_ms,
                    installed = ?installed,
                    "Vulkan pipeline cache ready"
                );
                guard.complete();
            }
            Err(e) => {
                loaded_bytes.store(0, Ordering::Relaxed);
                tracing::warn!(
                    path = %path.display(),
                    error = ?e,
                    read_ms,
                    create_ms,
                    "failed to create Vulkan pipeline cache from disk"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    const VENDOR: u32 = 0x10DE;
    const DEVICE: u32 = 0x2684;
    const UUID: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

    fn cache_bytes(header_size: u32, ver: u32, uuid: [u8; 16], body: &[u8]) -> Vec<u8> {
        let mut h = Vec::with_capacity(32 + body.len());
        h.extend_from_slice(&header_size.to_le_bytes());
        h.extend_from_slice(&ver.to_le_bytes());
        h.extend_from_slice(&VENDOR.to_le_bytes());
        h.extend_from_slice(&DEVICE.to_le_bytes());
        h.extend_from_slice(&uuid);
        h.extend_from_slice(body);
        h
    }

    fn temp_file(name: &str, bytes: &[u8]) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("vesuvite-vk-load-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.bin");
        std::fs::write(&path, bytes).unwrap();
        (dir, path)
    }

    #[test]
    fn valid_mapped_file_passes_header_validation() {
        let blob = cache_bytes(32, 1, UUID, b"payload");
        let (dir, path) = temp_file("valid", &blob);
        let mapped = read_valid_pipeline_cache(&path, VENDOR, DEVICE, &UUID).expect("valid cache");
        assert_eq!(mapped.as_bytes(), blob.as_slice());
        assert_eq!(&*mapped, blob.as_slice());
        drop(mapped);
        let remapped = MappedCacheFile::open(&path).expect("remap after unmap");
        assert_eq!(remapped.as_bytes().len(), blob.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_corrupt_and_mismatched_files_are_rejected() {
        let mut other_uuid = UUID;
        other_uuid[15] ^= 0xFF;
        let cases: [(&str, Vec<u8>); 6] = [
            ("empty", Vec::new()),
            ("truncated", cache_bytes(32, 1, UUID, b"")[..20].to_vec()),
            ("bad-version", cache_bytes(32, 2, UUID, b"payload")),
            ("bad-size", cache_bytes(16, 1, UUID, b"payload")),
            ("oversize-header", cache_bytes(4096, 1, UUID, b"payload")),
            ("uuid-mismatch", cache_bytes(32, 1, other_uuid, b"payload")),
        ];
        for (name, blob) in &cases {
            let (dir, path) = temp_file(name, blob);
            assert!(
                read_valid_pipeline_cache(&path, VENDOR, DEVICE, &UUID).is_none(),
                "{name} must be rejected"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
        let missing = std::env::temp_dir().join(format!("vesuvite-vk-load-{}-missing.bin", std::process::id()));
        assert!(read_valid_pipeline_cache(&missing, VENDOR, DEVICE, &UUID).is_none());
    }

    #[test]
    fn install_without_a_previous_cache_skips_the_merge() {
        let mut main: Option<u32> = None;
        let (old, installed) = install_loaded(&mut main, 7, |_, _| panic!("no merge without a previous cache"));
        assert_eq!((old, installed, main), (None, Installed::Alone, Some(7)));
    }

    #[test]
    fn install_merges_the_previous_cache_into_the_loaded_one() {
        let mut main = Some(1u32);
        let mut merged = None;
        let (old, installed) = install_loaded(&mut main, 2, |dst, src| {
            merged = Some((*dst, *src));
            Ok(())
        });
        assert_eq!(merged, Some((2, 1)));
        assert_eq!((old, installed, main), (Some(1), Installed::Merged, Some(2)));
    }

    #[test]
    fn a_failed_merge_is_reported_and_keeps_the_loaded_cache() {
        let mut main = Some(1u32);
        let (old, installed) =
            install_loaded(&mut main, 2, |_, _| Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!(installed, Installed::MergeFailed(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert_eq!((old, main), (Some(1), Some(2)));
    }

    #[test]
    fn begin_load_is_idempotent_per_target() {
        let latch = CacheLoadLatch::new();
        let a = Path::new("/tmp/a.bin");
        let b = Path::new("/tmp/b.bin");
        assert_eq!(latch.phase(), LoadPhase::Idle);
        assert!(latch.begin_load(a));
        assert_eq!(latch.phase(), LoadPhase::Loading);
        assert!(!latch.begin_load(a));
        latch.finish(1, true);
        assert_eq!(latch.phase(), LoadPhase::Ready);
        assert!(!latch.begin_load(a));
        assert!(latch.begin_load(b));
        assert!(!latch.begin_load(b));
    }

    #[test]
    fn failed_load_allows_retry_of_same_target() {
        let latch = Arc::new(CacheLoadLatch::new());
        let a = Path::new("/tmp/a.bin");
        assert!(latch.begin_load(a));
        drop(LoadGuard::new(Arc::clone(&latch)));
        assert_eq!(latch.phase(), LoadPhase::Ready);
        assert!(latch.begin_load(a));
        LoadGuard::new(Arc::clone(&latch)).complete();
        assert!(!latch.begin_load(a));
    }

    #[test]
    fn waiter_blocks_while_loading_and_wakes_on_ready() {
        let latch = Arc::new(CacheLoadLatch::new());
        latch.wait_ready();
        assert!(latch.begin_load(Path::new("/tmp/a.bin")));
        let (tx, rx) = mpsc::channel();
        let waiter = {
            let latch = Arc::clone(&latch);
            std::thread::spawn(move || {
                latch.wait_ready();
                tx.send(()).expect("send");
            })
        };
        assert!(rx.recv_timeout(Duration::from_millis(150)).is_err());
        latch.finish(1, true);
        rx.recv_timeout(Duration::from_secs(10)).expect("waiter woke");
        waiter.join().expect("join");
    }

    #[test]
    fn guard_drop_on_panic_releases_waiters() {
        let latch = Arc::new(CacheLoadLatch::new());
        assert!(latch.begin_load(Path::new("/tmp/a.bin")));
        let guard = LoadGuard::new(Arc::clone(&latch));
        let (tx, rx) = mpsc::channel();
        let waiter = {
            let latch = Arc::clone(&latch);
            std::thread::spawn(move || {
                latch.wait_ready();
                tx.send(()).expect("send");
            })
        };
        let loader = std::thread::spawn(move || {
            let _guard = guard;
            panic!("loader failed");
        });
        assert!(loader.join().is_err());
        rx.recv_timeout(Duration::from_secs(10)).expect("waiter woke after panic");
        waiter.join().expect("join");
        assert!(latch.begin_load(Path::new("/tmp/a.bin")));
    }
}
