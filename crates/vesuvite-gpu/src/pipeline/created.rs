//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans the files
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::{DxgiFormat, InputElementDesc};

#[repr(C)]
#[derive(Clone, Copy)]
struct InputLayoutDesc {
    elements: *const InputElementDesc,
    num_elements: u32,
}
#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<InputLayoutDesc>() == 16);

use super::Shader;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const CATALOG_BUFFER_CAPACITY: usize = 64 * 1024;
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// Draw and dispatch keys share the legacy file because the stage is part of the key.
const DRAWN_FILE: &str = "drawn-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<InputLayoutDesc>().read_unaligned();
                if layout.elements.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.elements, layout.num_elements as usize);
                data.extend_from_slice(&layout.num_elements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.semantic_name.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.semantic_index,
                        e.format.0,
                        e.input_slot,
                        e.aligned_byte_offset,
                        e.input_slot_class,
                        e.instance_data_step_rate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    fresh_shaders: Vec<Arc<Shader>>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
    drawn: HashSet<String>,
    fresh_drawn: Vec<String>,
}

impl Noted {
    fn note(&mut self, key: &str, record: &Record, shaders: &[Arc<Shader>]) {
        if self.keys.insert(key.to_owned()) {
            self.fresh.push((key.to_owned(), record.body()));
            for shader in shaders {
                if self.shaders.insert(shader.hash.clone()) {
                    self.fresh_shaders.push(Arc::clone(shader));
                }
            }
        }
    }
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    noted.get_or_insert_with(Noted::default).note(key, record, shaders);
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.quads.insert(key.to_owned()) {
        noted.fresh_quads.push(key.to_owned());
    }
}

/// Record the first actual request, including compute dispatches.
pub(crate) fn note_used(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.drawn.insert(key.to_owned()) {
        noted.fresh_drawn.push(key.to_owned());
    }
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| {
            !n.fresh.is_empty()
                || !n.fresh_shaders.is_empty()
                || !n.fresh_quads.is_empty()
                || !n.fresh_drawn.is_empty()
        })
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, the pipelines with a quad mask variant, and the
/// graphics pipelines draws asked for.
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    drawn: HashSet<String>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

impl Disk {
    fn read(dir: &Path) -> io::Result<Self> {
        let bytes = match std::fs::read(dir.join(FILE)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error),
        };
        let mut keys = HashSet::new();
        let whole = visit_listed(&bytes, |record| { keys.insert(record.key()); });
        drop(bytes);
        let (shaders, shaders_whole) = shader_index(&dir.join(SHADERS_FILE))?;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: read_key_file(dir, QUADS_FILE),
            drawn: HashSet::new(),
        })
    }
}

fn save_keys(path: &Path, pending: &[String]) -> io::Result<HashSet<String>> {
    let mut bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error),
    };
    let (mut keys, whole) = drawn_index(&bytes);
    let mut changed = whole != bytes.len();
    bytes.truncate(whole);
    for key in pending {
        if keys.insert(key.clone()) {
            if !bytes.is_empty() && !bytes.ends_with(b"\n") {
                bytes.push(b'\n');
            }
            writeln!(bytes, "{key}")?;
            changed = true;
        }
    }
    if changed {
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let publish = || {
            let mut file = File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, path)
        };
        if let Err(error) = publish() {
            let _ = std::fs::remove_file(tmp);
            return Err(error);
        }
    }
    Ok(keys)
}

fn open_at(path: &Path, whole: u64) -> io::Result<File> {
    let mut file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.set_len(whole)?;
    file.seek(SeekFrom::Start(whole))?;
    Ok(file)
}

fn buffered_writer<W: Write>(file: W) -> BufWriter<W> {
    BufWriter::with_capacity(CATALOG_BUFFER_CAPACITY, file)
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append<'a>(path: &Path, whole: u64, tag: &[u8; 8], bodies: impl Iterator<Item = &'a [u8]>) -> io::Result<u64> {
    let mut out = buffered_writer(open_at(path, whole)?);
    let end = write_records(&mut out, whole, tag, bodies).and_then(|end| {
        out.flush()?;
        Ok(end)
    });
    // Discard any unwritten buffer after an error. The next append starts
    // at the last synced boundary and rewrites the batch from there.
    let (file, _) = out.into_parts();
    let end = end?;
    file.sync_data()?;
    Ok(end)
}

fn write_records<'a>(
    out: &mut impl Write,
    mut whole: u64,
    tag: &[u8; 8],
    bodies: impl Iterator<Item = &'a [u8]>,
) -> io::Result<u64> {
    if whole == 0 {
        out.write_all(tag)?;
        whole = tag.len() as u64;
    }
    for body in bodies {
        let len = u32::try_from(body.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pipeline catalog record exceeds u32 length"))?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn append_shaders(path: &Path, whole: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    append(path, whole, SHADERS_TAG, shaders.iter().map(|shader| shader.container.as_slice()))
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    save_to(dir, &mut disk, &NOTED, append_shaders)
}

fn save_to(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted: &Mutex<Option<Noted>>,
    append_shaders: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<io::Result<(usize, usize)>> {
    let (fresh, fresh_shaders, fresh_quads, fresh_drawn) = {
        let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
            std::mem::take(&mut noted.fresh_drawn),
        )
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() && fresh_drawn.is_empty() {
        return None;
    }
    let put_back = |new_shaders, new, new_quads: Vec<String>, new_drawn: Vec<String>| {
        if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend::<Vec<_>>(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
            noted.fresh_quads.extend(new_quads);
            noted.fresh_drawn.extend(new_drawn);
        }
    };
    let disk = match disk {
        Some(disk) => disk,
        slot => match Disk::read(dir) {
            Ok(index) => slot.insert(index),
            Err(error) => {
                put_back(fresh_shaders, fresh, fresh_quads, fresh_drawn);
                return Some(Err(error));
            }
        },
    };
    let new_shaders: Vec<_> = fresh_shaders.into_iter().filter(|s| !disk.shaders.contains(&s.hash)).collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let new_drawn = fresh_drawn;
    if !new_shaders.is_empty() {
        match append_shaders(&dir.join(SHADERS_FILE), disk.shaders_whole, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.iter().map(|s| s.hash.clone()));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice())) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        match save_keys(&dir.join(QUADS_FILE), &new_quads) {
            Ok(keys) => disk.quads = keys,
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if new_drawn.iter().any(|key| !disk.drawn.contains(key)) {
        match save_keys(&dir.join(DRAWN_FILE), &new_drawn) {
            Ok(keys) => disk.drawn = keys,
            Err(e) => {
                put_back(Vec::new(), Vec::new(), Vec::new(), new_drawn);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

fn read_complete(input: &mut impl Read, bytes: &mut [u8]) -> io::Result<bool> {
    match input.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

/// Hash the saved containers in place in the read buffer. Only complete
/// records advance the append boundary, even when a length was torn.
fn shader_index(path: &Path) -> io::Result<(HashSet<String>, u64)> {
    let mut shaders = HashSet::new();
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((shaders, 0)),
        Err(error) => return Err(error),
    };
    let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
    let mut tag = [0; SHADERS_TAG.len()];
    if !read_complete(&mut reader, &mut tag)? || &tag != SHADERS_TAG {
        return Ok((shaders, 0));
    }
    let mut whole = SHADERS_TAG.len() as u64;
    let mut length = [0; 4];
    while read_complete(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length);
        let mut left = len as usize;
        let mut hash = blake3::Hasher::new();
        while left > 0 {
            let bytes = reader.fill_buf()?;
            let count = left.min(bytes.len());
            if count == 0 {
                return Ok((shaders, whole));
            }
            hash.update(&bytes[..count]);
            reader.consume(count);
            left -= count;
        }
        shaders.insert(hash.finalize().to_hex()[..16].to_owned());
        whole += 4 + u64::from(len);
    }
    Ok((shaders, whole))
}

const PARALLEL_HASH_MIN: usize = 64;

/// The complete container records in file order, without hashing them.
fn scan_containers(bytes: &[u8]) -> (Vec<&[u8]>, u64) {
    if !bytes.starts_with(SHADERS_TAG) {
        return (Vec::new(), 0);
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    let mut containers = Vec::new();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        whole += 4 + container.len();
        containers.push(container);
    }
    (containers, whole as u64)
}

/// Visit only complete records, hashing each container once from its actual bytes.
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    let (containers, whole) = scan_containers(bytes);
    for container in containers {
        visit(blake3::hash(container), container);
    }
    whole
}

/// Hashes in the order of `containers`, spread over the available cores once there are enough to pay for threads.
fn hash_containers(containers: &[&[u8]]) -> Vec<blake3::Hash> {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    if containers.len() < PARALLEL_HASH_MIN || workers == 1 {
        return containers.iter().map(|c| blake3::hash(c)).collect();
    }
    let chunk = containers.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = containers
            .chunks(chunk)
            .map(|part| scope.spawn(move || part.iter().map(|c| blake3::hash(c)).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload)))
            .collect()
    })
}

pub(crate) fn container_bytes() -> Vec<u8> {
    super::blobs::dir().and_then(|dir| std::fs::read(dir.join(SHADERS_FILE)).ok()).unwrap_or_default()
}

/// The listed thread owns this index. Many recipes name the same shader: a
/// repeat should neither hash its bytes again nor contend with live creations.
pub(crate) struct ListedShaders<'a> {
    entries: HashMap<String, (blake3::Hash, &'a [u8])>,
    /// One shader per requested `(stage, short hash)`: a container named under two stages is two shaders.
    resolved: HashMap<(&'static str, String), Arc<Shader>>,
}

impl<'a> ListedShaders<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self::scan_strict(bytes).0
    }

    /// The index and the bytes its complete records cover; fewer than `bytes.len()` means a bad tag or a torn suffix.
    pub(crate) fn scan_strict(bytes: &'a [u8]) -> (Self, u64) {
        let (containers, whole) = scan_containers(bytes);
        let hashes = hash_containers(&containers);
        let mut entries = HashMap::with_capacity(containers.len());
        for (container, full) in containers.into_iter().zip(hashes) {
            entries.insert(full.to_hex()[..16].to_owned(), (full, container));
        }
        (Self { entries, resolved: HashMap::new() }, whole)
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        let key = (stage, short.to_owned());
        if let Some(held) = self.resolved.get(&key) {
            return Some(held.clone());
        }
        let (full, bytes) = *self.entries.get(short)?;
        let shared = super::shader_hashed(stage, bytes, full);
        // The process-wide store is keyed by container hash alone and may hold these bytes under another stage.
        let shader = if shared.stage == stage { shared } else { Arc::new(stage_shader(stage, bytes, full)) };
        self.resolved.insert(key, shader.clone());
        Some(shader)
    }
}

fn stage_shader(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Shader {
    stage_shader_owned(stage, bytes.to_vec(), full)
}

fn stage_shader_owned(stage: &'static str, container: Vec<u8>, full: blake3::Hash) -> Shader {
    Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        container: Arc::new(container),
        translated: std::sync::OnceLock::new(),
        quad: std::sync::OnceLock::new(),
        dual_src: std::sync::OnceLock::new(),
        quad_dual_src: std::sync::OnceLock::new(),
        under: Default::default(),
    }
}

/// Zero-byte placeholder shader for metadata/alias computation without touching the global `SHADERS` table.
pub(crate) fn placeholder_shader(stage: &'static str, short: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: short.to_owned(),
        container: Default::default(),
        translated: std::sync::OnceLock::new(),
        quad: std::sync::OnceLock::new(),
        dual_src: std::sync::OnceLock::new(),
        quad_dual_src: std::sync::OnceLock::new(),
        under: Default::default(),
    })
}

/// Streaming offset index over `created-shaders.bin` for on-demand per-shader reads without retaining DXBC blobs in RAM.
pub(crate) struct ShaderFileIndex {
    entries: HashMap<String, (blake3::Hash, u64, u32)>,
    #[cfg(unix)]
    file: Option<File>,
    #[cfg(not(unix))]
    file: Option<Mutex<File>>,
}

impl ShaderFileIndex {
    pub(crate) fn empty() -> Self {
        Self { entries: HashMap::new(), file: None }
    }

    pub(crate) fn open_in_dir(dir: &Path) -> io::Result<Self> {
        Self::open(&dir.join(SHADERS_FILE))
    }

    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::empty()),
            Err(error) => return Err(error),
        };
        let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
        let mut tag = [0; SHADERS_TAG.len()];
        if !read_complete(&mut reader, &mut tag)? || &tag != SHADERS_TAG {
            return Ok(Self::empty());
        }
        let mut entries = HashMap::new();
        let mut offset = SHADERS_TAG.len() as u64;
        let mut length = [0; 4];
        while read_complete(&mut reader, &mut length)? {
            let len = u32::from_le_bytes(length);
            let body_offset = offset + 4;
            let mut left = len as usize;
            let mut hash = blake3::Hasher::new();
            while left > 0 {
                let bytes = reader.fill_buf()?;
                let count = left.min(bytes.len());
                if count == 0 {
                    let file = reader.into_inner();
                    #[cfg(unix)]
                    return Ok(Self { entries, file: Some(file) });
                    #[cfg(not(unix))]
                    return Ok(Self { entries, file: Some(Mutex::new(file)) });
                }
                hash.update(&bytes[..count]);
                reader.consume(count);
                left -= count;
            }
            let full = hash.finalize();
            entries.insert(full.to_hex()[..16].to_owned(), (full, body_offset, len));
            offset = body_offset + u64::from(len);
        }
        let file = reader.into_inner();
        #[cfg(unix)]
        {
            Ok(Self { entries, file: Some(file) })
        }
        #[cfg(not(unix))]
        {
            Ok(Self { entries, file: Some(Mutex::new(file)) })
        }
    }

    pub(crate) fn byte_len(&self, short: &str) -> Option<u32> {
        self.entries.get(short).map(|&(_, _, len)| len)
    }

    pub(crate) fn load_shader(&self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        let &(full, offset, len) = self.entries.get(short)?;
        let file = self.file.as_ref()?;
        let mut bytes = vec![0u8; len as usize];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            file.read_exact_at(&mut bytes, offset).ok()?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = file.lock().unwrap_or_else(|e| e.into_inner());
            guard.seek(SeekFrom::Start(offset)).ok()?;
            guard.read_exact(&mut bytes).ok()?;
        }
        Some(Arc::new(stage_shader_owned(stage, bytes, full)))
    }
}

pub(crate) fn read_quads_in_dir(dir: &Path) -> HashSet<String> {
    read_key_file(dir, QUADS_FILE)
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_key_file(dir, QUADS_FILE))
}

/// Keys actually drawn or dispatched in prior runs.
pub(crate) fn drawn() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_key_file(dir, DRAWN_FILE))
}

/// make::key_of emits 32 hex digits. Only a short hex suffix is a torn key.
/// Preserve complete keys without LF and leave unfamiliar records intact.
fn drawn_index(bytes: &[u8]) -> (HashSet<String>, usize) {
    let start = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let tail = &bytes[start..];
    let partial = !tail.is_empty() && tail.len() < 32 && tail.iter().all(u8::is_ascii_hexdigit);
    let whole = if partial { start } else { bytes.len() };
    let keys = bytes[..whole]
        .split(|&b| b == b'\n')
        .filter_map(|line| std::str::from_utf8(line).ok())
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    (keys, whole)
}

fn read_key_file(dir: &Path, file: &str) -> HashSet<String> {
    let Ok(bytes) = std::fs::read(dir.join(file)) else { return HashSet::new() };
    residency_keys(&bytes)
}

pub(super) fn residency_keys(bytes: &[u8]) -> HashSet<String> {
    let (mut keys, _) = drawn_index(bytes);
    keys.retain(|key| is_pipeline_key(key));
    keys
}

fn is_pipeline_key(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Vec<(&'static str, String)>,
    /// A stream's subobjects, type and data; `None` if it was no stream.
    state: Option<Vec<(u32, Vec<u8>)>>,
}

impl Listed {
    /// The graphics state the title's call made of these subobjects.
    pub(crate) fn graphics(&self) -> Option<Box<GraphicsState>> {
        let mut graphics = Box::new(GraphicsState::default());
        for (kind, data) in self.state.as_ref()? {
            if *kind == INPUT_LAYOUT {
                let Some((names, elements)) = input_layout(data) else { continue };
                let layout = InputLayoutDesc { elements: elements.as_ptr(), num_elements: elements.len() as u32 };
                let mut subobject = [0u64; 3];
                subobject[0] = u64::from(*kind);
                unsafe {
                    subobject.as_mut_ptr().cast::<u8>().add(8).cast::<InputLayoutDesc>().write_unaligned(layout);
                    graphics.read(*kind, subobject.as_ptr().cast());
                }
                drop(names);
            } else {
                // The type, then the data as the title had it at +4; the
                // room of the largest subobject, so a short record reads
                // zeros.
                let mut subobject = [0u8; 4 + 336];
                subobject[..4].copy_from_slice(&kind.to_le_bytes());
                let len = data.len().min(336);
                subobject[4..4 + len].copy_from_slice(&data[..len]);
                // SAFETY: a whole subobject of any type the state reads.
                unsafe { graphics.read(*kind, subobject.as_ptr()) };
            }
        }
        Some(graphics)
    }

    pub(crate) fn has_state(&self) -> bool {
        self.state.is_some()
    }

    /// The key the title pipeline has across runs (`make::key_of`).
    pub(crate) fn key(&self) -> String {
        super::make::key_of(self.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), self.graphics().as_deref())
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<InputElementDesc>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| InputElementDesc {
            semantic_name: name.as_ptr().cast(),
            semantic_index: f[0],
            format: DxgiFormat(f[1]),
            input_slot: f[2],
            aligned_byte_offset: f[3],
            input_slot_class: f[4],
            instance_data_step_rate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body.
fn listed(body: &[u8]) -> Option<Listed> {
    let mut at = Reader(body);
    let mut shaders = Vec::new();
    for _ in 0..at.u8()? {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let mut state = Vec::new();
            while !at.0.is_empty() {
                let kind = at.u32()?;
                let len = at.u32()? as usize;
                state.push((kind, at.bytes(len)?.to_vec()));
            }
            Some(state)
        }
    };
    Some(Listed { shaders, state })
}

/// Visits each valid recipe in file order, returning the append boundary.
/// Process one at a time so the decoded graphics state of every earlier
/// recipe does not accumulate while the pending pipelines are made.
fn visit_listed(bytes: &[u8], mut visit: impl FnMut(Listed)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        visit(record.1);
    }
    whole as u64
}

/// Streams valid recipes from `path` with a single reusable buffer, avoiding a full-file heap allocation.
pub(crate) fn visit_listed_file(path: &Path, mut visit: impl FnMut(Listed)) -> io::Result<u64> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
    let mut tag = [0; TAG.len()];
    if !read_complete(&mut reader, &mut tag)? || &tag != TAG {
        return Ok(0);
    }
    let mut whole = TAG.len() as u64;
    let mut length = [0; 4];
    let mut body = Vec::new();
    while read_complete(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length) as usize;
        body.resize(len, 0);
        if !read_complete(&mut reader, &mut body)? {
            break;
        }
        let Some(record) = listed(&body) else {
            break;
        };
        whole += 4 + len as u64;
        visit(record);
    }
    Ok(whole)
}

pub(crate) fn visit_listed_in_dir(dir: &Path, visit: impl FnMut(Listed)) -> io::Result<u64> {
    visit_listed_file(&dir.join(FILE), visit)
}

#[cfg(test)]
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    let mut records = Vec::new();
    let whole = visit_listed(bytes, |record| records.push(record));
    (records, whole)
}

/// Visits every saved creation, or nothing without a catalog file.
pub(crate) fn visit_list(visit: impl FnMut(Listed)) {
    if let Some(bytes) = super::blobs::dir().and_then(|dir| std::fs::read(dir.join(FILE)).ok()) {
        visit_listed(&bytes, visit);
    }
}

/// Why a frozen startup catalog cannot certify FullCorpus coverage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CatalogDefect {
    MissingCatalog,
    EmptyCatalog,
    TruncatedCatalog { valid_bytes: u64, file_bytes: u64 },
    TruncatedShaders { valid_bytes: u64, file_bytes: u64 },
    MalformedDrawnKey { line: usize, raw: String },
    MalformedQuadKey { line: usize, raw: String },
    UnresolvedShader { ordinal: usize, key: String, stage: &'static str, hash: String },
    DuplicateEntry { ordinal: usize, key: String },
    UnmatchedQuadRequest { key: String },
    UnbuildableQuadVariant { key: String },
    StaleExclusion { key: String },
    UnplannedSkip { key: String },
    UnexplainedAddition { key: String },
    /// Its first translation showed that the game will leave it out ([`interface::settled`](super::interface::settled)).
    LeftOut { key: String, quad: bool, why: String },
}

/// One complete catalog record and its position among the file's records.
pub(crate) struct CatalogEntry {
    pub(crate) ordinal: usize,
    pub(crate) listed: Listed,
}

/// The startup inputs read once, before any repair or filtering, with their identity and defects.
pub(crate) struct CatalogSnapshot {
    pub(crate) catalog_exists: bool,
    pub(crate) entries: Vec<CatalogEntry>,
    pub(crate) drawn: HashSet<String>,
    pub(crate) quads: HashSet<String>,
    pub(crate) catalog_valid_bytes: u64,
    pub(crate) catalog_file_bytes: u64,
    pub(crate) shaders_valid_bytes: u64,
    pub(crate) shaders_file_bytes: u64,
    pub(crate) digest: [u8; 32],
    pub(crate) defects: Vec<CatalogDefect>,
}

/// Every complete record in file order and the bytes they cover; fewer than `bytes.len()` means a bad tag or a torn suffix.
pub(crate) fn scan_listed_strict(bytes: &[u8]) -> (Vec<CatalogEntry>, u64) {
    let mut entries = Vec::new();
    let whole = visit_listed(bytes, |listed| entries.push(CatalogEntry { ordinal: entries.len(), listed }));
    (entries, whole)
}

fn snapshot_digest(parts: [Option<&[u8]>; 4]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-catalog-snapshot-v1");
    for part in parts {
        match part {
            Some(bytes) => {
                h.update(&[1]);
                h.update(&(bytes.len() as u64).to_le_bytes());
                h.update(bytes);
            }
            None => {
                h.update(&[0]);
            }
        }
    }
    *h.finalize().as_bytes()
}

/// The raw text a file's lines are read from in place of invalid UTF-8.
const INVALID_UTF8: &str = "<invalid utf-8>";

fn strict_keys(bytes: Option<&[u8]>, malformed: impl Fn(usize, String) -> CatalogDefect, defects: &mut Vec<CatalogDefect>) -> HashSet<String> {
    let text = match bytes.map(std::str::from_utf8) {
        None => "",
        Some(Ok(text)) => text,
        Some(Err(_)) => {
            defects.push(malformed(0, INVALID_UTF8.to_owned()));
            return HashSet::new();
        }
    };
    let mut keys = HashSet::new();
    for (index, line) in text.lines().enumerate() {
        let key = line.trim();
        if is_pipeline_key(key) {
            keys.insert(key.to_owned());
        } else if !key.is_empty() {
            defects.push(malformed(index + 1, key.to_owned()));
        }
    }
    keys
}

/// [`parse_catalog_snapshot_bytes`] for key files already known to be text.
#[cfg(test)]
pub(crate) fn parse_catalog_snapshot(
    catalog_bytes: Option<&[u8]>,
    shaders_bytes: Option<&[u8]>,
    drawn_text: Option<&str>,
    quads_text: Option<&str>,
) -> CatalogSnapshot {
    parse_catalog_snapshot_bytes(catalog_bytes, shaders_bytes, drawn_text.map(str::as_bytes), quads_text.map(str::as_bytes))
}

/// Freezes the four inputs as their exact bytes; every damaged, non-UTF-8 or missing input becomes a defect.
pub(crate) fn parse_catalog_snapshot_bytes(
    catalog_bytes: Option<&[u8]>,
    shaders_bytes: Option<&[u8]>,
    drawn_bytes: Option<&[u8]>,
    quads_bytes: Option<&[u8]>,
) -> CatalogSnapshot {
    let mut defects = Vec::new();
    let catalog_file_bytes = catalog_bytes.map_or(0, |b| b.len() as u64);
    let (entries, catalog_valid_bytes) = catalog_bytes.map_or((Vec::new(), 0), scan_listed_strict);
    match catalog_bytes {
        None => defects.push(CatalogDefect::MissingCatalog),
        Some(_) if catalog_valid_bytes < catalog_file_bytes => defects.push(CatalogDefect::TruncatedCatalog {
            valid_bytes: catalog_valid_bytes,
            file_bytes: catalog_file_bytes,
        }),
        Some(_) if entries.is_empty() => defects.push(CatalogDefect::EmptyCatalog),
        Some(_) => {}
    }
    let shaders_file_bytes = shaders_bytes.map_or(0, |b| b.len() as u64);
    let shaders_valid_bytes = shaders_bytes.map_or(0, |b| scan_containers(b).1);
    if shaders_valid_bytes < shaders_file_bytes {
        defects.push(CatalogDefect::TruncatedShaders { valid_bytes: shaders_valid_bytes, file_bytes: shaders_file_bytes });
    }
    let drawn = strict_keys(drawn_bytes, |line, raw| CatalogDefect::MalformedDrawnKey { line, raw }, &mut defects);
    let quads = strict_keys(quads_bytes, |line, raw| CatalogDefect::MalformedQuadKey { line, raw }, &mut defects);
    let digest = snapshot_digest([catalog_bytes, shaders_bytes, drawn_bytes, quads_bytes]);
    CatalogSnapshot {
        catalog_exists: catalog_bytes.is_some(),
        entries,
        drawn,
        quads,
        catalog_valid_bytes,
        catalog_file_bytes,
        shaders_valid_bytes,
        shaders_file_bytes,
        digest,
        defects,
    }
}

fn read_input(dir: Option<&Path>, file: &str) -> Option<Vec<u8>> {
    match std::fs::read(dir?.join(file)) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => {
            tracing::warn!(file, %error, "pipeline catalog input unreadable; treated as missing");
            None
        }
    }
}

/// Reads the four startup inputs once from the cache folder; the shader store's bytes are returned for `ListedShaders`.
pub(crate) fn load_catalog_snapshot() -> (CatalogSnapshot, Vec<u8>) {
    load_catalog_snapshot_from(super::blobs::dir().map(|d| d.as_path()))
}

fn load_catalog_snapshot_from(dir: Option<&Path>) -> (CatalogSnapshot, Vec<u8>) {
    let catalog = read_input(dir, FILE);
    let shaders = read_input(dir, SHADERS_FILE);
    let drawn = read_input(dir, DRAWN_FILE);
    let quads = read_input(dir, QUADS_FILE);
    let snapshot = parse_catalog_snapshot_bytes(catalog.as_deref(), shaders.as_deref(), drawn.as_deref(), quads.as_deref());
    (snapshot, shaders.unwrap_or_default())
}

#[cfg(test)]
#[path = "created/tests.rs"]
mod registration_tests;

#[cfg(test)]
#[path = "created/retry_tests.rs"]
mod retry_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visiting_recipes_stops_at_the_start_of_a_bad_record() {
        let recipe = [0, 0];
        let mut file = TAG.to_vec();
        file.extend_from_slice(&2u32.to_le_bytes());
        file.extend_from_slice(&recipe);
        let whole = file.len() as u64;
        for body in [&[1, 255][..], &recipe] {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        let mut visited = 0;
        assert_eq!(visit_listed(&file, |_| visited += 1), whole);
        assert_eq!(visited, 1);
        assert_eq!(visit_listed(b"wrong tag", |_| panic!("unexpected recipe")), 0);
    }

    #[test]
    #[ignore = "offline timing: VSV_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_catalog_peak() {
        let Some(dir) = std::env::var_os("VSV_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let bytes = std::fs::read(dir.join(FILE)).unwrap();
        let capacity = |record: &Listed| {
            record.shaders.capacity() * std::mem::size_of::<(&str, String)>()
                + record.shaders.iter().map(|(_, hash)| hash.capacity()).sum::<usize>()
                + record.state.as_ref().map_or(0, |state| {
                    state.capacity() * std::mem::size_of::<(u32, Vec<u8>)>()
                        + state.iter().map(|(_, data)| data.capacity()).sum::<usize>()
                })
        };
        let mut expected = None;
        for visit in [false, true, true, false] {
            let start = std::time::Instant::now();
            let mut count = 0;
            let mut hash = blake3::Hasher::new();
            let mut largest = 0;
            let mut total = 0;
            let mut consume = |record: &Listed| {
                count += 1;
                hash.update(record.key().as_bytes());
                let bytes = capacity(record);
                total += bytes;
                largest = largest.max(bytes);
            };
            let (whole, slots) = if visit {
                (visit_listed(&bytes, |record| consume(&record)), 1)
            } else {
                let (records, whole) = parse(&bytes);
                records.iter().for_each(consume);
                (whole, records.capacity())
            };
            let peak = slots * std::mem::size_of::<Listed>() + if visit { largest } else { total };
            assert!(count > 0);
            let result = (count, whole, hash.finalize());
            assert_eq!(*expected.get_or_insert(result), result);
            println!("catalog visit={visit}: {count} recipes, {peak} recipe bytes live, {} ms", start.elapsed().as_millis());
        }
    }

    #[test]
    fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
        let data = b"synthetic listed shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let whole = file.len();
        file.extend_from_slice(&12u32.to_le_bytes());
        file.push(9);
        let mut count = 0;
        assert_eq!(visit_shaders(&file, |_, _| count += 1), whole as u64);
        assert_eq!(count, 1);
        let live = super::super::shader("pixel", data);
        let mut stored = ListedShaders::new(&file);
        assert!(stored.resolve("pixel", "not in the file").is_none());
        for _ in 0..2 { assert!(Arc::ptr_eq(&live, &stored.resolve("pixel", &live.hash).unwrap())); }
    }

    #[test]
    fn listed_shaders_parallel_hashing_matches_sequential_order_and_keeps_the_last_duplicate() {
        let mut bodies: Vec<Vec<u8>> = (0..PARALLEL_HASH_MIN * 3 + 5).map(|i| format!("listed container {i}").into_bytes()).collect();
        bodies.push(bodies[3].clone());
        let mut file = SHADERS_TAG.to_vec();
        for body in &bodies {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        let (containers, whole) = scan_containers(&file);
        assert_eq!(whole, file.len() as u64);
        assert_eq!(containers.len(), bodies.len());
        let hashes = hash_containers(&containers);
        assert!(hashes.iter().zip(&containers).all(|(h, c)| *h == blake3::hash(c)));
        let stored = ListedShaders::new(&file);
        assert_eq!(stored.entries.len(), bodies.len() - 1);
        for body in &bodies {
            let full = blake3::hash(body);
            let (kept_hash, kept) = &stored.entries[&full.to_hex()[..16]];
            assert_eq!(*kept_hash, full);
            assert_eq!(*kept, body.as_slice());
        }
        let duplicate = &stored.entries[&blake3::hash(&bodies[3]).to_hex()[..16]];
        assert!(std::ptr::eq(duplicate.1, *containers.last().unwrap()));
    }

    #[test]
    fn listed_shaders_resolve_one_container_under_each_requested_stage() {
        let data = b"one container named by a vertex and a pixel stage";
        let file = tagged(SHADERS_TAG, &[data]);
        let short = blake3::hash(data).to_hex()[..16].to_owned();
        let mut stored = ListedShaders::new(&file);
        let vs = stored.resolve("vertex", &short).unwrap();
        let ps = stored.resolve("pixel", &short).unwrap();
        assert!(!Arc::ptr_eq(&vs, &ps));
        assert_eq!((vs.stage, ps.stage), ("vertex", "pixel"));
        assert_eq!((vs.hash.as_str(), ps.hash.as_str()), (short.as_str(), short.as_str()));
        assert_eq!((vs.container.as_slice(), ps.container.as_slice()), (&data[..], &data[..]));
        assert!(Arc::ptr_eq(&vs, &stored.resolve("vertex", &short).unwrap()));
        assert!(Arc::ptr_eq(&ps, &stored.resolve("pixel", &short).unwrap()));
        let mut fresh = ListedShaders::new(&file);
        assert_eq!(fresh.resolve("pixel", &short).unwrap().stage, "pixel");
        assert!(Arc::ptr_eq(&vs, &fresh.resolve("vertex", &short).unwrap()), "the first stage stays shared");
    }

    #[test]
    fn drawn_pipeline_keys_save_deduplicate_and_reload() {
        let scratch = registration_tests::TestDir::new();
        let dir = &scratch.0;
        let [a, b, c] = ["a", "b", "c"].map(|s| s.repeat(32));
        let noted = Mutex::new(Some(Noted {
            fresh_drawn: vec![a.clone(), b.clone()],
            ..Noted::default()
        }));
        let mut disk = None;
        assert!(matches!(save_to(dir, &mut disk, &noted, append_shaders), Some(Ok((0, 0)))));
        assert_eq!(
            read_key_file(dir, DRAWN_FILE),
            HashSet::from([a.clone(), b.clone()])
        );
        // Re-noting an existing key and a new key appends only the new key on disk.
        {
            let mut guard = noted.lock().unwrap();
            let n = guard.as_mut().unwrap();
            n.fresh_drawn.extend([a.clone(), c.clone()]);
        }
        assert!(matches!(save_to(dir, &mut disk, &noted, append_shaders), Some(Ok((0, 0)))));
        assert_eq!(std::fs::read_to_string(dir.join(DRAWN_FILE)).unwrap(), format!("{a}\n{b}\n{c}\n"));
    }

    #[test]
    fn residency_ignores_corrupt_lines_and_retains_the_last_published_snapshot_on_failure() {
        let scratch = registration_tests::TestDir::new();
        let path = scratch.0.join(DRAWN_FILE);
        let key = "e".repeat(32);
        for bytes in [b"".as_slice(), b"bad\n\xff\n0123", b"0000000000000000000000000000000z\n"] {
            std::fs::write(&path, bytes).unwrap();
            assert!(read_key_file(&scratch.0, DRAWN_FILE).is_empty());
        }
        let previous = format!("unknown\n{key}\r\n0123");
        std::fs::write(&path, &previous).unwrap();
        assert_eq!(read_key_file(&scratch.0, DRAWN_FILE), HashSet::from([key]));
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        std::fs::create_dir(&tmp).unwrap();
        assert!(save_keys(&path, &["d".repeat(32)]).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), previous);
        std::fs::remove_dir(tmp).unwrap();
    }

    fn tagged(tag: &[u8; 8], bodies: &[&[u8]]) -> Vec<u8> {
        let mut file = tag.to_vec();
        for body in bodies {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        file
    }

    fn pixel_recipe(container: &[u8]) -> (Vec<u8>, String) {
        let short = blake3::hash(container).to_hex()[..16].to_owned();
        let mut body = vec![1, 1];
        body.extend_from_slice(&u64::from_str_radix(&short, 16).unwrap().to_le_bytes());
        body.push(0);
        (body, short)
    }

    #[test]
    fn snapshot_of_a_valid_catalog_has_ordinals_keys_and_no_defects() {
        let container = b"snapshot pixel container";
        let (body, short) = pixel_recipe(container);
        let catalog = tagged(TAG, &[&body, &[0, 0]]);
        let shaders = tagged(SHADERS_TAG, &[container]);
        let [a, b] = ["a", "B"].map(|s| s.repeat(32));
        let drawn = format!("{a}\r\n\n{b}\n");
        let quads = format!("{a}\n");
        let snap = parse_catalog_snapshot(Some(&catalog), Some(&shaders), Some(&drawn), Some(&quads));
        assert!(snap.defects.is_empty(), "{:?}", snap.defects);
        assert!(snap.catalog_exists);
        assert_eq!(snap.entries.iter().map(|e| e.ordinal).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(snap.entries[0].listed.shaders, [("pixel", short.clone())]);
        assert!(snap.entries[1].listed.shaders.is_empty());
        assert_eq!((snap.catalog_valid_bytes, snap.catalog_file_bytes), (catalog.len() as u64, catalog.len() as u64));
        assert_eq!((snap.shaders_valid_bytes, snap.shaders_file_bytes), (shaders.len() as u64, shaders.len() as u64));
        assert_eq!(snap.drawn, HashSet::from([a.clone(), b]));
        assert_eq!(snap.quads, HashSet::from([a]));
        let (mut stored, whole) = ListedShaders::scan_strict(&shaders);
        assert_eq!(whole, shaders.len() as u64);
        assert!(stored.resolve("pixel", &short).is_some());
    }

    #[test]
    fn snapshot_reports_missing_and_empty_catalogs() {
        let missing = parse_catalog_snapshot(None, None, None, None);
        assert!(!missing.catalog_exists);
        assert_eq!(missing.defects, [CatalogDefect::MissingCatalog]);
        assert_eq!(scan_listed_strict(&[]).1, 0);
        for empty in [&TAG[..], &[][..]] {
            let snap = parse_catalog_snapshot(Some(empty), None, None, None);
            assert!(snap.catalog_exists && snap.entries.is_empty());
            assert_eq!(snap.defects, [CatalogDefect::EmptyCatalog], "{empty:?}");
        }
    }

    #[test]
    fn snapshot_reports_a_truncated_catalog_before_any_repair() {
        let whole = tagged(TAG, &[&[0, 0]]);
        let mut torn = whole.clone();
        torn.extend_from_slice(&10u32.to_le_bytes());
        torn.extend_from_slice(&[1, 1, 0]);
        let mut bad_body = whole.clone();
        bad_body.extend_from_slice(&2u32.to_le_bytes());
        bad_body.extend_from_slice(&[1, 255]);
        for (file, entries, valid) in [
            (torn, 1, whole.len()),
            (bad_body, 1, whole.len()),
            (b"VICPSOS0\x02\0\0\0\0\0".to_vec(), 0, 0),
            (TAG[..5].to_vec(), 0, 0),
        ] {
            let (scanned, scanned_valid) = scan_listed_strict(&file);
            assert_eq!((scanned.len(), scanned_valid), (entries, valid as u64));
            let snap = parse_catalog_snapshot(Some(&file), None, None, None);
            assert_eq!(snap.entries.len(), entries);
            assert_eq!(
                snap.defects,
                [CatalogDefect::TruncatedCatalog { valid_bytes: valid as u64, file_bytes: file.len() as u64 }]
            );
        }
    }

    #[test]
    fn snapshot_reports_a_truncated_shader_store_suffix() {
        let catalog = tagged(TAG, &[&[0, 0]]);
        let whole = tagged(SHADERS_TAG, &[b"one container"]);
        let mut torn = whole.clone();
        torn.extend_from_slice(&64u32.to_le_bytes());
        torn.push(7);
        for (file, valid) in [(torn, whole.len()), (b"VICPSHD0".to_vec(), 0), (vec![1, 2], 0)] {
            assert_eq!(ListedShaders::scan_strict(&file).1, valid as u64);
            let snap = parse_catalog_snapshot(Some(&catalog), Some(&file), None, None);
            assert_eq!(
                snap.defects,
                [CatalogDefect::TruncatedShaders { valid_bytes: valid as u64, file_bytes: file.len() as u64 }]
            );
        }
        assert!(parse_catalog_snapshot(Some(&catalog), Some(&[]), None, None).defects.is_empty());
    }

    #[test]
    fn snapshot_reports_malformed_key_lines_and_keeps_valid_keys() {
        let catalog = tagged(TAG, &[&[0, 0]]);
        let key = "0123456789abcdef".repeat(2);
        let drawn = format!("{key}\nnot a key\n\n   \n{key}0\r\n\u{fffd}\n0123");
        let quads = format!(" {key} \n{}z\n", &key[..31]);
        let snap = parse_catalog_snapshot(Some(&catalog), None, Some(&drawn), Some(&quads));
        assert_eq!(snap.drawn, HashSet::from([key.clone()]));
        assert_eq!(snap.quads, HashSet::from([key.clone()]));
        assert_eq!(
            snap.defects,
            [
                CatalogDefect::MalformedDrawnKey { line: 2, raw: "not a key".into() },
                CatalogDefect::MalformedDrawnKey { line: 5, raw: format!("{key}0") },
                CatalogDefect::MalformedDrawnKey { line: 6, raw: "\u{fffd}".into() },
                CatalogDefect::MalformedDrawnKey { line: 7, raw: "0123".into() },
                CatalogDefect::MalformedQuadKey { line: 2, raw: format!("{}z", &key[..31]) },
            ]
        );
    }

    #[test]
    fn snapshot_digest_is_deterministic_and_covers_every_input() {
        let catalog = tagged(TAG, &[&[0, 0]]);
        let shaders = tagged(SHADERS_TAG, &[b"c"]);
        let key = "f".repeat(32);
        let digest = |c: Option<&[u8]>, s: Option<&[u8]>, d: Option<&str>, q: Option<&str>| {
            parse_catalog_snapshot(c, s, d, q).digest
        };
        let base = digest(Some(&catalog), Some(&shaders), Some(&key), Some(""));
        assert_eq!(base, digest(Some(&catalog), Some(&shaders), Some(&key), Some("")));
        let mut other_catalog = catalog.clone();
        other_catalog.extend_from_slice(&tagged(TAG, &[&[0, 0]])[8..]);
        let variants = [
            digest(Some(&other_catalog), Some(&shaders), Some(&key), Some("")),
            digest(Some(&catalog), Some(&tagged(SHADERS_TAG, &[b"d"])), Some(&key), Some("")),
            digest(Some(&catalog), Some(&shaders), Some(""), Some("")),
            digest(Some(&catalog), Some(&shaders), Some(&key), Some(&key)),
            digest(Some(&catalog), Some(&shaders), Some(&key), None),
            digest(Some(&catalog), None, Some(&key), Some("")),
            digest(Some(&catalog), Some(&shaders), Some(""), Some(&key)),
        ];
        for (i, v) in variants.iter().enumerate() {
            assert_ne!(*v, base, "variant {i}");
        }
        assert_ne!(variants[2], variants[6], "drawn and quads text are not interchangeable");
    }

    #[test]
    fn snapshot_hashes_raw_key_bytes_and_rejects_invalid_utf8() {
        let catalog = tagged(TAG, &[&[0, 0]]);
        let key = "c".repeat(32);
        let [one, two] = [b"\xff\n".to_vec(), b"\xfe\n".to_vec()];
        assert_eq!(String::from_utf8_lossy(&one), String::from_utf8_lossy(&two));
        let valid = format!("{key}\n").into_bytes();
        let mut invalid_with_key = valid.clone();
        invalid_with_key.extend_from_slice(&one);
        let defect = |drawn: bool| {
            let raw = INVALID_UTF8.to_owned();
            if drawn { CatalogDefect::MalformedDrawnKey { line: 0, raw } } else { CatalogDefect::MalformedQuadKey { line: 0, raw } }
        };
        for drawn in [true, false] {
            let snap = |bytes: &[u8]| {
                let (d, q) = if drawn { (Some(bytes), None) } else { (None, Some(bytes)) };
                parse_catalog_snapshot_bytes(Some(&catalog), None, d, q)
            };
            let (a, b, c) = (snap(&one), snap(&two), snap(&invalid_with_key));
            assert_ne!(a.digest, b.digest, "drawn={drawn}");
            assert_ne!(a.digest, c.digest, "drawn={drawn}");
            for s in [&a, &b, &c] {
                assert_eq!(s.defects, [defect(drawn)], "drawn={drawn}");
                assert!(s.drawn.is_empty() && s.quads.is_empty(), "drawn={drawn}");
            }
            let clean = snap(&valid);
            assert!(clean.defects.is_empty());
            assert_eq!(if drawn { &clean.drawn } else { &clean.quads }, &HashSet::from([key.clone()]));
            let text = std::str::from_utf8(&valid).unwrap();
            let (d, q) = if drawn { (Some(text), None) } else { (None, Some(text)) };
            assert_eq!(parse_catalog_snapshot(Some(&catalog), None, d, q).digest, clean.digest);
        }
    }

    #[test]
    fn loading_the_snapshot_reads_key_files_as_raw_bytes() {
        let scratch = registration_tests::TestDir::new();
        let dir = &scratch.0;
        let catalog = tagged(TAG, &[&[0, 0]]);
        std::fs::write(dir.join(FILE), &catalog).unwrap();
        let mut digests = Vec::new();
        for bytes in [b"\xff\n".as_slice(), b"\xfe\n"] {
            std::fs::write(dir.join(DRAWN_FILE), bytes).unwrap();
            std::fs::write(dir.join(QUADS_FILE), bytes).unwrap();
            let (snap, _) = load_catalog_snapshot_from(Some(dir));
            let raw = || INVALID_UTF8.to_owned();
            assert_eq!(
                snap.defects,
                [CatalogDefect::MalformedDrawnKey { line: 0, raw: raw() }, CatalogDefect::MalformedQuadKey { line: 0, raw: raw() }]
            );
            digests.push(snap.digest);
        }
        assert_ne!(digests[0], digests[1]);
    }

    #[test]
    #[ignore = "offline timing: VSV_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_listed_shader_resolution() {
        use std::time::Instant;
        let Some(dir) = std::env::var_os("VSV_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let recipes = parse(&std::fs::read(dir.join(FILE)).unwrap()).0;
        let bytes = std::fs::read(dir.join(SHADERS_FILE)).unwrap();
        let mut expected = None;
        for fast in [false, true, true, false] {
            let began = Instant::now();
            let mut stored = ListedShaders::new(&bytes);
            let mut used = 0;
            let mut fingerprint = blake3::Hasher::new();
            for r in &recipes {
                for (stage, short) in &r.shaders {
                    let s = if fast { stored.resolve(stage, short).unwrap() }
                        else { super::super::shader(stage, stored.entries.get(short).unwrap().1) };
                    fingerprint.update(s.stage.as_bytes());
                    fingerprint.update(s.hash.as_bytes());
                    used += 1;
                }
            }
            let digest = fingerprint.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
            println!("listed resolver cached={fast} records={} references={used} containers={} ms={:.2}", recipes.len(), stored.entries.len(), began.elapsed().as_secs_f64() * 1000.0);
        }
    }
}
