use vesuvite_core::faults::{FaultCounter, FaultKind};

use super::*;

static SHORT_OUTPUT: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dstorage", "short_output")
    .what("requests whose decoded or copied bytes did not fill the destination size exactly");
static PLAIN_SIZE_MISMATCH: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dstorage", "plain_size_mismatch")
    .what("uncompressed requests whose source size differs from the destination size");

/// Says why a request failed; its result.
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
pub(super) fn execute(
    request: &Request,
    file: Option<&FileHold>,
    into: Option<&Destination>,
) -> Result<Served, HRESULT> {
    let _zone = vesuvite_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size != request.destination_size {
            PLAIN_SIZE_MISMATCH.hit();
            return Err(fail(E_INVALIDARG, "plain source and destination sizes differ"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        let bytes = if options & MEMORY_SOURCE == 0 {
            let mut data = vec![0; size];
            read_into(request, file, &mut data).map_err(|hr| fail(hr, "reading the plain source"))?;
            Some(data)
        } else { None };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes { out.copy_from_slice(data); }
                else { read_into(request, file, out)?; }
                Ok(size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    let wanted = store::wanted(request, file_id(file));
    let stored = wanted
        .as_ref()
        .and_then(|w| stats::timed(Phase::Store, || w.get()))
        .filter(|stored| {
            let exact = stored.bytes().len() == size;
            if !exact {
                vesuvite_core::invariant_failed!(
                    "hle.dstorage",
                    "store_len",
                    "store hit len {} != expected {}",
                    stored.bytes().len(),
                    size
                );
            }
            exact
        });
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = vec![0; size];
            let n = unpacked_source(request, file, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out.copy_from_slice(bytes);
                Ok(size)
            })
        })?;
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, file, bc)?;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = unpack(request, bc, tables, &source, out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(out));
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
fn file_id(file: Option<&FileHold>) -> Option<&store::FileId> {
    file.and_then(|hold| hold.file().id.as_ref())
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(
    request: &Request,
    file: Option<&FileHold>,
    bc: u8,
) -> Result<Cow<'static, [u8]>, HRESULT> {
    let source = read_source(request, file).map_err(|hr| fail(request, hr, "reading the source"))?;
    if bc != 0 && request.options & ZLIB != 0 {
        let mut packed = vec![0; request.intermediate_size as usize];
        inflate(&source, &mut packed).map_err(|hr| fail(request, hr, "zlib"))?;
        return Ok(Cow::Owned(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || bcpack::decode(bc, source, out, tables))
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => inflate(source, out).map_err(|hr| fail(request, hr, "zlib")),
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written; a stream that does not end exactly at `out`'s length is invalid data.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = vesuvite_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // At `avail_out == 0` an empty stream looks like a full buffer, so a 1-byte scratch stands in and `written == out_len` is checked after.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written == out_len => Ok(written),
            Ok(zlib_rs::Status::StreamEnd) if written < out_len => {
                SHORT_OUTPUT.hit();
                tracing::debug!(written, out_len, "dstorage: zlib stream ends short of the destination");
                Err(INVALID_DATA)
            }
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables vesuvite ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request, file: Option<&FileHold>) -> Result<Cow<'static, [u8]>, HRESULT> {
    let _zone = vesuvite_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Cow::Borrowed(bytes));
    }
    let mut bytes = vec![0; size];
    read_into(request, file, &mut bytes)?;
    Ok(Cow::Owned(bytes))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, file: Option<&FileHold>, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = vesuvite_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, file, out))
}

fn read_from(request: &Request, file: Option<&FileHold>, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    let Some(file) = file else {
        return Err(E_INVALIDARG);
    };
    let file = &file.file().file;
    let mut done = 0;
    loop {
        if done == out.len() {
            break Ok(());
        }
        match crate::os::fs::file_read_at(file, &mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => break Err(from_win32(&error)),
        }
    }
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`vesuvite_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = vesuvite_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
            return fill(out).and_then(|n| exact(n, len));
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    let write = vesuvite_gpu::kernel_write_begins(request.destination as usize, len)
        .map_err(|_| fail(request, E_OUTOFMEMORY, "the destination's pages did not open"))?;
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    drop(write);
    done.and_then(|n| exact(n, len))
}

/// Whether `fill` produced exactly the destination's `len` bytes.
fn exact(n: usize, len: usize) -> Result<(), HRESULT> {
    if n == len {
        return Ok(());
    }
    SHORT_OUTPUT.hit();
    Err(INVALID_DATA)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deflate(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; data.len() + 64];
        let (done, rc) = zlib_rs::compress_slice(&mut out, data, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        done.to_vec()
    }

    fn request(options: u64, source: &[u8], destination: &mut [u8], intermediate_size: u32) -> Request {
        Request {
            options: options | MEMORY_SOURCE,
            destination: destination.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: destination.len() as u32,
            source: source.as_ptr().cast(),
            offset: 0,
            source_size: source.len() as u32,
            intermediate_size,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    #[test]
    fn exact_zlib_stream_writes_exact_bytes() {
        let data = *b"01234567";
        let packed = deflate(&data);
        let mut out = [0u8; 8];
        let req = request(ZLIB, &packed, &mut out, 0);
        assert!(matches!(execute(&req, None, Some(&Destination::Title)), Ok(Served::Decoded)));
        assert_eq!(out, data);
    }

    #[test]
    fn short_zlib_stream_is_invalid_data_and_counted() {
        let packed = deflate(b"01234");
        let mut out = [0u8; 8];
        let req = request(ZLIB, &packed, &mut out, 0);
        let before = SHORT_OUTPUT.get();
        let result = execute(&req, None, Some(&Destination::Title));
        assert_eq!(result.err(), Some(INVALID_DATA));
        assert!(SHORT_OUTPUT.get() > before);
    }

    #[test]
    fn overlong_zlib_stream_is_invalid_data() {
        let packed = deflate(b"0123456789ab");
        let mut out = [0u8; 8];
        let req = request(ZLIB, &packed, &mut out, 0);
        let result = execute(&req, None, Some(&Destination::Title));
        assert_eq!(result.err(), Some(INVALID_DATA));
    }

    #[test]
    fn zlib_before_bcpack_must_fill_the_intermediate_size() {
        let bc1 = 1 << 1;
        let mut out = [0u8; 8];
        let short = deflate(b"01234");
        let req = request(ZLIB | bc1, &short, &mut out, 8);
        let before = SHORT_OUTPUT.get();
        assert_eq!(unpacked_source(&req, None, 1).err(), Some(INVALID_DATA));
        assert!(SHORT_OUTPUT.get() > before);

        let exact = deflate(b"01234567");
        let req = request(ZLIB | bc1, &exact, &mut out, 8);
        let source = unpacked_source(&req, None, 1).expect("exact intermediate");
        assert_eq!(&*source, b"01234567");
    }

    #[test]
    fn plain_request_with_different_sizes_leaves_the_destination_untouched() {
        let source = [0x11u8; 16];
        let mut out = [0xEEu8; 32];
        let mut req = request(0, &source, &mut out, 0);
        let before = PLAIN_SIZE_MISMATCH.get();
        assert_eq!(execute(&req, None, Some(&Destination::Title)).err(), Some(E_INVALIDARG));
        assert!(PLAIN_SIZE_MISMATCH.get() > before);
        assert_eq!(out, [0xEEu8; 32]);

        let mut exact = [0xEEu8; 16];
        req = request(0, &source, &mut exact, 0);
        assert!(matches!(execute(&req, None, Some(&Destination::Title)), Ok(Served::Plain)));
        assert_eq!(exact, source);
    }

    #[test]
    fn into_destination_rejects_a_short_fill() {
        let mut out = [0u8; 8];
        let req = request(0, &[], &mut out, 0);
        let before = SHORT_OUTPUT.get();
        let result = into_destination(&req, Some(&Destination::Title), 8, |_| Ok(7));
        assert_eq!(result.err(), Some(INVALID_DATA));
        assert!(SHORT_OUTPUT.get() > before);
        assert!(into_destination(&req, Some(&Destination::Title), 8, |_| Ok(8)).is_ok());
    }
}
