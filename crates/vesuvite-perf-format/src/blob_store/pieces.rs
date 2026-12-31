//! A blob of a MiB and more lies in the store as a list of pieces, each stored once and compressed: two draws of different frames read the same 174 MiB of the title's descriptor heap, of which the title wrote a part in between.
//!
//! `<blob hash>.pieces` holds [`MAGIC`], the blob's length and the hashes of its pieces in order, `<piece hash>.piece` a byte for its [`PLAIN`] or [`DEFLATED`] content. The blob keeps its own hash and length, which the recording names.

use std::collections::HashSet;
use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use super::BlobStore;
use crate::hash::{content_hash, format_hash_hex};

/// Blobs below this lie whole in a file of their own.
pub(super) const LEAST_BYTES: usize = 1 << 20;
const PIECE_BYTES: usize = 256 << 10;
const MAGIC: &[u8; 16] = b"veprof pieces 1\n";
const HEAD_BYTES: usize = MAGIC.len() + 8;
const PLAIN: u8 = 0;
const DEFLATED: u8 = 1;
const MOST_THREADS: usize = 8;

pub(super) type Hash = [u8; 32];

fn bad(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

/// What a list says.
pub(super) struct List {
    pub(super) len: u64,
    pub(super) pieces: Vec<Hash>,
}

impl List {
    fn parse(bytes: &[u8]) -> io::Result<Self> {
        let (head, hashes) = bytes.split_at_checked(HEAD_BYTES).filter(|(head, _)| head.starts_with(MAGIC)).ok_or_else(|| bad("a list of pieces without its head".into()))?;
        let len = u64::from_le_bytes(head[MAGIC.len()..].try_into().expect("8 bytes"));
        if !hashes.len().is_multiple_of(32) || (hashes.len() / 32) as u64 != len.div_ceil(PIECE_BYTES as u64) {
            return Err(bad(format!("a list of {} bytes of hashes for a blob of {len} bytes", hashes.len())));
        }
        Ok(Self { len, pieces: hashes.chunks_exact(32).map(|hash| hash.try_into().expect("32 bytes")).collect() })
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend(self.len.to_le_bytes());
        out.extend(self.pieces.iter().flatten());
        out
    }
}

fn pack(piece: &[u8]) -> io::Result<Vec<u8>> {
    let mut deflated = ZlibEncoder::new(vec![DEFLATED], Compression::fast());
    deflated.write_all(piece)?;
    let deflated = deflated.finish()?;
    Ok(if deflated.len() <= piece.len() { deflated } else { [&[PLAIN], piece].concat() })
}

fn unpack(stored: &[u8]) -> io::Result<Vec<u8>> {
    match stored.split_first() {
        Some((&PLAIN, piece)) => Ok(piece.to_vec()),
        Some((&DEFLATED, deflated)) => {
            let mut piece = Vec::with_capacity(PIECE_BYTES);
            // One byte more than a piece can have, so that a wrong one shows.
            ZlibDecoder::new(deflated).take(PIECE_BYTES as u64 + 1).read_to_end(&mut piece)?;
            Ok(piece)
        }
        _ => Err(bad("neither plain nor deflated".into())),
    }
}

impl BlobStore {
    fn beside(&self, hash: &Hash, kind: &str) -> PathBuf {
        let hex = format_hash_hex(hash);
        self.root.join(&hex[..2]).join(format!("{hex}.{kind}"))
    }

    pub(super) fn list_path(&self, blob: &Hash) -> PathBuf {
        self.beside(blob, "pieces")
    }

    pub(super) fn piece_path(&self, piece: &Hash) -> PathBuf {
        self.beside(piece, "piece")
    }

    /// The list of `blob`; `None` if it has none here.
    pub(super) fn list(&self, blob: &Hash) -> io::Result<Option<List>> {
        match fs::read(self.list_path(blob)) {
            Ok(bytes) => List::parse(&bytes).map(Some),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Stores `data`, whose hash is `blob`, and puts back pieces of it that went. The bytes written. On threads of its own while it runs; expects no thread of the title's.
    pub(super) fn put_pieces(&self, blob: &Hash, data: &[u8]) -> io::Result<u64> {
        let pieces: Vec<&[u8]> = data.chunks(PIECE_BYTES).collect();
        let (next, written) = (AtomicUsize::new(0), AtomicU64::new(0));
        // Most pieces of a heap are the same empty one: whoever meets a piece first stores it.
        let met: Mutex<HashSet<Hash>> = Mutex::default();
        let work = || -> io::Result<Vec<(usize, Hash)>> {
            let mut done = Vec::new();
            loop {
                let at = next.fetch_add(1, Relaxed);
                let Some(piece) = pieces.get(at) else { return Ok(done) };
                let hash = content_hash(piece);
                let path = self.piece_path(&hash);
                let first = met.lock().unwrap_or_else(|e| e.into_inner()).insert(hash);
                if first && !fs::metadata(&path).is_ok_and(|there| there.is_file() && there.len() > 1) {
                    let packed = pack(piece)?;
                    super::write_new(&path, &packed)?;
                    written.fetch_add(packed.len() as u64, Relaxed);
                }
                done.push((at, hash));
            }
        };
        let threads = std::thread::available_parallelism().map_or(1, usize::from).min(MOST_THREADS).min(pieces.len());
        let done = std::thread::scope(|scope| {
            let running: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
            running.into_iter().map(|one| one.join().expect("a thread that stores pieces panicked")).collect::<io::Result<Vec<_>>>()
        })?;
        let mut hashes = vec![[0; 32]; pieces.len()];
        done.into_iter().flatten().for_each(|(at, hash)| hashes[at] = hash);
        // Last, so that whoever finds a list finds its pieces.
        let list = List { len: data.len() as u64, pieces: hashes }.encode();
        let path = self.list_path(blob);
        if fs::read(&path).is_ok_and(|there| there == list) {
            return Ok(written.into_inner());
        }
        super::write_new(&path, &list)?;
        Ok(written.into_inner() + list.len() as u64)
    }

    /// Piece `at` of `list`, or what is wrong with it.
    fn piece(&self, list: &List, at: usize) -> Result<Vec<u8>, String> {
        let hash = &list.pieces[at];
        let begins = at as u64 * PIECE_BYTES as u64;
        let ends = list.len.min(begins + PIECE_BYTES as u64);
        let wrong = |why: String| format!("piece {} (bytes {begins} to {ends}) {why}", format_hash_hex(hash));
        let stored = fs::read(self.piece_path(hash)).map_err(|err| wrong(if err.kind() == io::ErrorKind::NotFound { "is missing".into() } else { format!("cannot be read: {err}") }))?;
        let piece = unpack(&stored).map_err(|err| wrong(format!("is damaged: {err}")))?;
        if piece.len() as u64 != ends - begins || content_hash(&piece) != *hash {
            return Err(wrong("is damaged: its bytes are not those of its hash".into()));
        }
        Ok(piece)
    }

    /// The blob of `list`, or the first thing wrong with it.
    pub(super) fn join_pieces(&self, list: &List) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        for at in 0..list.pieces.len() {
            out.extend(self.piece(list, at)?);
        }
        Ok(out)
    }

    /// The pieces of `blob` that are missing or damaged; none of one that lies whole.
    pub(crate) fn damaged_pieces(&self, blob: &Hash) -> Vec<Hash> {
        let Ok(Some(list)) = self.list(blob) else { return Vec::new() };
        (0..list.pieces.len()).filter(|&at| self.piece(&list, at).is_err()).map(|at| list.pieces[at]).collect()
    }

    /// Whether `blob` has one of `pieces`.
    pub(crate) fn has_any_of(&self, blob: &Hash, pieces: &[Hash]) -> bool {
        self.list(blob).is_ok_and(|list| list.is_some_and(|list| list.pieces.iter().any(|piece| pieces.contains(piece))))
    }
}

#[cfg(test)]
#[path = "pieces_tests.rs"]
mod tests;
