use std::path::Path;

use super::super::{BlobPutOutcome, BlobStore};
use super::*;
use crate::reader::{ReadError, read_capture_bytes, read_capture_strict_bytes, validate_pipeline_inputs_with_store};
use crate::v1::{self, BindingSourceKind, Capture, DispatchKind, FORMAT, FORMAT_PIECES, ResourceKind, ShaderStageKind};
use crate::writer::CaptureWriter;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("veprof_pieces_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Self(dir)
    }

    fn bytes(&self) -> u64 {
        let of = |dir: &Path| fs::read_dir(dir).map(|all| all.map(|one| one.unwrap()).collect::<Vec<_>>()).unwrap_or_default();
        of(&self.0).iter().flat_map(|shard| of(&shard.path())).map(|file| file.metadata().unwrap().len()).sum()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Bytes that repeat in no piece and cannot be packed.
fn noise(len: usize, mut x: u64) -> Vec<u8> {
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x.to_le_bytes()
    };
    (0..len.div_ceil(8)).flat_map(|_| next()).take(len).collect()
}

/// A heap most of which nobody wrote, whose last piece is a short one.
fn heap() -> Vec<u8> {
    let mut heap = noise(PIECE_BYTES * 3, 7);
    heap.resize(PIECE_BYTES * 40 + 100, 0);
    heap
}

#[test]
fn a_large_blob_costs_its_new_pieces_and_comes_back_whole() {
    let folder = Folder::new("whole");
    let store = BlobStore::new(&folder.0);
    let first = heap();
    let mut second = first.clone();
    second[PIECE_BYTES + 5] ^= 1;
    let one = store.store(&first).unwrap();
    assert_eq!((one.sha256, one.outcome()), (content_hash(&first), BlobPutOutcome::Written));
    assert_eq!(one.grew, folder.bytes(), "what it says it wrote is what lies there");
    assert!(one.grew < 4 * PIECE_BYTES as u64, "three pieces of noise and next to nothing for the rest: {}", one.grew);
    let two = store.store(&second).unwrap();
    assert!(two.grew < 2 * PIECE_BYTES as u64 && two.grew > PIECE_BYTES as u64, "one new piece: {}", two.grew);
    assert_eq!(one.grew + two.grew, folder.bytes());
    assert_eq!((store.store(&first).unwrap().grew, store.put(&two.sha256, &second).unwrap()), (0, BlobPutOutcome::AlreadyPresent));
    for (blob, bytes) in [(one, &first), (two, &second)] {
        let len = bytes.len() as u64;
        assert_eq!(store.stat(&blob.sha256).unwrap(), Some(len));
        assert!(store.get_verified(&blob.sha256, len).unwrap() == *bytes);
        assert!(matches!(store.get_verified(&blob.sha256, len + 1), Err(ReadError::InvalidBlob { .. })), "another length");
    }
    assert!(!store.sharded_path(&one.sha256).exists());
}

#[test]
fn a_blob_an_older_recording_stored_whole_is_read_and_left_as_it_is() {
    let folder = Folder::new("older");
    let store = BlobStore::new(&folder.0);
    let heap = heap();
    let hash = content_hash(&heap);
    let path = store.sharded_path(&hash);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, &heap).unwrap();
    assert!(store.get_verified(&hash, heap.len() as u64).unwrap() == heap);
    assert_eq!((store.store(&heap).unwrap().grew, folder.bytes()), (0, heap.len() as u64));
    let small = store.store(&[5; 4096]).unwrap();
    assert!(small.grew == 4096 && store.sharded_path(&small.sha256).is_file(), "below a MiB blobs lie whole as before");
}

/// A capture of one dispatch for each list of blobs, which it reads.
fn capture(draws: &[&[(Hash, u64)]]) -> Capture {
    let stage = ShaderStageKind::Compute as i32;
    let bound = |&(hash, len): &(Hash, u64)| v1::BoundResourceInput { stage, source: BindingSourceKind::TableSrv as i32, resource_kind: ResourceKind::Buffer as i32, byte_len: len, blob_sha256: hash.to_vec(), ..Default::default() };
    let sample = |(at, blobs): (usize, &&[(Hash, u64)])| v1::PipelineInputSample {
        pipeline_id: 70 + at as u64,
        dispatch_kind: DispatchKind::Dispatch as i32,
        dispatch_args: vec![1, 1, 1],
        pass_captured_bytes: 1,
        stages: vec![v1::StageInputSnapshot { stage, shader_hash_id: 1, ..Default::default() }],
        bindings: blobs.iter().map(bound).collect(),
        ..Default::default()
    };
    Capture { format: FORMAT_PIECES, strings: vec![v1::StringEntry { id: 1, value: "feed".into() }], pipeline_inputs: draws.iter().enumerate().map(sample).collect(), ..Default::default() }
}

#[test]
fn a_damaged_piece_names_every_draw_it_spoils() {
    let folder = Folder::new("damaged");
    let store = BlobStore::new(&folder.0);
    let first = heap();
    let mut second = first.clone();
    second[PIECE_BYTES + 5] ^= 1;
    let mut other = first.clone();
    other[5] ^= 1;
    let [a, b, c] = [&first, &second, &other].map(|bytes| (store.store(bytes).unwrap().sha256, bytes.len() as u64));
    let small = (store.store(&[5; 64]).unwrap().sha256, 64);
    let capture = capture(&[&[a, small], &[b], &[small], &[c]]);
    let read = |blob: &(Hash, u64)| validate_pipeline_inputs_with_store(&capture, Some(store.clone())).expect("nothing is read yet").read_blob(&blob.0).map(|bytes| bytes.expect("known").into_owned());
    assert!(read(&a).unwrap() == first);
    // The first piece is of the first two alone.
    let piece = store.piece_path(&content_hash(&first[..PIECE_BYTES]));
    let good = fs::read(&piece).unwrap();
    let mut wrong = good.clone();
    let last = wrong.len() - 9;
    wrong[last] ^= 1;
    for (damage, says) in [(Some(wrong), "is damaged"), (Some(good[..100].to_vec()), "is damaged"), (None, "is missing")] {
        match damage {
            Some(bytes) => fs::write(&piece, bytes).unwrap(),
            None => fs::remove_file(&piece).unwrap(),
        }
        let said = read(&a).expect_err("not all of it is there").to_string();
        assert!(said.contains(says) && said.contains("bytes 0 to 262144") && said.contains("1 damaged piece(s) spoil 2 sample(s): 0 (pipeline 70), 1 (pipeline 71)"), "{said}");
        assert!(read(&c).unwrap() == other && read(&small).unwrap() == [5; 64], "the others are whole");
    }
    assert!(store.store(&first).unwrap().grew > 0 && read(&b).unwrap() == second, "a piece that went is put back by the next draw that has it");
}

#[test]
fn a_reader_that_does_not_know_a_format_says_so_and_this_one_knows_both() {
    let of = |writer: std::io::Result<CaptureWriter<Vec<u8>>>| read_capture_bytes(&writer.unwrap().finish().unwrap()).unwrap().capture.format;
    assert_eq!([of(CaptureWriter::new(Vec::new())), of(CaptureWriter::with_store(Vec::new()))], [FORMAT, FORMAT_PIECES]);
    // As a reader of the first format alone meets the second.
    let mut later = flate2::write::GzEncoder::new(Vec::new(), Compression::fast());
    later.write_all(&prost::Message::encode_to_vec(&Capture { format: FORMAT_PIECES + 1, ..Default::default() })).unwrap();
    let later = later.finish().unwrap();
    for refused in [read_capture_bytes(&later), read_capture_strict_bytes(&later)] {
        assert_eq!(refused.expect_err("unknown").to_string(), "unsupported veprof capture format version 3");
    }
}

#[test]
#[ignore = "times the storing of the files named in VSV_BLOB_COST"]
fn what_storing_costs() {
    let folder = Folder::new("cost");
    let store = BlobStore::new(&folder.0);
    for file in std::env::split_paths(&std::env::var_os("VSV_BLOB_COST").expect("VSV_BLOB_COST names files")) {
        let bytes = fs::read(&file).unwrap();
        let at = std::time::Instant::now();
        let stored = store.store(&bytes).unwrap();
        let wrote = at.elapsed();
        let at = std::time::Instant::now();
        assert!(store.get_verified(&stored.sha256, bytes.len() as u64).unwrap() == bytes);
        println!("{:.1} MiB: stored in {wrote:?} as {:.1} MiB, read in {:?}", bytes.len() as f64 / 1048576.0, stored.grew as f64 / 1048576.0, at.elapsed());
    }
}
