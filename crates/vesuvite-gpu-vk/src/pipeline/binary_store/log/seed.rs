//! The first content of a store that shares its graphics entries with another one: a clone of that store's data file under an index of its own.

use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::pipeline) struct Seeded {
    pub pipelines: usize,
    pub aliases: usize,
    /// Pipelines of kinds the new store does not take, and the aliases that name them.
    pub left_out: usize,
    pub unreadable: usize,
}

/// What a start does with a store that has its graphics entries from another.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::pipeline) struct Start {
    /// What was taken over now.
    pub seeded: Option<Seeded>,
    /// The store as it was before, set aside: what an earlier start put into it where it could not be seeded. To be merged into the seeded one ([`merged`]).
    pub before: Option<PathBuf>,
}

/// Beside a store that was opened without its seed: why. As long as it stands, every start tries again.
fn unseeded(root: &Path) -> PathBuf {
    root.with_extension("unseeded")
}

/// Notes that the store at `to` begins without its seed, for the next start.
pub(in crate::pipeline) fn note_unseeded(dir: &Path, to: StoreFingerprint, why: &dyn std::fmt::Display) -> io::Result<()> {
    let note = unseeded(&store_root(dir, to));
    if let Some(parent) = note.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(note, format!("{why}\n"))
}

/// The store that was set aside is in the seeded one now: it and the note go.
pub(in crate::pipeline) fn merged(dir: &Path, to: StoreFingerprint, before: &Path) -> io::Result<()> {
    std::fs::remove_dir_all(before)?;
    match std::fs::remove_file(unseeded(&store_root(dir, to))) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Shares the blocks of `from` with a new file `to`; a full copy of 20 GB is not a fallback anyone asked for.
#[cfg(target_os = "linux")]
fn share_blocks(from: &File, to: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    match unsafe { libc::ioctl(to.as_raw_fd(), libc::FICLONE, from.as_raw_fd()) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

#[cfg(not(target_os = "linux"))]
fn share_blocks(_from: &File, _to: &File) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "sharing the blocks of a file is written for Linux only"))
}

fn index_records(index: &StoreIndex, kinds: &HashMap<ContentKey, u8>, dat: &File, keep: impl Fn(StoredKind) -> bool) -> (Vec<u8>, Seeded) {
    let mut done = Seeded::default();
    let mut out = Vec::with_capacity((index.shared_blobs.len() + index.pipelines.len() + index.aliases.len()) * RECORD_LEN);
    let mut put = |key: &[u8; 32], loc: EntryLoc, kind, stored| {
        out.extend_from_slice(&encode_record(key, loc.dat_offset, loc.dat_len, loc.payload_crc, kind, stored));
    };
    for (hash, &loc) in &index.shared_blobs {
        put(hash, loc, RecordKind::SharedBlob, 0);
    }
    let kept = |key: &ContentKey| kinds.get(key).copied().filter(|&kind| StoredKind::from_u8(kind).is_some_and(&keep));
    for (key, &loc) in &index.pipelines {
        match kept(key) {
            Some(kind) => {
                put(&key.0, loc, RecordKind::Pipeline, kind);
                done.pipelines += 1;
            }
            None => done.left_out += 1,
        }
    }
    let mut aliases: Vec<_> = index.aliases.iter().collect();
    aliases.sort_unstable_by_key(|(_, loc)| loc.dat_offset);
    for (alias, &loc) in aliases {
        match read_verified_payload(dat, loc).and_then(|payload| decode_alias_payload(&payload)) {
            Ok(rec) if rec.content.iter().all(|key| kept(key).is_some()) => {
                put(&alias.0, loc, RecordKind::Alias, 0);
                done.aliases += 1;
            }
            Ok(_) => done.left_out += 1,
            Err(_) => done.unreadable += 1,
        }
    }
    (out, done)
}

/// Makes the store of `to` from that of `from` in the same folder, with the kinds `keep` takes. Nothing where there is nothing to start from, or where `to` exists already and was not opened without its seed.
pub(in crate::pipeline) fn seed_store(
    dir: &Path,
    from: StoreFingerprint,
    to: StoreFingerprint,
    keep: impl Fn(StoredKind) -> bool,
) -> io::Result<Start> {
    let (source, root) = (store_root(dir, from), store_root(dir, to));
    let there = root.join(IDX_FILE).exists() || root.join(DAT_FILE).exists();
    let aside = root.with_extension("before");
    if there && aside.exists() {
        // An earlier start seeded it and was cut off before the merge.
        return Ok(Start { seeded: None, before: Some(aside) });
    }
    if there && !unseeded(&root).exists() || !source.join(IDX_FILE).is_file() {
        return Ok(Start::default());
    }
    let _ours = StoreLock::try_lock(&lock_path_for(&root)?)?;
    let _theirs = StoreLock::try_lock(&lock_path_for(&source)?)?;
    let (idx, dat) = (File::open(source.join(IDX_FILE))?, File::open(source.join(DAT_FILE))?);
    if !headers_valid(&idx, &dat, &from)? {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("the store at {} is not of this driver and device", source.display())));
    }
    let making = root.with_extension("seeding");
    if making.exists() {
        std::fs::remove_dir_all(&making)?;
    }
    std::fs::create_dir_all(&making)?;
    let made = (|| {
        // First what a file system may refuse.
        let new_dat = OpenOptions::new().read(true).write(true).create_new(true).open(making.join(DAT_FILE))?;
        share_blocks(&dat, &new_dat)?;
        let (index, kinds, _, _) = scan_index_detailed(&idx, &dat, false)?;
        let header = encode_header(&to, now_unix_secs());
        pwrite_all(&new_dat, 0, &header)?;
        let (records, done) = index_records(&index, &kinds, &dat, keep);
        let new_idx = OpenOptions::new().write(true).create_new(true).open(making.join(IDX_FILE))?;
        pwrite_all(&new_idx, 0, &header)?;
        pwrite_all(&new_idx, HEADER_LEN as u64, &records)?;
        new_dat.sync_all()?;
        new_idx.sync_all()?;
        if there {
            std::fs::rename(&root, &aside)?;
        } else if root.exists() {
            std::fs::remove_dir(&root)?;
        }
        if let Err(e) = std::fs::rename(&making, &root) {
            if there {
                std::fs::rename(&aside, &root)?;
            }
            return Err(e);
        }
        if !aside.exists() {
            // Nothing is left to merge.
            let _ = std::fs::remove_file(unseeded(&root));
        }
        Ok(Start { seeded: Some(done), before: aside.exists().then_some(aside.clone()) })
    })();
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&making);
    }
    made
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin(tag: u8, len: usize) -> CapturedBinary {
        CapturedBinary { key_size: 16, key: [tag; KEY_LEN], data: vec![tag; len] }
    }

    #[test]
    fn a_seeded_store_holds_the_graphics_entries_and_no_trace_of_compute() {
        // Beside the test program, because the temporary folder may be a file system that cannot share blocks.
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!("vesuvite-seed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (from, to) = (StoreFingerprint([1; 32]), StoreFingerprint([2; 32]));
        let (mono, compute) = (ContentKey([3; 32]), ContentKey([4; 32]));
        let shared = bin(5, SHARED_BLOB_MIN_BYTES + 1);
        assert_eq!(seed_store(&dir, from, to, |_| true).unwrap(), Start::default(), "nothing to start from");
        {
            let store = PipelineBinaryStore::open(&dir, from).unwrap();
            store.put(&mono, StoredKind::Monolithic, std::slice::from_ref(&shared), b"m").unwrap();
            store.put(&compute, StoredKind::Compute, &[bin(6, 40)], b"c").unwrap();
            for (alias, keys) in [(7, vec![mono]), (8, vec![compute]), (9, vec![mono, compute])] {
                assert!(store.put_alias(&AliasKey([alias; 32]), &keys, &[alias]).unwrap());
            }
            store.sync().unwrap();
            store.close();
        }
        let keep = |kind| kind != StoredKind::Compute;
        match seed_store(&dir, from, to, keep) {
            Ok(done) => assert_eq!(done, Start { seeded: Some(Seeded { pipelines: 1, aliases: 1, left_out: 3, unreadable: 0 }), before: None }),
            Err(e) => {
                assert!(!store_root(&dir, to).exists(), "a refused seed leaves nothing behind");
                panic!("the build folder's file system cannot share blocks, NOTHING CHECKED: {e}");
            }
        }
        assert_eq!(seed_store(&dir, from, to, keep).unwrap(), Start::default(), "the second start leaves the store alone");
        let store = PipelineBinaryStore::open(&dir, to).unwrap();
        assert!(!store.is_read_only());
        assert_eq!(store.get(&mono).unwrap(), StoreEntry { binaries: vec![shared], sidecar: b"m".to_vec() });
        assert!(!store.contains(&compute));
        assert_eq!(store.alias(&AliasKey([7; 32])).unwrap().content, [mono]);
        assert!(store.alias(&AliasKey([8; 32])).is_none() && store.alias(&AliasKey([9; 32])).is_none());
        store.put(&compute, StoredKind::ComputeObject, &[bin(6, 60)], &[]).unwrap();
        store.sync().unwrap();
        store.close();
        drop(store);
        let source = PipelineBinaryStore::open(&dir, from).unwrap();
        assert_eq!(source.get(&compute).unwrap().binaries, [bin(6, 40)], "the first store is untouched");
        drop(source);
        let again = PipelineBinaryStore::open(&dir, to).unwrap();
        assert_eq!(again.get(&compute).unwrap().binaries, [bin(6, 60)]);
        drop(again);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The first start finds the other store in use, begins empty and stores something; the next one takes the graphics entries over and keeps that.
    #[test]
    fn a_seed_that_failed_is_tried_again_and_loses_nothing() {
        let dir = std::env::current_exe().unwrap().parent().unwrap().join(format!("vesuvite-seed-again-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (from, to) = (StoreFingerprint([1; 32]), StoreFingerprint([2; 32]));
        let (mono, object) = (ContentKey([3; 32]), ContentKey([4; 32]));
        let store = PipelineBinaryStore::open(&dir, from).unwrap();
        store.put(&mono, StoredKind::Monolithic, &[bin(5, 50)], b"m").unwrap();
        store.sync().unwrap();
        let keep = |kind| kind != StoredKind::Compute;
        let why = seed_store(&dir, from, to, keep).expect_err("the first store is open");
        note_unseeded(&dir, to, &why).unwrap();
        store.close();
        drop(store);
        let empty = PipelineBinaryStore::open(&dir, to).unwrap();
        empty.put(&object, StoredKind::ComputeObject, &[bin(6, 60)], &[]).unwrap();
        empty.sync().unwrap();
        empty.close();
        drop(empty);

        let start = seed_store(&dir, from, to, keep).expect("the build folder's file system shares blocks");
        let before = start.before.clone().expect("the store as it was");
        assert_eq!(start.seeded.map(|done| done.pipelines), Some(1));
        assert_eq!(seed_store(&dir, from, to, keep).unwrap(), Start { seeded: None, before: Some(before.clone()) }, "cut off before the merge");
        let store = PipelineBinaryStore::open(&dir, to).unwrap();
        store.merge_from_shards(std::slice::from_ref(&before)).unwrap();
        merged(&dir, to, &before).unwrap();
        assert!(store.contains(&mono) && store.contains(&object));
        store.close();
        drop(store);
        assert_eq!(seed_store(&dir, from, to, keep).unwrap(), Start::default(), "and no start after that looks again");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
