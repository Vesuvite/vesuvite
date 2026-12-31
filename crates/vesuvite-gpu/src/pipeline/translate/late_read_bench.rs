//! What reading one program's code back takes, on the real cache.

use std::path::{Path, PathBuf};

use vesuvite_shader::{CacheIdentity, HostKey, Validation};

use crate::shader_cache::{ExpectV2, read_spirv_bytes_from_path, reopen_v2};

/// `VSV_BENCH_SHADERS=<cache>/shaders/c2/p07`, `--ignored --nocapture`: only reads there.
#[test]
#[ignore = "reads this machine's shader cache"]
fn cost_of_a_late_read() {
    use std::os::fd::AsRawFd;
    let dir = std::env::var_os("VSV_BENCH_SHADERS").expect("VSV_BENCH_SHADERS names a folder of the cache");
    let mut files = Vec::new();
    let mut folders = vec![PathBuf::from(dir)];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap().flatten() {
            if entry.file_type().unwrap().is_dir() { folders.push(entry.path()) } else { files.push(entry.path()) }
        }
    }
    // The newest: older ones may be of another encoding.
    files.sort_by_cached_key(|f| std::cmp::Reverse(std::fs::metadata(f).and_then(|m| m.modified()).ok()));
    files.truncate(4_000);
    let some: Vec<PathBuf> = files.iter().step_by((files.len() / 400).max(1)).cloned().collect();
    // What the game asks for is what the entry was made for.
    let expect = |path: &Path| {
        let bytes = std::fs::read(path).ok()?;
        let len = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
        let id = CacheIdentity::decode(bytes.get(8..8 + len)?)?;
        let host = HostKey {
            device_uuid: id.device_uuid,
            pipeline_cache_uuid: id.pipeline_cache_uuid,
            vendor_id: id.vendor_id,
            driver_id: id.driver_id,
            driver_version: id.driver_version,
        };
        let expect = ExpectV2 {
            options: id.translation.options.clone(),
            host,
            build_digest: id.build_digest,
            input_digest: id.input_digest,
            features: Default::default(),
            validation: Validation::production(),
        };
        reopen_v2(&bytes, &expect).map(|(_, code, ..)| (expect, code.len()))
    };
    let read: Vec<_> = some.iter().filter_map(|p| Some((p, expect(p)?))).collect();
    println!("{} of {} files looked at are read, {:.0} KB of code each", read.len(), some.len(), read.iter().map(|(_, (_, n))| n).sum::<usize>() as f64 / 1e3 / read.len() as f64);
    assert!(!read.is_empty());
    for cold in [true, false] {
        let mut ms: Vec<f64> = read
            .iter()
            .map(|(path, (expect, _))| {
                if cold {
                    let file = std::fs::File::open(path).unwrap();
                    // SAFETY: a hint about a file of ours.
                    assert_eq!(unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) }, 0);
                }
                let began = std::time::Instant::now();
                assert!(read_spirv_bytes_from_path(path, expect).is_some());
                began.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        let at = |part: usize| ms[(ms.len() - 1) * part / 100];
        println!("{}: median {:.2} ms, 95 of 100 under {:.2}, most {:.2}", if cold { "file not in memory" } else { "file in memory" }, at(50), at(95), at(100));
    }
}
