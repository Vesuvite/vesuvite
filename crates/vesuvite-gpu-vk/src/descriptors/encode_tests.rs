use vesuvite_gpu_abi::{BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BackendError};

use super::encode::{DESC_BYTES_MAX, DescBytes, DescEncoder, IMAGE_CACHE_MAX_BYTES, IMAGE_CACHE_WAYS, ImageDescCache};
use super::geometry::{SET0_BINDINGS, Set0Geometry};

/// One descriptor of each binding, one behind the other.
fn packed(desc_size: [u64; SET0_BINDINGS]) -> Set0Geometry {
    let mut end = 0;
    let offsets = desc_size.map(|size| {
        end += size;
        end - size
    });
    Set0Geometry::new(offsets, desc_size, [1; SET0_BINDINGS], end)
}

fn uniform_encoder() -> DescEncoder {
    DescEncoder::new(&packed([16; SET0_BINDINGS]), true, true).expect("sizes within the room")
}

#[test]
fn no_encoder_is_made_for_descriptors_above_its_room() {
    let mut size = [16u64; SET0_BINDINGS];
    let at_limit = packed(size);
    assert!(DescEncoder::new(&at_limit, true, true).is_ok());
    size[BIND_STORAGE_TEXEL as usize] = DESC_BYTES_MAX as u64;
    assert!(DescEncoder::new(&packed(size), true, true).is_ok());
    size[BIND_STORAGE_TEXEL as usize] = DESC_BYTES_MAX as u64 + 1;
    assert!(matches!(
        DescEncoder::new(&packed(size), true, true),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn desc_bytes_round_trips_full_width() {
    let src: Vec<u8> = (0..DESC_BYTES_MAX).map(|i| i as u8).collect();
    let d = DescBytes::from_slice(&src);
    assert_eq!(d.as_slice(), &src[..]);
    assert_eq!(DescBytes::from_slice(&[]).as_slice(), &[] as &[u8]);
}

fn pattern(image_raw: u64, view_raw: u64, binding: u32, len: usize) -> Vec<u8> {
    let seed = image_raw
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(view_raw.rotate_left(17))
        .wrapping_add(u64::from(binding) << 3);
    (0..len)
        .map(|i| (seed >> ((i % 8) * 8)) as u8 ^ i as u8)
        .collect()
}

fn image_id(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

#[test]
fn sampler_cache_counts_hits_and_preserves_bytes() {
    let encoder = uniform_encoder();
    let mut calls = 0;
    let mut get = |raw: u64| {
        encoder.lookup_or_encode_sampler(raw, 16, |dst| {
            calls += 1;
            dst.copy_from_slice(&pattern(raw, 0, 4, 16));
        })
    };
    let a = get(0x11);
    let b = get(0x22);
    let a2 = get(0x11);
    assert_eq!(a.as_slice(), &pattern(0x11, 0, 4, 16)[..]);
    assert_eq!(b.as_slice(), &pattern(0x22, 0, 4, 16)[..]);
    assert_eq!(a2.as_slice(), a.as_slice());
    assert_eq!(calls, 2);
    assert_eq!(encoder.cache_stats(), (1, 2, 0, 0));
}

#[test]
fn image_cache_hit_miss_and_fidelity() {
    let cache = ImageDescCache::new();
    let mut calls = 0;
    for _ in 0..3 {
        let got = cache.lookup_or_encode(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20, |dst| {
            calls += 1;
            dst.copy_from_slice(&pattern(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20));
        });
        assert_eq!(
            got.as_slice(),
            &pattern(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20)[..]
        );
    }
    assert_eq!(calls, 1);
    assert_eq!(cache.stats(), (2, 1));
}

#[test]
fn image_cache_is_aba_safe_across_generations() {
    let cache = ImageDescCache::new();
    let view = 0xDEAD;
    let enc = |generation: u32| {
        cache.lookup_or_encode(
            image_id(5, generation),
            view,
            BIND_SAMPLED_IMAGE,
            16,
            |dst| dst.fill(generation as u8),
        )
    };
    assert_eq!(enc(1).as_slice(), &[1; 16]);
    assert_eq!(enc(2).as_slice(), &[2; 16]);
    assert_eq!(enc(1).as_slice(), &[1; 16]);
    assert_eq!(cache.stats(), (1, 2));
}

#[test]
fn image_cache_separates_bindings_for_same_image_and_view() {
    let cache = ImageDescCache::new();
    let sampled = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |d| d.fill(0x11));
    let storage = cache.lookup_or_encode(1, 2, BIND_STORAGE_IMAGE, 16, |d| d.fill(0x22));
    assert_eq!(sampled.as_slice(), &[0x11; 16]);
    assert_eq!(storage.as_slice(), &[0x22; 16]);
    let again = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |_| panic!("must hit"));
    assert_eq!(again.as_slice(), &[0x11; 16]);
}

#[test]
fn image_cache_keys_on_descriptor_length() {
    let cache = ImageDescCache::new();
    cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |d| d.fill(0x11));
    let wider = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 24, |d| d.fill(0x33));
    assert_eq!(wider.as_slice(), &[0x33; 24]);
}

#[test]
fn image_cache_bypasses_oversized_descriptors() {
    let cache = ImageDescCache::new();
    let mut calls = 0;
    for len in [
        IMAGE_CACHE_MAX_BYTES,
        IMAGE_CACHE_MAX_BYTES + 1,
        DESC_BYTES_MAX,
    ] {
        for _ in 0..2 {
            let got = cache.lookup_or_encode(3, 4, BIND_STORAGE_IMAGE, len, |d| {
                calls += 1;
                d.fill(len as u8);
            });
            assert_eq!(got.as_slice(), vec![len as u8; len].as_slice());
        }
    }
    assert_eq!(calls, 5);
    assert_eq!(cache.stats(), (1, 5), "1 cold miss + 4 oversize encodes = 5 misses");
}

#[test]
fn cache_shards_count_every_lookup_including_oversize() {
    const THREADS: u64 = 40;
    const CACHED: u64 = 50;
    const OVERSIZE: u64 = 7;
    const SAMPLERS: u64 = 30;
    let encoder = uniform_encoder();
    let cache = ImageDescCache::new();
    std::thread::scope(|s| {
        for th in 0..THREADS {
            let (cache, encoder) = (&cache, &encoder);
            s.spawn(move || {
                for i in 0..CACHED {
                    cache.lookup_or_encode(image_id(th as u32, 1), 0x10 + i % 4, BIND_SAMPLED_IMAGE, 16, |d| d.fill(1));
                }
                for _ in 0..OVERSIZE {
                    cache.lookup_or_encode(image_id(th as u32, 1), 0x99, BIND_SAMPLED_IMAGE, IMAGE_CACHE_MAX_BYTES + 8, |d| d.fill(2));
                }
                for i in 0..SAMPLERS {
                    encoder.lookup_or_encode_sampler(0x500 + i % 3, 16, |d| d.fill(3));
                }
            });
        }
    });
    let (hits, misses) = cache.stats();
    assert_eq!(hits + misses, THREADS * (CACHED + OVERSIZE), "threads past the shard count still land every lookup");
    assert!(misses >= THREADS * OVERSIZE, "every oversize lookup is a miss");
    let (s_hits, s_misses, i_hits, i_misses) = encoder.cache_stats();
    assert_eq!(s_hits + s_misses, THREADS * SAMPLERS);
    assert!(s_misses >= 3 && s_hits > 0);
    assert_eq!((i_hits, i_misses), (0, 0), "the encoder's own image cache saw no lookup");
}

fn same_set_keys(count: usize) -> Vec<u64> {
    let set = ImageDescCache::set_index(1, 1, BIND_SAMPLED_IMAGE);
    let mut keys = Vec::new();
    let mut k = 0u64;
    while keys.len() < count {
        k += 1;
        if ImageDescCache::set_index(k, k, BIND_SAMPLED_IMAGE) == set {
            keys.push(k);
        }
    }
    keys
}

#[test]
fn four_keys_of_one_set_all_stay_cached() {
    let cache = ImageDescCache::new();
    let keys = same_set_keys(IMAGE_CACHE_WAYS);
    for &k in &keys {
        let got = cache.lookup_or_encode(k, k, BIND_SAMPLED_IMAGE, 16, |d| d.fill(k as u8));
        assert_eq!(got.as_slice(), &[k as u8; 16]);
    }
    for &k in keys.iter().rev() {
        let got = cache.lookup_or_encode(k, k, BIND_SAMPLED_IMAGE, 16, |_| panic!("must hit"));
        assert_eq!(got.as_slice(), &[k as u8; 16]);
    }
    assert_eq!(cache.stats(), (IMAGE_CACHE_WAYS as u64, IMAGE_CACHE_WAYS as u64));
}

#[test]
fn a_fifth_key_evicts_one_way_and_reencodes_correctly() {
    let cache = ImageDescCache::new();
    let keys = same_set_keys(IMAGE_CACHE_WAYS + 1);
    for &k in &keys {
        cache.lookup_or_encode(k, k, BIND_SAMPLED_IMAGE, 16, |d| d.fill(k as u8));
    }
    let mut encodes = 0;
    let mut probe = |k: u64| {
        let got = cache.lookup_or_encode(k, k, BIND_SAMPLED_IMAGE, 16, |d| {
            encodes += 1;
            d.fill(k as u8);
        });
        assert_eq!(got.as_slice(), &[k as u8; 16]);
    };
    probe(keys[IMAGE_CACHE_WAYS]);
    for &k in &keys[1..IMAGE_CACHE_WAYS] {
        probe(k);
    }
    probe(keys[0]);
    assert_eq!(encodes, 1, "only the evicted way's key is re-encoded");
}

#[test]
fn image_cache_concurrent_readers_and_writers_never_tear() {
    const THREADS: u64 = 16;
    const ITERS: u64 = 20_000;
    let cache = ImageDescCache::new();
    let colliding = same_set_keys(IMAGE_CACHE_WAYS + 2);
    std::thread::scope(|s| {
        for tid in 0..THREADS {
            let cache = &cache;
            let colliding = &colliding;
            s.spawn(move || {
                let mut x = tid.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                for _ in 0..ITERS {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let (image, view) = if x & 1 == 0 {
                        let k = colliding[(x >> 8) as usize % colliding.len()];
                        (k, k)
                    } else {
                        (
                            image_id((x >> 8) as u32 % 512, 1 + (x >> 40) as u32 % 3),
                            x >> 52,
                        )
                    };
                    let binding = if x & 2 == 0 {
                        BIND_SAMPLED_IMAGE
                    } else {
                        BIND_STORAGE_IMAGE
                    };
                    let len = if x & 4 == 0 { 16 } else { 64 };
                    let want = pattern(image, view, binding, len);
                    let got = cache
                        .lookup_or_encode(image, view, binding, len, |d| d.copy_from_slice(&want));
                    assert_eq!(got.as_slice(), &want[..]);
                }
            });
        }
    });
    let (hits, misses) = cache.stats();
    assert_eq!(hits + misses, THREADS * ITERS);
    assert!(hits > 0 && misses > 0);
}
