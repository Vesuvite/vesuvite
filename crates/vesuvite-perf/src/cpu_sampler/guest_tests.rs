use super::*;

const PE: usize = 0x80;
const PDATA: usize = 0x400;
const UNWIND: u32 = 0x600;

struct FakeImage {
    bytes: Vec<u8>,
}

impl FakeImage {
    fn new(entries: &[(u32, u32, u32)]) -> Self {
        let mut image = Self {
            bytes: vec![0; 0x4000],
        };
        image.put(0, b"MZ");
        image.put(0x3c, &(PE as u32).to_le_bytes());
        image.put(PE, b"PE\0\0");
        image.put(PE + 4, &MACHINE_AMD64.to_le_bytes());
        image.put(PE + 20, &240u16.to_le_bytes());
        image.put(PE + 24, &MAGIC_PE32_PLUS.to_le_bytes());
        image.put(PE + 24 + 108, &16u32.to_le_bytes());
        image.directory(PDATA as u32, (entries.len() * ENTRY_BYTES) as u32);
        for (index, &(begin, end, unwind)) in entries.iter().enumerate() {
            image.entry(PDATA + index * ENTRY_BYTES, begin, end, unwind);
        }
        image
    }

    fn put(&mut self, at: usize, bytes: &[u8]) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn directory(&mut self, rva: u32, bytes: u32) {
        self.put(PE + 24 + 112 + 24, &rva.to_le_bytes());
        self.put(PE + 24 + 112 + 28, &bytes.to_le_bytes());
    }

    fn entry(&mut self, at: usize, begin: u32, end: u32, unwind: u32) {
        for (index, field) in [begin, end, unwind].into_iter().enumerate() {
            self.put(at + index * 4, &field.to_le_bytes());
        }
    }

    fn memory(&self) -> ImageMemory {
        ImageMemory {
            base: self.bytes.as_ptr() as usize,
            size: self.bytes.len(),
        }
    }

    fn load(&self) -> GuestFunctions {
        GuestFunctions::load(GuestImage {
            name: "title.exe".into(),
            memory: self.memory(),
            pdata: Some(find_pdata(self.memory()).unwrap()),
        })
    }
}

fn symbol(functions: &GuestFunctions, rva: u64) -> (u32, String) {
    let found = functions.function_at(functions.image.memory.base as u64 + rva);
    (found.rva, found.symbol)
}

#[test]
fn addresses_resolve_to_the_function_that_contains_them() {
    let image = FakeImage::new(&[
        (0x1000, 0x1080, UNWIND),
        (0x1100, 0x1200, UNWIND),
        (0, 0, 0),
    ]);
    let functions = image.load();
    assert_eq!(symbol(&functions, 0x1000), (0x1000, "sub_1000".into()));
    assert_eq!(symbol(&functions, 0x107f), (0x1000, "sub_1000".into()));
    assert_eq!(symbol(&functions, 0x11ff), (0x1100, "sub_1100".into()));
    assert_eq!(
        symbol(&functions, 0x1080),
        (0x1080, "leaf_near_1080".into())
    );
    assert_eq!(symbol(&functions, 0x0fff), (0, "title.exe+0x0".into()));
    assert_eq!(
        symbol(&functions, 0x3abc),
        (0x3000, "title.exe+0x3000".into())
    );
    let base = functions.image.memory.base as u64;
    assert!(functions.contains(base + 0x3fff) && !functions.contains(base + 0x4000));
    assert!(!functions.contains(base - 1));
}

#[test]
fn chained_fragments_belong_to_their_primary_function() {
    let mut image = FakeImage::new(&[
        (0x1000, 0x1080, UNWIND),
        (0x2000, 0x2040, UNWIND + 0x40),
        (0x2800, 0x2840, UNWIND + 0x80),
    ]);
    // One unwind code is padded to two slots, so the parent entry follows at +8.
    let chained = UNWIND as usize + 0x40;
    image.put(chained, &[1 | UNWIND_CHAINED << 3, 0, 1, 0]);
    image.entry(chained + 8, 0x1000, 0x1080, UNWIND);
    // This fragment names itself as its parent, a cycle that must end.
    let cyclic = UNWIND as usize + 0x80;
    image.put(cyclic, &[1 | UNWIND_CHAINED << 3, 0, 0, 0]);
    image.entry(cyclic + 4, 0x2800, 0x2840, UNWIND + 0x80);
    let functions = image.load();
    assert_eq!(symbol(&functions, 0x2010), (0x1000, "sub_1000".into()));
    assert_eq!(symbol(&functions, 0x2810), (0x2800, "sub_2800".into()));
}

#[test]
fn a_pdata_that_leaves_the_image_is_refused() {
    let mut image = FakeImage::new(&[(0x1000, 0x1080, UNWIND)]);
    let size = image.bytes.len() as u32;
    for (rva, bytes, words) in [
        (size - 12, 24, "outside"),
        (u32::MAX - 11, 24, "outside"),
        (size, 12, "outside"),
        (PDATA as u32, 13, "whole number"),
        (PDATA as u32, 0, "empty"),
        (0, 12, "empty"),
    ] {
        image.directory(rva, bytes);
        let error = find_pdata(image.memory()).unwrap_err();
        assert!(error.contains(words), "{rva:#x}+{bytes}: {error}");
    }
    image.directory(size - 12, 12);
    assert_eq!(find_pdata(image.memory()), Ok(size - 12..size));
}

#[test]
fn entries_that_leave_the_image_are_dropped() {
    let image = FakeImage::new(&[
        (0x1000, 0x1080, UNWIND),
        (0x1200, 0x1100, UNWIND),
        (0x3000, 0x9000, UNWIND),
    ]);
    let functions = image.load();
    assert_eq!(functions.entries.len(), 1);
    assert_eq!(symbol(&functions, 0x3abc).1, "title.exe+0x3000");
}

#[test]
fn malformed_headers_are_refused() {
    let whole = FakeImage::new(&[(0x1000, 0x1080, UNWIND)]);
    for (at, bytes) in [
        (0, &b"ZZ"[..]),
        (0x3c, &[0xff; 4]),
        (0x3c, &[0xf0, 0x3f, 0, 0]),
        (PE, b"NE\0\0"),
        (PE + 4, &[0x4c, 0x01]),
        (PE + 20, &[8, 0]),
        (PE + 24 + 108, &[3, 0, 0, 0]),
    ] {
        let mut image = FakeImage {
            bytes: whole.bytes.clone(),
        };
        image.put(at, bytes);
        assert!(find_pdata(image.memory()).is_err(), "patch at {at:#x}");
    }
    for size in [0, 1, 0x3e, PE, PE + 24 + 112] {
        let memory = ImageMemory {
            size,
            ..whole.memory()
        };
        assert!(find_pdata(memory).is_err(), "size {size:#x}");
    }
}

#[test]
fn unmapped_memory_is_an_error_and_not_a_fault() {
    // SAFETY: a fresh private reservation that nothing else uses.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            0x4000,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED);
    let memory = ImageMemory {
        base: base as usize,
        size: 0x4000,
    };
    assert!(find_pdata(memory).unwrap_err().contains("unreadable"));
    // SAFETY: unmaps exactly the reservation above.
    unsafe { libc::munmap(base, 0x4000) };
}

#[test]
fn a_pdata_range_larger_than_the_image_is_not_allocated() {
    let image = FakeImage::new(&[(0x1000, 0x1080, UNWIND)]);
    let error = image.memory().read_vec(0..u32::MAX).unwrap_err();
    assert!(error.contains("outside the image"), "{error}");
}
