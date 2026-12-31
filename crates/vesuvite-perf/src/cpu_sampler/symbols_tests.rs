use super::*;

fn libc_bytes() -> Vec<u8> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let path = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .find(|path| path.contains("libc.so") || path.contains("libc-"))
        .expect("the test binary links glibc");
    std::fs::read(path).unwrap()
}

fn libc_image() -> ElfImage {
    ElfImage::parse(&*libc_bytes()).unwrap()
}

#[test]
fn unwind_ranges_agree_with_the_symbols_of_the_system_libc() {
    let image = libc_image();
    assert!(!image.unwind.is_empty(), "glibc has an .eh_frame_hdr table");
    let (mut covered, mut same_start) = (0, 0);
    for function in image.functions.iter().filter(|f| f.end > f.start + 1) {
        let inside = function.start + (function.end - function.start) / 2;
        let after = image.unwind.partition_point(|range| range.start <= inside);
        let range = after.checked_sub(1).map(|index| &image.unwind[index]);
        if let Some(range) = range.filter(|range| range.contains(&inside)) {
            covered += 1;
            same_start += usize::from(range.start == function.start);
        }
    }
    let symbols = image.functions.len();
    assert!(
        covered > 1000 && covered * 10 > symbols * 9,
        "{covered} of {symbols} covered"
    );
    assert!(
        same_start * 100 > covered * 95,
        "{same_start} of {covered} starts agree"
    );
}

#[test]
fn exact_symbols_win_and_the_gaps_fall_to_the_unwind_table() {
    let mut image = libc_image();
    let start = image
        .functions
        .iter()
        .enumerate()
        .find(|(index, f)| image.found(f.start, Some(*index)).name.as_deref() == Some("qsort_r"))
        .map(|(_, f)| u64::from(f.start))
        .expect("glibc exports qsort_r");
    let found = image.function_at(start + 5).unwrap();
    assert_eq!(
        (found.offset, found.name.as_deref()),
        (start, Some("qsort_r"))
    );
    image.functions.clear();
    let found = image.function_at(start + 5).unwrap();
    assert_eq!((found.offset, found.name), (start, None));
    assert_eq!(image.function_at(u64::MAX / 2), None);
}

#[test]
fn nested_symbols_resolve_to_the_innermost_that_contains_the_address() {
    let symbol = |start, end, local, name: &'static str| Symbol {
        start,
        end,
        local,
        name: name.as_bytes(),
    };
    let (functions, names) = pack_functions(vec![
        symbol(140, 140, false, "label"),
        symbol(120, 130, true, "inner_alias"),
        symbol(120, 130, false, "inner"),
        symbol(100, 200, false, "outer"),
    ])
    .unwrap();
    let image = ElfImage {
        segments: Vec::new(),
        functions,
        names,
        unwind: Vec::new(),
        gap: None,
    };
    let name = |offset| image.function_at(offset)?.name;
    assert_eq!(name(125).as_deref(), Some("inner"));
    assert_eq!(name(135).as_deref(), Some("outer"));
    assert_eq!(name(150).as_deref(), Some("outer"));
    assert_eq!(name(99), None);
    assert_eq!(name(200), None);
}

#[test]
fn a_file_cut_short_anywhere_is_an_error_or_a_smaller_table() {
    let whole = libc_bytes();
    let functions = ElfImage::parse(&*whole).unwrap().functions.len();
    for sixteenths in 0..16 {
        let cut = &whole[..whole.len() * sixteenths / 16];
        if let Ok(image) = ElfImage::parse(cut) {
            assert!(image.functions.len() <= functions);
        }
    }
}

#[test]
fn rust_names_lose_their_mangling_and_hash() {
    assert_eq!(
        demangle(b"_ZN4core3ptr13drop_in_place17h0123456789abcdefE"),
        "core::ptr::drop_in_place"
    );
    assert_eq!(demangle(b"vkQueueSubmit2"), "vkQueueSubmit2");
}
