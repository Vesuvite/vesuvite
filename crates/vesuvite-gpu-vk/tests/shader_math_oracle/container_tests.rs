//! CPU tests of the console container wrapper.

use super::container::*;


fn stored_blocks(z: &[u8]) -> (Vec<(bool, usize)>, Vec<u8>) {
    let (mut at, mut blocks, mut data) = (2, Vec::new(), Vec::new());
    loop {
        let last = z[at] == 1;
        let n = usize::from(u16::from_le_bytes([z[at + 1], z[at + 2]]));
        assert_eq!(u16::from_le_bytes([z[at + 3], z[at + 4]]), !(n as u16));
        data.extend_from_slice(&z[at + 5..at + 5 + n]);
        blocks.push((last, n));
        at += 5 + n;
        if last {
            assert_eq!(z[at..], adler32(&data).to_be_bytes());
            return (blocks, data);
        }
    }
}

#[test]
fn zlib_stored_splits_large_payloads_into_final_flagged_blocks() {
    let big: Vec<u8> = (0..150_000u32).map(|i| (i * 7) as u8).collect();
    let (blocks, data) = stored_blocks(&zlib_stored(&big));
    assert_eq!(blocks, [(false, 0xffff), (false, 0xffff), (true, 150_000 - 2 * 0xffff)]);
    assert_eq!(data, big);
    assert_eq!(stored_blocks(&zlib_stored(&[])).0, [(true, 0)]);
    assert_eq!(stored_blocks(&zlib_stored(&[0; 0xffff])).0, [(true, 0xffff)]);
}

#[test]
fn sig_part_lays_out_rows_then_names() {
    let part = sig_part(&[SigRow { name: "A", sys_val: 1, comp: 3, reg: 2, mask: 0x0f }]);
    assert_eq!(u32::from_le_bytes(part[0..4].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(part[4..8].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(part[12..16].try_into().unwrap()), 40);
    assert_eq!(&part[40..], b"A\0");
}
