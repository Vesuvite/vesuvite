//! Finds the title's script functions in its mapped image and refuses any that is not where this build has it.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/script_hook.rs`, GPL-3.0): a handler begins by
//! checking its argument count and, asked without one, registers its id (`mov rcx, id`) at the
//! target of the check's jump; so the id in `.text`, once, names the handler.

use vesuvite_game::hooks::{Native, NativeAddress};

const MOV_RCX: [u8; 2] = [0x48, 0xB9];

/// The handler of each of `natives` as an offset in `image`, or every one that is not as listed.
/// `functions` are the image's functions (begin, end), sorted.
pub(super) fn handlers(
    image: &[u8],
    text: std::ops::Range<usize>,
    functions: &[(u32, u32)],
    natives: &[NativeAddress],
) -> Result<[usize; Native::COUNT], String> {
    let mut sites = vec![Vec::new(); natives.len()];
    let code = image.get(text.clone()).ok_or("the code section lies outside the image")?;
    for at in memchr::memmem::find_iter(code, &MOV_RCX) {
        let Some(id) = code.get(at + 2..at + 10) else { break };
        let id = u64::from_le_bytes(id.try_into().unwrap_or_default());
        if let Some(n) = natives.iter().position(|n| n.id == id) {
            sites[n].push(text.start + at);
        }
    }
    let mut found = [0; Native::COUNT];
    let mut refused = Vec::new();
    for (native, sites) in natives.iter().zip(&sites) {
        match handler(image, functions, sites) {
            Ok(at) if at == native.rva => found[native.native as usize] = at,
            Ok(at) => refused.push(format!("{} is at title+{at:#x}, not title+{:#x}", native.name, native.rva)),
            Err(why) => refused.push(format!("{}: {why}", native.name)),
        }
    }
    if refused.is_empty() { Ok(found) } else { Err(refused.join("; ")) }
}

fn handler(image: &[u8], functions: &[(u32, u32)], sites: &[usize]) -> Result<usize, String> {
    let &[site] = sites else {
        return Err(format!("its id is in the code {} times, not once", sites.len()));
    };
    let next = functions.partition_point(|&(begin, _)| begin as usize <= site);
    let inside = next.checked_sub(1).map(|i| functions[i]).filter(|&(_, end)| site < end as usize);
    let (begin, _) = inside.ok_or_else(|| format!("its id at title+{site:#x} is in no function"))?;
    let begin = begin as usize;
    if !begins_as_handler(image, begin, site) {
        return Err(format!("title+{begin:#x} does not begin as a script function"));
    }
    Ok(begin)
}

/// `cmp dword [rcx+10h], 0`, maybe `mov r, rcx`, then `js` to `mov rax, [r]` three bytes before `site`.
fn begins_as_handler(image: &[u8], begin: usize, site: usize) -> bool {
    let Some(head) = image.get(begin..begin + 40) else { return false };
    (0..24).any(|k| {
        if head[k..k + 4] != [0x83, 0x79, 0x10, 0x00] {
            return false;
        }
        let moved = head[k + 4] == 0x48 && head[k + 5] == 0x89 && head[k + 6] & 0xF8 == 0xC8;
        let j = if moved { k + 7 } else { k + 4 };
        let target = match (head[j], head[j + 1]) {
            (0x78, near) => (begin + j + 2).wrapping_add_signed(isize::from(near as i8)),
            (0x0F, 0x88) => {
                let far = i32::from_le_bytes([head[j + 2], head[j + 3], head[j + 4], head[j + 5]]);
                (begin + j + 6).wrapping_add_signed(far as isize)
            }
            _ => return false,
        };
        target.checked_add(3) == Some(site) && image.get(target..target + 2) == Some(&[0x48, 0x8B][..])
    })
}

/// The functions `.pdata` lists: triples of begin, end and unwind data.
pub(super) fn functions(pdata: &[u8]) -> Vec<(u32, u32)> {
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let mut all: Vec<_> = pdata.chunks_exact(12).map(|e| (word(e), word(&e[4..]))).filter(|&(b, e)| b != 0 && e > b).collect();
    all.sort_unstable();
    all
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const TEXT: std::ops::Range<usize> = 0x1000..0x6000;
    const STEP: usize = 0x80;

    /// Handlers as the title's compiler writes them (IS_SCREEN_FADED_IN's shape), one for each listed native from title+0x1000.
    pub(in super::super) fn image() -> (Vec<u8>, Vec<(u32, u32)>, Vec<NativeAddress>) {
        let listed = vesuvite_game::hooks::hooks(crate::scene::tests::BUILD).unwrap().script_vm.unwrap().natives;
        let mut image = vec![0xCC; TEXT.end];
        let (mut functions, mut natives) = (Vec::new(), Vec::new());
        for (i, native) in listed.iter().enumerate() {
            let at = TEXT.start + i * STEP;
            // sub rsp, 28h; cmp dword [rcx+10h], 0; mov rax, rcx; js +10h.
            let head = [0x48, 0x83, 0xEC, 0x28, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xC8, 0x78, 0x10];
            image[at..at + head.len()].copy_from_slice(&head);
            let target = at + head.len() + 0x10;
            image[target..target + 3].copy_from_slice(&[0x48, 0x8B, 0x00]);
            image[target + 3..target + 5].copy_from_slice(&MOV_RCX);
            image[target + 5..target + 13].copy_from_slice(&native.id.to_le_bytes());
            functions.push((at as u32, (at + STEP) as u32));
            natives.push(NativeAddress { rva: at, ..*native });
        }
        (image, functions, natives)
    }

    #[test]
    fn every_native_is_found_where_it_is_listed() {
        let (image, functions, natives) = image();
        let found = handlers(&image, TEXT, &functions, &natives).unwrap();
        assert!(natives.iter().all(|n| found[n.native as usize] == n.rva));
    }

    #[test]
    fn a_native_missing_moved_doubled_or_of_another_shape_is_refused_by_name() {
        let (image, functions, natives) = image();
        let (at, name) = (natives[3].rva, natives[3].name);
        let id_at = at + 13 + 0x10 + 3;
        type Break = fn(&mut Vec<u8>, usize, usize);
        let cases: [(&str, Break, &str); 4] = [
            ("missing", |image, _, id_at| image[id_at + 2] ^= 1, "0 times"),
            ("doubled", |image, _, id_at| image.copy_within(id_at..id_at + 10, 0x5000), "2 times"),
            ("another shape", |image, at, _| image[at + 4] = 0x90, "does not begin as"),
            ("another jump", |image, at, _| image[at + 12] += 1, "does not begin as"),
        ];
        for (case, change, what) in cases {
            let mut image = image.clone();
            change(&mut image, at, id_at);
            let why = handlers(&image, TEXT, &functions, &natives).expect_err(case);
            assert!(why.starts_with(name) && why.contains(what) && !why.contains("; "), "{case}: {why}");
        }
        let mut moved = natives.clone();
        moved[3].rva += 0x10;
        let why = handlers(&image, TEXT, &functions, &moved).unwrap_err();
        assert!(why.starts_with(name) && why.contains(&format!("{at:#x}")), "{why}");
        let mut outside = functions.clone();
        outside.remove(3);
        outside[2].1 = at as u32;
        assert!(handlers(&image, TEXT, &outside, &natives).unwrap_err().contains("in no function"));
    }
}
