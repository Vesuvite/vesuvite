//! `VSV_TEXTURE_PROBE=1`: what the title's books say of a mip texture whose view names no memory, read while the title runs on (so every read is one that may fail).
//!
//! A slot's texture has no memory before its first levels and after a drop to none. A drawn material that names its view then reads nothing. Whose doing that is, the title's requests tell ([`Asked`]): with no request for the texture nothing was ever to load, which is the title's choice; a request, a load pending or a handle in the memory field is levels that never reached the view.
//!
//! The slot's count of requested levels (+12) says nothing for a texture with none: the title resets the queued and the resident count for a slot's new texture, and leaves that one as the slot's last texture had it (0x1400E9C6B, 0x1400E9C82).

use std::collections::BTreeMap;

use vesuvite_hle::texprobe::read_title;

use super::*;

/// A texinfo's slot index is a word: the most slots there can be.
const SLOTS: usize = 1 << 16;
const SLOT: usize = 16;
/// Owners at most (the title numbers them with a word), and nodes looked at in one owner's tree at most.
const OWNERS: usize = 1 << 16;
const NODES: usize = 1 << 12;

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut out = [0; N];
    read_title(at, &mut out).then_some(out)
}

fn read_u64(at: usize) -> Option<u64> {
    read::<8>(at).map(u64::from_le_bytes)
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from(bytes[at]) | u32::from(bytes[at + 1]) << 8
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    word(bytes, at) | word(bytes, at + 2) << 16
}

/// A slot's 16 bytes, copied ([`Slot`]).
struct Copied([u8; SLOT]);

impl Copied {
    fn texture(&self) -> usize {
        usize::from_le_bytes(self.0[..8].try_into().expect("eight bytes"))
    }
    /// The memory field of the slot's texture and the slot its view is written into.
    fn memory_and_view(&self) -> Option<(u64, u64)> {
        let texture = self.texture();
        let view = read_u64(texture + 0x28)? as usize;
        Some((read_u64(texture + 0x18)?, read_u64(view + 0x18)?))
    }
    fn loads_pending(&self) -> bool {
        self.0[11] != 0
    }
    fn counts(&self) -> String {
        let references = word(&self.0, 8);
        format!(
            "references {references} (32 a material, 1 a request), levels queued {}, resident {}, drops pending {}, loads pending {}",
            self.0[13], self.0[14], self.0[10], self.0[11]
        )
    }
}

/// A texture found for one of the view slots asked about.
struct Found {
    view: u64,
    slot: Copied,
    memory: u64,
    /// Which texture: its file's path and its index there, how a request names it, and its name's hash.
    texture: Option<(u32, usize, u32, u64)>,
    asked: Vec<Asked>,
}

/// One owner that lists the texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Asked {
    owner: usize,
    /// The streamed handles that hold the owner, by band (six bytes; 0: nothing in the world holds it).
    holders: u64,
    /// The band in force, 4 none.
    band: u8,
    /// Its request's texinfo and flags; none: no request.
    request: Option<u32>,
}

impl Asked {
    fn said(&self, texture: u32) -> String {
        let request = match self.request {
            None => "no request".to_owned(),
            Some(r) => format!(
                "a request for {} texture, band wanted {}, reached {}",
                if r & 0x7F_FFFF == texture { "this" } else { "ANOTHER" },
                r >> 23 & 7,
                r >> 26 & 7
            ),
        };
        format!("owner {}: holders by band {:#x}, band in force {}, {request}", self.owner, self.holders, self.band)
    }
}

impl Found {
    /// Whether something was to bring levels: a request, a load, or a handle that has them.
    fn asked_for(&self) -> bool {
        self.memory != 0 || self.slot.loads_pending() || self.slot.0[13] != 0 || self.asked.iter().any(|a| a.request.is_some())
    }

    fn line(&self, index: u16) -> String {
        let (name, id) = self.texture.map_or(("a texture of no file".to_owned(), 0), |(path, i, id, hash)| (format!("texture {path:08x}:{i} (name {hash:#x})"), id));
        let whose = if self.asked_for() { "LEVELS ASKED FOR THAT NEVER REACHED THE VIEW, OR ARE ON THEIR WAY" } else { "the title asks for none of its levels" };
        let owners = if self.asked.is_empty() { "no owner lists it".to_owned() } else { self.asked.iter().map(|a| a.said(id)).collect::<Vec<_>>().join("; ") };
        format!("{whose}: {name}, mip slot {index}, memory field {:#x}, {}; {owners}", self.memory, self.slot.counts())
    }
}

/// A line for each of the view slots `wanted` that a mip slot's texture views itself through.
pub(super) fn books(wanted: &[u64]) -> BTreeMap<u64, String> {
    let t = at();
    let mut found: BTreeMap<u16, Found> = BTreeMap::new();
    let slots = read_u64(t.g(t.m.globals.slots)).unwrap_or(0) as usize;
    for index in 0..if slots == 0 { 0 } else { SLOTS } {
        // The array ends before the index does: past it nothing need be there.
        let Some(slot) = read::<SLOT>(slots + SLOT * index).map(Copied) else { break };
        if slot.texture() == 0 {
            continue;
        }
        let Some((memory, view)) = slot.memory_and_view() else { continue };
        if wanted.contains(&view) {
            found.insert(index as u16, Found { view, slot, memory, texture: None, asked: Vec::new() });
        }
    }
    if !found.is_empty() {
        name(t, &mut found);
        ask(t, &mut found);
    }
    found.into_iter().map(|(index, f)| (f.view, f.line(index))).collect()
}

/// Which texture each slot is: the texinfo that names the slot, by file.
fn name(t: &At, found: &mut BTreeMap<u16, Found>) {
    for file in 0..=u8::MAX {
        let record = read_u64(t.g(t.m.globals.files) + 8 * usize::from(file)).unwrap_or(0) as usize;
        if record == 0 {
            continue;
        }
        let (Some(first), Some(hashes), Some(path)) = (read_u64(record), read_u64(record + 16), read::<4>(record + 36)) else { continue };
        for (index, slot) in texinfos(first as usize, file) {
            if let Some(f) = found.get_mut(&slot) {
                let hash = read_u64(hashes as usize + 8 * index).unwrap_or(0);
                f.texture = Some((u32::from_le_bytes(path), index, (u32::from(file) + 1) << 15 | index as u32, hash));
            }
        }
    }
}

/// The index and slot of each texinfo from `first` on, up to the first that is not of `file` (its byte +4).
fn texinfos(first: usize, file: u8) -> impl Iterator<Item = (usize, u16)> {
    (0..)
        .map_while(move |index| read::<8>(first + 8 * index).map(|info| (index, info)))
        .take_while(move |(_, info)| info[4] == file)
        .map(|(index, info)| (index, u16::from_le_bytes([info[6], info[7]])))
}

/// The owners that list each texture, with what they ask.
fn ask(t: &At, found: &mut BTreeMap<u16, Found>) {
    let array = |rva| read_u64(t.g(rva)).unwrap_or(0) as usize;
    let (owners, nodes, requests) = (array(t.m.globals.owners), array(t.m.globals.owner_nodes), array(t.m.globals.requests));
    if owners == 0 || nodes == 0 {
        return;
    }
    for number in 0..OWNERS {
        let Some(owner) = read::<16>(owners + 16 * number) else { break };
        for (hash, request) in listed(nodes, dword(&owner, 8) & 0x3_FFFF) {
            for f in found.values_mut().filter(|f| f.texture.is_some_and(|x| x.3 == hash)) {
                f.asked.push(Asked {
                    owner: number,
                    holders: u64::from(dword(&owner, 0)) | u64::from(word(&owner, 4)) << 32,
                    band: owner[13] >> 4 & 7,
                    request: (request != 0 && requests != 0)
                        .then(|| read::<4>(requests + 16 * (request as usize - 1) + 4).map(u32::from_le_bytes))
                        .flatten(),
                });
            }
        }
    }
}

/// The hashes and request numbers (0 none) in the tree of nodes at `nodes` whose root is node `root` (0 none).
fn listed(nodes: usize, root: u32) -> Vec<(u64, u32)> {
    let mut out = Vec::new();
    let mut next = vec![root];
    let mut seen = 0;
    while let Some(node) = next.pop() {
        seen += 1;
        // (A tree changed under the walk may go in circles.)
        if node == 0 || seen > NODES {
            continue;
        }
        let Some(n) = read::<48>(nodes + 48 * (node as usize - 1)) else { continue };
        let high = dword(&n, 0x24);
        next.push(word(&n, 0x20) | (high & 3) << 16);
        next.push(word(&n, 0x22) | (high & 0xC) << 14);
        for i in 0..=usize::from(n[0x25]).min(3) {
            out.push((u64::from_le_bytes(n[8 * i..8 * i + 8].try_into().expect("eight bytes")), word(&n, 0x26 + 2 * i)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(slot: [u8; SLOT], memory: u64, request: Option<u32>) -> Found {
        let asked = vec![Asked { owner: 3, holders: 0, band: 4, request }];
        Found { view: 0, slot: Copied(slot), memory, texture: Some((0xAB, 7, 0x8007, 0x99)), asked }
    }

    #[test]
    fn only_a_texture_nobody_asks_for_is_the_titles_own_choice() {
        let mut slot = [0; SLOT];
        slot[8] = 32;
        // The requested count is the slot's last texture's.
        slot[12] = 1;
        let line = found(slot, 0, None).line(5);
        assert!(line.starts_with("the title asks for none of its levels: texture 000000ab:7 "), "{line}");
        assert!(line.ends_with("owner 3: holders by band 0x0, band in force 4, no request"), "{line}");
        assert!(found(slot, 0x4000_0000, None).asked_for(), "a handle");
        assert!(found(slot, 0, Some(0x8007 | 2 << 23 | 4 << 26)).line(5).ends_with("a request for this texture, band wanted 2, reached 4"));
        assert!(found(slot, 0, Some(0x8008)).line(5).contains("a request for ANOTHER texture"));
        for at in [11, 13] {
            let mut slot = slot;
            slot[at] = 1;
            assert!(found(slot, 0, None).asked_for(), "byte {at}");
        }
    }

    #[test]
    fn a_files_texinfos_end_at_the_next_files() {
        let mut infos = vec![[0u8; 8]; 40];
        for (i, info) in infos.iter_mut().enumerate() {
            info[4] = if i < 33 { 5 } else { 6 };
            info[6..].copy_from_slice(&(i as u16).to_le_bytes());
        }
        let seen: Vec<_> = texinfos(infos.as_ptr() as usize, 5).collect();
        assert_eq!(seen.len(), 33, "none of the next file");
        assert!(seen.iter().all(|&(index, slot)| index == usize::from(slot)));
    }

    #[test]
    fn a_tree_is_read_whole_and_one_that_goes_in_circles_ends() {
        let node = |hashes: &[u64], left: u32, right: u32| {
            let mut n = [0u8; 48];
            for (i, h) in hashes.iter().enumerate() {
                n[8 * i..8 * i + 8].copy_from_slice(&h.to_le_bytes());
                n[0x26 + 2 * i..0x28 + 2 * i].copy_from_slice(&(*h as u16 + 100).to_le_bytes());
            }
            n[0x20..0x22].copy_from_slice(&(left as u16).to_le_bytes());
            n[0x22..0x24].copy_from_slice(&(right as u16).to_le_bytes());
            n[0x24] = (left >> 16) as u8 | ((right >> 16) as u8) << 2;
            n[0x25] = hashes.len() as u8 - 1;
            n
        };
        let nodes = [node(&[5, 6], 2, 3), node(&[1], 0, 0), node(&[8, 9, 10, 11], 0, 0)];
        let mut all = listed(nodes.as_ptr() as usize, 1);
        all.sort();
        assert_eq!(all, [1, 5, 6, 8, 9, 10, 11].map(|h| (h, h as u32 + 100)));
        let circle = [node(&[1], 1, 0)];
        assert!(listed(circle.as_ptr() as usize, 1).len() <= NODES);
        assert!(listed(circle.as_ptr() as usize, 0).is_empty());
    }
}
