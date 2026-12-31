#[allow(unused_imports)]
use super::*;

static TEXTURE_BARRIER_REFUSED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "gpu.barriers", "texture_barrier_refused")
        .what("texture barrier entry skipped because its resource had no host texture");

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    pub(super) widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    pub(super) any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    pub(super) textures: Vec<Texture>,
    pub(super) copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    pub(super) says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    pub(super) twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// The entries that name the stencil plane of a texture whose stencil copies follow its uses: its place in `copies`, its twin, and what the entry says of the plane.
    pub(super) stencils: Vec<(usize, std::sync::Arc<crate::resource::Twin>, crate::host::StencilMove)>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    pub(super) refused: u32,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    pub(super) told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    pub(super) ranged_named: Vec<usize>,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.stencils.clear();
    read.refused = 0;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    if read.refused > 0 {
        let n = u64::from(read.refused);
        let total = TEXTURE_BARRIER_REFUSED.add(n);
        let prev = total.saturating_sub(n);
        if vesuvite_core::should_warn_pow2(total) || prev == 0 || total.leading_zeros() < prev.leading_zeros() {
            tracing::warn!(
                refused = read.refused,
                total,
                "barriers: texture barrier entries refused because their resource had no host texture"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

/// Narrowed access ([`Read::host_access_with`]): on by default on Linux, off elsewhere; `VSV_VK_BARRIER_NARROW=0/1` overrides.
fn barrier_narrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_barrier_narrow(
            std::env::var("VSV_VK_BARRIER_NARROW").ok().as_deref(),
            cfg!(target_os = "linux"),
        )
    })
}

/// `VSV_VK_BARRIER_NARROW`'s value: "0" off, "1" on, anything else `default_on`.
fn parse_barrier_narrow(val: Option<&str>, default_on: bool) -> bool {
    match val {
        Some("0") => false,
        Some("1") => true,
        _ => default_on,
    }
}

/// What an entry from layout `from` to `to` says of a stencil plane it names; none where it says nothing of who reads or writes it.
fn stencil_move(from: u32, to: u32) -> Option<crate::host::StencilMove> {
    use crate::host::StencilMove;
    match (is_uav_layout(from), is_uav_layout(to)) {
        (true, true) => None,
        (false, true) => Some(StencilMove::IntoShaders { kept: from != LAYOUT_UNDEFINED }),
        (true, false) => Some(StencilMove::OutOfShaders { kept: to != LAYOUT_UNDEFINED }),
        (false, false) if from == LAYOUT_UNDEFINED => Some(StencilMove::Discarded),
        (false, false) if to == LAYOUT_UNDEFINED => None,
        (false, false) if to == LAYOUT_DEPTH_STENCIL_WRITE => Some(StencilMove::ToDraws),
        (false, false) => Some(StencilMove::ToReads),
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    pub(super) fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    pub(super) fn host_access(&mut self) {
        self.host_access_with(barrier_narrow_on());
    }

    /// [`Read::host_access`] with `narrow` given: kept entries keep their exact access, except shading-rate ones.
    pub(super) fn host_access_with(&mut self, narrow: bool) {
        for g in &mut self.kept {
            let shading_rate = (g.access[0] | g.access[1]) & ACCESS_SHADING_RATE_SOURCE != 0;
            if !g.global_takes() && (!narrow || shading_rate) {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    pub(super) fn texture(&mut self, r: &TextureRecord) {
        let resource = r.resource as crate::object::This;
        let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side(resource)).flatten() else {
            self.refused += 1;
            return;
        };
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        if let Some(twin) = twin {
            self.take(Global { sync: r.sync, access: r.access });
            let [from, to] = r.layout;
            if twin.stencil.tracked()
                && crate::host::HostList::sub_planes(r.sub, 1, 1).1
                && let Some(how) = stencil_move(from, to)
            {
                self.stencils.push((at, std::sync::Arc::clone(&twin), how));
            }
            if is_uav_layout(to) && !is_uav_layout(from) && from != LAYOUT_UNDEFINED {
                self.twins.push((true, at, twin, r.sub));
            } else if is_uav_layout(from) && !is_uav_layout(to) && to != LAYOUT_UNDEFINED {
                self.twins.push((false, at, twin, r.sub));
            }
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            image: copy.image,
            sub: r.sub,
            flags: r.flags,
        });
        self.says.push((at, written_layout(r.layout[1])));
    }

    pub(super) fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    pub(super) fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before the byte dump's copies (`VSV_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    pub(super) fn global(self) -> Global {
        match self {
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn name(self) -> &'static str {
        match self {
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn site(self) -> usize {
        match self {
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_barrier_narrow_defaults_and_overrides() {
        let cases = [
            (None, true, true),
            (None, false, false),
            (Some("0"), true, false),
            (Some("0"), false, false),
            (Some("1"), true, true),
            (Some("1"), false, true),
            (Some(""), true, true),
            (Some("true"), false, false),
        ];
        for (val, default_on, want) in cases {
            assert_eq!(parse_barrier_narrow(val, default_on), want, "{val:?} default {default_on}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_default_host_access_narrows_except_shading_rate() {
        const SYNC_RENDER_TARGET: u32 = 0x40;
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        if std::env::var_os("VSV_VK_BARRIER_NARROW").is_some() {
            return;
        }
        let exact = [
            Global {
                sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            },
            Global { sync: [SYNC_COPY, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS] },
        ];
        for g in exact {
            assert!(!g.global_takes(), "{g:?}");
            let mut read = Read::default();
            read.take(g);
            read.host_access();
            assert_eq!(read.kept, [g]);
            assert_eq!(read.any_access, 0, "{g:?}");
        }
        let rate = Global {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADING_RATE_SOURCE],
        };
        assert!(!rate.global_takes());
        let mut read = Read::default();
        read.take(rate);
        read.host_access();
        assert_eq!(read.kept, [Global { sync: rate.sync, access: [ACCESS_COMMON; 2] }]);
        assert_eq!(read.any_access, 1);
    }

    #[test]
    fn a_barrier_says_who_reads_or_writes_the_stencil_next() {
        use crate::host::StencilMove::{Discarded, IntoShaders, OutOfShaders, ToDraws, ToReads};
        let uavs = [LAYOUT_UNORDERED_ACCESS, LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_COMPUTE_UNORDERED_ACCESS];
        for uav in uavs {
            assert_eq!(stencil_move(LAYOUT_DEPTH_STENCIL_WRITE, uav), Some(IntoShaders { kept: true }));
            assert_eq!(stencil_move(LAYOUT_UNDEFINED, uav), Some(IntoShaders { kept: false }));
            assert_eq!(stencil_move(uav, LAYOUT_DEPTH_STENCIL_WRITE), Some(OutOfShaders { kept: true }), "a draw writes only a part");
            assert_eq!(stencil_move(uav, LAYOUT_SHADER_RESOURCE), Some(OutOfShaders { kept: true }));
            assert_eq!(stencil_move(uav, LAYOUT_UNDEFINED), Some(OutOfShaders { kept: false }));
            assert!(uavs.iter().all(|&other| stencil_move(uav, other).is_none()));
        }
        for reads in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ] {
            assert_eq!(stencil_move(LAYOUT_DEPTH_STENCIL_WRITE, reads), Some(ToReads), "{reads}");
            assert_eq!(stencil_move(LAYOUT_UNDEFINED, reads), Some(Discarded), "{reads}");
        }
        assert_eq!(stencil_move(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE), Some(ToDraws));
        assert_eq!(stencil_move(LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED), None);
    }

    #[test]
    fn refused_texture_barriers_increment_release_fault_counter() {
        let records = [
            TextureRecord {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
                resource: 0,
                sub: WHOLE,
                flags: 0,
                _pad: 0,
            },
            TextureRecord {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON],
                resource: 0,
                sub: WHOLE,
                flags: 0,
                _pad: 0,
            },
        ];
        let group = Group { kind: GROUP_TEXTURE, count: 2, records: records.as_ptr().cast::<u8>() };
        let before = TEXTURE_BARRIER_REFUSED.get();
        let mut out = Read::default();
        read(1, (&raw const group).cast::<u8>(), &mut out);
        assert_eq!(out.refused, 2);
        assert!(out.textures.is_empty());
        assert!(TEXTURE_BARRIER_REFUSED.get() >= before + 2);
        assert!(
            vesuvite_core::faults::snapshot()
                .iter()
                .any(|r| r.subsystem == "gpu.barriers" && r.name == "texture_barrier_refused" && r.count >= 2)
        );
    }
}
