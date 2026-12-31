//! What the records interface has no form for: refused by name before anything is lowered.
use super::record_leaves::literal_entries;
use super::refuse_at;
use crate::ResourceType;
use crate::v2::contracts::V2Error;
use crate::v2::host::{DescRepr, HostModule, mem_writes_buffer};
use crate::v2::ir::{Address, DescWord, MemAccess, MemOp, MemSpace, Op, ResourceProvenance, ValueId};
use crate::v2::schedule::every_descriptor_leaf;

pub(super) const COMPUTED_ENTRY: &str = "records: table entry at a computed index";
pub(super) const FAR_ENTRY: &str = "records: table entry past 65,535";
pub(super) const TABLE_SAMPLER: &str = "records: sampler in a table";
const ROOT_WRITTEN: &str = "records: root view that is written";
const ROOT_CONSTANTS: &str = "records: root view used as constants";
const ROOT_FORM: &str = "records: root view read by index or by format";
pub(super) const ROOT_SPACE: &str = "records: root view read outside buffer memory";
const FROM_DATA: &str = "records: memory at an address read from data";
const ROOT_AS_DATA: &str = "records: size or address of a root view read as data";

/// The first thing of the live module the records interface refuses: first how memory is reached, then what is read of the views.
pub(super) fn check(host: &HostModule, live: &[bool]) -> Result<(), V2Error> {
    let values = || live.iter().zip(&host.module.values).filter(|(live, _)| **live).map(|(_, v)| v);
    let accesses = values().filter_map(|v| match &v.op {
        Op::Mem(a) => access(host, a).map(|obligation| (v, obligation)),
        _ => None,
    });
    let views = values().filter_map(|v| {
        let obligation = match &v.op {
            Op::Descriptor(p) => descriptor(host, p),
            Op::DescWord { desc, word } => fact(host, *desc, *word),
            _ => None,
        };
        obligation.map(|obligation| (v, obligation))
    });
    match accesses.chain(views).next() {
        Some((v, obligation)) => Err(refuse_at(v.offset, obligation)),
        None => Ok(()),
    }
}

fn access(host: &HostModule, a: &MemAccess) -> Option<&'static str> {
    let m = &host.module;
    match a.descriptor {
        Some(d) if a.op != MemOp::Bvh => {
            let root = |kinds: &[ResourceType]| {
                !every_descriptor_leaf(m, d, |p| !matches!(p, ResourceProvenance::Root { kind, .. } if kinds.is_empty() || kinds.contains(kind)))
            };
            if !root(&[]) {
                None
            } else if mem_writes_buffer(m, a) {
                Some(ROOT_WRITTEN)
            } else if root(&[ResourceType::Cbv]) {
                Some(ROOT_CONSTANTS)
            } else if !matches!(a.space, MemSpace::Buffer | MemSpace::Scalar) {
                Some(ROOT_SPACE)
            } else {
                let raw = a.op == MemOp::Load && a.format.is_none() && matches!(a.address, Address::Offset { index: None, .. });
                (!raw).then_some(ROOT_FORM)
            }
        }
        _ => {
            let by_address = matches!(a.space, MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global | MemSpace::Flat);
            (by_address || matches!(a.address, Address::Ray(_))).then_some(FROM_DATA)
        }
    }
}

fn descriptor(host: &HostModule, p: &ResourceProvenance) -> Option<&'static str> {
    match p {
        ResourceProvenance::Table { kind: ResourceType::Sampler, .. } => Some(TABLE_SAMPLER),
        ResourceProvenance::Table { index, .. } => match literal_entries(host, *index) {
            None => Some(COMPUTED_ENTRY),
            Some(entries) => entries.into_iter().any(|entry| entry > u16::MAX.into()).then_some(FAR_ENTRY),
        },
        _ => None,
    }
}

/// The console builds the views of root parameters itself, so nobody reads their words but by mistake.
fn fact(host: &HostModule, desc: ValueId, word: DescWord) -> Option<&'static str> {
    let root = host.mem_meta.desc_repr[desc.index()] == Some(DescRepr::Bda);
    (root && !matches!(word, DescWord::Image(_))).then_some(ROOT_AS_DATA)
}
