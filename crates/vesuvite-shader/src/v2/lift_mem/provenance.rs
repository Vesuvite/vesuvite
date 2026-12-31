//! C: descriptor provenance and `ViewKey` binding.
use super::super::cfg::{BlockId, EdgeId};
use super::super::ir::{DescKind, FxMap, ValueId};
use crate::{NativeProgram, ResourceType, RootType};
use std::rc::Rc;

/// Which descriptor array a fetched root points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Heap {
    /// A root-signature view table: the host passes an F264 root (`s << 5`) into its tagged view lists.
    Table,
    /// A root-signature sampler table: the title root addresses the sampler heap directly, no view list.
    SamplerTable,
    /// The CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    Views,
    /// The sampler heap.
    Samplers,
}

impl Heap {
    /// Bytes per entry: views and view-table entries are 32 bytes, samplers 16.
    pub fn entry_shift(self) -> u32 {
        match self {
            Heap::Samplers | Heap::SamplerTable => 4,
            Heap::Table | Heap::Views => 5,
        }
    }
}

/// The address space of table `param`: a sampler table when its declared ranges are samplers, else a view table.
fn table_heap(native: &NativeProgram, param: &crate::RootParam) -> Result<Heap, &'static str> {
    let mut ranges = native.resources().filter(|u| u.root == RootType::Table && u.slot == param.slot);
    let Some(first) = ranges.next() else {
        return Ok(Heap::Table);
    };
    let sampler = first.kind == ResourceType::Sampler;
    if ranges.any(|u| (u.kind == ResourceType::Sampler) != sampler) {
        return Err("sampler and view ranges share one table");
    }
    Ok(if sampler { Heap::SamplerTable } else { Heap::Table })
}

/// A sampler read from a view table or a view from a sampler table: the two tables are different arrays.
fn crosses_tables(fetch: &Fetch, access: AccessUse) -> bool {
    match fetch.heap {
        Heap::Table => access.kind == DescKind::Sampler,
        Heap::SamplerTable => access.kind != DescKind::Sampler,
        Heap::Views | Heap::Samplers => false,
    }
}

/// An `s_load` that fetches descriptor words from a table or heap; it has no host memory read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Fetch {
    pub slot: u8,
    pub heap: Heap,
    /// The declared range kind at a constant offset, or the slot's single kind.
    pub kind: Option<ResourceType>,
    /// The declared range's element stride in bytes, when every range it may be agrees.
    pub stride: Option<u32>,
    pub dwords: u8,
    /// Dynamic byte terms added to the root before the load, each with its multiplicity (mod 2^32).
    pub terms: Vec<(ValueId, u32)>,
    /// Constant byte offset: root-relative constant terms plus the instruction offset.
    pub constant: i64,
}

/// Where a resource operand's descriptor comes from, with exact incoming edges.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Origin {
    Fetch {
        def: ValueId,
        dword: u8,
    },
    /// A buffer descriptor built in SGPRs from a root descriptor's 64-bit address.
    Root {
        slot: u8,
        kind: Option<ResourceType>,
        /// Constant bits OR-ed into dword 1 over the address's high word (stride, swizzle); never the address itself.
        bits: u32,
        /// Dword 3 when it is a constant (flags, `OOB_SELECT`).
        dword3: Option<u32>,
        /// Bytes added to the root address in 64 bits: `s_add_u32 lo, k` + `s_addc_u32 hi, 0` (or `-1`, sign-extending `k`).
        offset: i64,
    },
    /// A select or phi, shared by every origin that reaches it: the origins form a DAG, never a tree.
    Join(Rc<Join>),
    /// A ray-tracing structure over title memory by address: dword 3 is this constant of the structure type; dwords 0-1 (base, sort) are read at the site.
    RayMemory {
        dword3: u32,
    },
    /// Four constant dwords: a console immediate sampler when a sampler operand reads them.
    Immediate([u32; 4]),
    Pending(&'static str),
}

/// Identity of one shared join within a plan, the memo key of every walk over the DAG.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct OriginId(pub u32);

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Shape {
    Select {
        condition: ValueId,
        /// The guest select of dword 0: every operand of the descriptor select dominates it.
        anchor: ValueId,
        yes: Origin,
        no: Origin,
    },
    Phi {
        phi: ValueId,
        block: BlockId,
        arms: Vec<(EdgeId, Origin)>,
    },
}

/// A join node with the summaries of its leaves, computed once when it is built.
#[derive(Debug)]
pub(crate) struct Join {
    pub id: OriginId,
    pub shape: Shape,
    constant: Constant,
    /// What the arms other than all-zero immediates and pending arms agree on (`None`: no such arm).
    live: Option<Constant>,
    /// A join whose every arm is pending or all-zero, with the first pending reason: one stale arm of an enclosing join.
    pending: Option<&'static str>,
    stride: Option<u32>,
    declared: bool,
}

impl PartialEq for Join {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape
    }
}

impl Shape {
    fn arms(&self) -> Vec<&Origin> {
        match self {
            Shape::Select { yes, no, .. } => vec![yes, no],
            Shape::Phi { arms, .. } => arms.iter().map(|(_, a)| a).collect(),
        }
    }
}

impl Origin {
    pub(crate) fn join(id: OriginId, shape: Shape, fetches: &FxMap<ValueId, Fetch>) -> Origin {
        let arms = shape.arms();
        let constant = arms
            .iter()
            .map(|a| immediate(a))
            .reduce(join_constants)
            .unwrap_or(Constant::None);
        let zero = |a: &Origin| matches!(a, Origin::Immediate([0, 0, 0, 0]));
        let pending = (arms.iter().all(|a| zero(a) || pending_arm(a).is_some()))
            .then(|| arms.iter().find_map(|a| pending_arm(a)))
            .flatten();
        let live = arms
            .iter()
            .filter_map(|&a| match a {
                Origin::Immediate([0, 0, 0, 0]) => None,
                a if pending_arm(a).is_some() => None,
                Origin::Join(j) => j.live,
                a => Some(immediate(a)),
            })
            .reduce(join_constants);
        let stride = match &shape {
            Shape::Select { yes, no, .. } => {
                let (a, b) = (stride(yes, fetches), stride(no, fetches));
                a.zip(b).filter(|(a, b)| a == b).map(|p| p.0)
            }
            Shape::Phi { arms, .. } => {
                let mut strides = arms.iter().map(|(_, a)| stride(a, fetches));
                strides
                    .next()
                    .flatten()
                    .filter(|&first| strides.all(|s| s == Some(first)))
            }
        };
        let declared = arms.iter().all(|a| declared(a, fetches));
        Origin::Join(Rc::new(Join {
            id,
            shape,
            constant,
            live,
            pending,
            stride,
            declared,
        }))
    }
}

/// The reason a descriptor phi arm stays pending: an unresolved leaf, or a phi of only such arms.
fn pending_arm(origin: &Origin) -> Option<&'static str> {
    match origin {
        Origin::Pending(reason) => Some(reason),
        Origin::Join(j) => j.pending,
        _ => None,
    }
}

/// Whether a declared range names the type of every descriptor `origin` can hold; a stale arm holds none.
pub(crate) fn declared(origin: &Origin, fetches: &FxMap<ValueId, Fetch>) -> bool {
    match origin {
        Origin::Fetch { def, .. } => fetches.get(def).is_some_and(|f| f.kind.is_some()),
        Origin::Root { kind, .. } => kind.is_some(),
        Origin::Join(j) => j.declared,
        Origin::Pending(_) | Origin::Immediate([0, 0, 0, 0]) => true,
        Origin::Immediate(_) | Origin::RayMemory { .. } => false,
    }
}

/// The declared element stride every fetched leaf of `origin` agrees on; `None` for any other leaf.
fn stride(origin: &Origin, fetches: &FxMap<ValueId, Fetch>) -> Option<u32> {
    match origin {
        Origin::Fetch { def, .. } => fetches.get(def)?.stride,
        Origin::Join(j) => j.stride,
        Origin::Root { .. } | Origin::RayMemory { .. } | Origin::Immediate(_) | Origin::Pending(_) => None,
    }
}

/// What a consuming access asks of a descriptor operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AccessUse {
    pub kind: DescKind,
    pub writes: bool,
    pub scalar: bool,
}

impl AccessUse {
    /// The resource type when the declared range gives none.
    pub fn resource(self, declared: Option<ResourceType>) -> ResourceType {
        declared.unwrap_or(match self.kind {
            DescKind::Sampler => ResourceType::Sampler,
            _ if self.writes => ResourceType::Uav,
            _ if self.scalar => ResourceType::Cbv,
            _ => ResourceType::Srv,
        })
    }
}

/// The root parameter whose first user data dword is `Input::UserSgpr(user_data)`, in every stage's SGPR placement.
pub(crate) fn root_param(native: &NativeProgram, user_data: u8) -> Option<crate::RootParam> {
    native.layout.iter().copied().find(|p| p.user_data == user_data)
}

mod address;
mod code_addr;
mod comp_votes;
mod lattice;
mod plan;
mod tracer;
mod waterfall;
#[cfg(test)]
pub(crate) mod tests;

#[allow(unused_imports)]
pub(crate) use address::{NOT_FROM_ROOT, UNTRACKED_HIGH, classify_fetch};
pub(crate) use address::{FetchMemo, classify_fetch_with, dword_source, root_pointer};
pub(crate) use code_addr::{CodeAddress, CodeArm, CodeTerm, PC_ARM_AS_DATA, code_address};
pub(crate) use comp_votes::bind;
#[allow(unused_imports)]
pub(crate) use comp_votes::format_comp;
#[allow(unused_imports)]
pub(crate) use lattice::{WORDS_AS_DATA, admitted_bits};
pub(crate) use lattice::{admit_descriptor_data, desc_word, entry_index, fetch_provenance};
#[allow(unused_imports)]
pub(crate) use plan::DISPLACED_ROOT;
pub(crate) use plan::{Fetched, materialize, materialize_root};
#[cfg(test)]
pub(crate) use tracer::placed;
pub(crate) use tracer::{CBV_ROW_BYTES, Plan, resource_uses};

use lattice::{Constant, immediate, join_constants};

#[cfg(test)]
use address::{const_u32, linear, ray_memory, register_source};
#[cfg(test)]
use comp_votes::{DataFlow, origin_key, view_comps};
#[cfg(test)]
use lattice::{
    Bad, Lattice, MIXED_JOIN, TransferUsers, check_descriptor_data, data_kind, descriptor_data, has_seeds,
    settled_waterfalls, settled_waterfalls_from, solve, stale_arm, transfer_users, zero_arms_only,
};
#[cfg(test)]
use tracer::Tracer;
#[cfg(test)]
use waterfall::{Waterfalls, merge_alternatives, waterfall_compares};
