//! Hand-built modules as the records interface can take them: a root layout, and what they write in a table's view.
use super::ir::*;
use crate::{ResourceType, RootType};
use std::collections::BTreeMap;

/// The entry that stands for memory at a literal address; root view `n` written by a fixture is entry `60 + n`.
const BY_ADDRESS: u32 = 59;
const WRITTEN: u32 = 60;

/// [`lay_out`] of a module on its way into the compiler.
pub(in crate::v2) fn on_records(mut m: Module) -> Module {
    lay_out(&mut m);
    m
}

/// Puts written root views the layout does not name into a table. A module without any layout also gets one, and its accesses at
/// literal addresses, or through no view, become accesses of one table entry at the same byte. Values keep their ids.
pub(in crate::v2) fn lay_out(m: &mut Module) {
    let named = !m.interface.user_data.is_empty();
    let home = home_table(m);
    for i in 0..m.values.len() {
        let Op::Descriptor(ResourceProvenance::Root { slot, kind: kind @ ResourceType::Uav }) = m.values[i].op else { continue };
        if m.interface.user_data.iter().any(|u| (u.slot, u.root) == (slot, RootType::Descriptor)) {
            continue;
        }
        let place = m.blocks.iter().enumerate().find_map(|(b, block)| block.instructions.iter().position(|v| v.index() == i).map(|at| (b, at)));
        // In no block: the module is wrong on purpose, and the compiler has to say so.
        let Some((block, at)) = place else { continue };
        let index = put(m, block, at, Ty::U32, Op::Bits((WRITTEN + u32::from(slot)).into()));
        m.values[i].op = Op::Descriptor(ResourceProvenance::Table { slot: home, index, kind, bounds: TableBounds::Header });
    }
    if named {
        if !m.interface.user_data.iter().any(|u| (u.slot, u.root) == (home, RootType::Table)) && uses_table(m, home) {
            let index = m.interface.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            m.interface.user_data.push(UserDataEntry { index, slot: home, root: RootType::Table, dword: 0 });
            m.interface.user_data.sort_by_key(|u| (u.slot, u.dword));
        }
        return;
    }
    accesses_through_a_view(m, home);
    roots_it_reads(m);
}

/// The table written views go to: the first of the layout, else the lowest slot that is no root view.
fn home_table(m: &Module) -> u8 {
    if let Some(table) = m.interface.user_data.iter().find(|u| u.root == RootType::Table) {
        return table.slot;
    }
    let taken = |slot: u8| {
        m.interface.user_data.iter().any(|u| u.slot == slot)
            || m.values.iter().any(|v| matches!(v.op, Op::Descriptor(ResourceProvenance::Root { slot: s, kind }) if s == slot && kind != ResourceType::Uav))
    };
    (0..=u8::MAX).find(|&slot| !taken(slot)).expect("a free root parameter")
}

fn uses_table(m: &Module, table: u8) -> bool {
    m.values.iter().any(|v| matches!(v.op, Op::Descriptor(ResourceProvenance::Table { slot, .. }) if slot == table))
}

fn put(m: &mut Module, block: usize, at: usize, ty: Ty, op: Op) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value { offset: 0, ty, op, guard: None });
    m.blocks[block].instructions.insert(at, id);
    id
}

fn accesses_through_a_view(m: &mut Module, home: u8) {
    let mut view = None;
    for i in 0..m.values.len() {
        let Op::Mem(a) = &m.values[i].op else { continue };
        if a.descriptor.is_some() {
            continue;
        }
        let (space, address) = match (a.space, &a.address) {
            (MemSpace::Global, &Address::Pointer { address, offset, constant }) => {
                let Op::Bits(start) = m.values[address.index()].op else { continue };
                let Some(constant) = i32::try_from(start).ok().and_then(|start| start.checked_add(constant)) else { continue };
                (MemSpace::Buffer, Address::Offset { index: None, offset, soffset: None, constant })
            }
            (space @ (MemSpace::Buffer | MemSpace::Scalar), address @ Address::Offset { .. }) => (space, address.clone()),
            _ => continue,
        };
        let view = *view.get_or_insert_with(|| {
            let entry = m.entry.0;
            let at = m.blocks[entry].instructions.iter().position(|v| matches!(m.values[v.index()].op, Op::EntryExec)).map_or(0, |at| at + 1);
            let index = put(m, entry, at, Ty::U32, Op::Bits(BY_ADDRESS.into()));
            let entry_of = ResourceProvenance::Table { slot: home, index, kind: ResourceType::Uav, bounds: TableBounds::Header };
            put(m, entry, at + 1, Ty::Desc(DescKind::Buffer), Op::Descriptor(entry_of))
        });
        let Op::Mem(a) = &mut m.values[i].op else { unreachable!() };
        (a.space, a.address, a.descriptor) = (space, address, Some(view));
    }
}

/// The layout of the tables, root views and user data the module reads: user data dword `n` is constant `n` of the last parameter.
fn roots_it_reads(m: &mut Module) {
    let (mut roots, mut constants) = (BTreeMap::new(), 0);
    for v in &m.values {
        let (slot, root) = match v.op {
            Op::Descriptor(ResourceProvenance::Table { slot, .. }) => (slot, RootType::Table),
            Op::Descriptor(ResourceProvenance::Root { slot, .. }) => (slot, RootType::Descriptor),
            Op::Input(Input::UserSgpr(n)) => {
                constants = constants.max(u32::from(n) + 1);
                continue;
            }
            _ => continue,
        };
        assert_eq!(*roots.entry(slot).or_insert(root), root, "root parameter {slot} is a table and a view");
    }
    let layout = &mut m.interface.user_data;
    let behind = roots.keys().next_back().map_or(0, |slot| slot + 1);
    layout.extend((0..constants).map(|n| UserDataEntry { index: n, slot: behind, root: RootType::Constants, dword: n }));
    for (slot, root) in roots {
        for dword in 0..if root == RootType::Table { 1 } else { 2 } {
            let index = layout.len() as u32;
            layout.push(UserDataEntry { index, slot, root, dword });
        }
    }
    layout.sort_by_key(|u| (u.slot, u.dword));
}
