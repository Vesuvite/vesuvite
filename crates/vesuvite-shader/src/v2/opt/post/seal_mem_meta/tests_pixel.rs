//! Which descriptors of a pixel shader are one per draw, on the shapes the console's materials have.
use super::tests::{desc_heap, host_native, img2d_ty, run_pass};
use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::ir::{BaryKind, EffectId, ExecMask, IntOp, Interp, MaskOp, Width};
use crate::v2::wave::build::*;

struct Material {
    b: Build,
    materials: ValueId,
    /// The draw's byte offset into the material table, a root constant.
    draw: ValueId,
    /// The same offset as a per-primitive value.
    primitive: ValueId,
    five: ValueId,
}

impl Material {
    fn new() -> Self {
        let mut b = Build::ps(Width::W32);
        let entry = b.value(0, Ty::U32, Op::Bits(86));
        let materials = super::tests::desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, entry, ResourceType::Srv, TableBounds::Header);
        let draw = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(14)));
        let flat = b.value(0, Ty::F32, Op::Input(Input::Attribute { attr: 1, chan: 0, interp: Interp::Flat }));
        let primitive = b.value(0, Ty::U32, Op::Bitcast(flat));
        let five = b.value(0, Ty::U32, Op::Bits(5));
        Self { b, materials, draw, primitive, five }
    }

    /// `s_buffer_load` or `buffer_load` of the texture handle at `offset`, under the lanes `lanes`.
    fn handle(&mut self, block: usize, offset: ValueId, lanes: ValueId, scalar: bool) -> ValueId {
        let materials = self.materials;
        let load = self.b.effect(block, |after| buffer_load(after, materials, offset, lanes, scalar));
        self.b.value(block, Ty::U32, Op::Loaded(EffectId(load)))
    }

    /// The texture `handle >> 5` names in the resource heap.
    fn texture(&mut self, block: usize, handle: ValueId) -> ValueId {
        let index = self.b.value(block, Ty::U32, Op::Int(IntOp::Lshr, args(&[handle, self.five])));
        desc_heap(&mut self.b, block, img2d_ty(), index, ResourceType::Srv)
    }

    fn lane_differs(&mut self, block: usize) -> ValueId {
        let i = self.b.value(block, Ty::F32, Op::Sys(SysValue::Bary(BaryKind::PerspCenter, 0)));
        let word = self.b.value(block, Ty::U32, Op::Bitcast(i));
        let five = self.five;
        self.b.value(block, Ty::BOOL, cmp_lt(word, five))
    }

    fn uniform(mut self, textures: &[ValueId]) -> Vec<bool> {
        self.b.close_effect_phis();
        let mut host = host_native(self.b);
        run_pass(&mut host, Some(Width::W32), None, false).unwrap();
        host.verify().unwrap();
        textures.iter().map(|d| host.mem_meta.desc_flags[d.index()].contains(DescFlags::UNIFORM_SLOT)).collect()
    }
}

/// d9fcb8a4425fc59b @0x158: the material's textures, looked up at a root constant while EXEC holds some lanes only.
#[test]
fn a_texture_the_draw_selects_is_uniform_under_any_exec() {
    let mut p = Material::new();
    let c = p.lane_differs(0);
    let some = p.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let draw = p.draw;
    let word = p.handle(0, draw, some, true);
    let texture = p.texture(0, word);
    // A table reached from a table.
    let next = p.b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[word, draw])));
    let word = p.handle(0, next, some, true);
    let nested = p.texture(0, word);
    assert_eq!(p.uniform(&[texture, nested]), [true, true]);
}

/// 59b1ba494f18c894: the handle's place in the table comes with the primitive; one console wave holds several primitives.
#[test]
fn a_texture_the_primitive_or_a_wave_operation_selects_is_not() {
    let mut p = Material::new();
    let (all, primitive) = (ValueId(0), p.primitive);
    let word = p.handle(0, primitive, all, true);
    let by_primitive = p.texture(0, word);
    let first = p.b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[primitive])));
    let word = p.handle(0, first, all, true);
    let by_first_lane = p.texture(0, word);
    let zero = p.b.value(0, Ty::U32, Op::Bits(0));
    let lane_zero = p.b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[primitive, zero])));
    let by_read_lane = p.texture(0, lane_zero);
    let c = p.lane_differs(0);
    let some = p.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let any = p.b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[some])));
    let draw = p.draw;
    let picked = p.b.value(0, Ty::U32, Op::Select { condition: any, yes: draw, no: zero });
    let by_vote = p.texture(0, picked);
    assert_eq!(p.uniform(&[by_primitive, by_first_lane, by_read_lane, by_vote]), [false; 4]);
}

/// A vector load leaves zero in the lanes EXEC excludes, helper lanes among them, and a guard does the same.
#[test]
fn a_handle_some_lanes_read_as_zero_is_not_uniform() {
    let mut p = Material::new();
    let draw = p.draw;
    let word = p.handle(0, draw, ValueId(0), false);
    let vector = p.texture(0, word);
    let word = p.handle(0, draw, ValueId(0), true);
    let guarded = p.b.value(0, Ty::U32, Op::Bitcast(word));
    p.b.m.values[guarded.index()].guard = Some(ExecMask(ValueId(0)));
    let guarded = p.texture(0, guarded);
    assert_eq!(p.uniform(&[vector, guarded]), [false, false]);
}

/// 8ba01719b71d1d35: the shader stores to a buffer that may be the material table.
#[test]
fn a_handle_the_shader_may_overwrite_is_not_uniform() {
    let mut p = Material::new();
    let (all, draw) = (ValueId(0), p.draw);
    let word = p.handle(0, draw, all, true);
    let texture = p.texture(0, word);
    let direct = p.texture(0, draw);
    p.b.effect(0, |after| global_store(after, draw, draw));
    assert_eq!(p.uniform(&[texture, direct]), [false, true]);
}

/// 94d281151ca58b4f @b105: a texture one of two paths loads; alike only when the draw takes one path.
#[test]
fn a_join_is_uniform_when_the_draw_decides_the_path() {
    for by_draw in [true, false] {
        let mut p = Material::new();
        let draw = p.draw;
        let zero = p.b.value(0, Ty::U32, Op::Bits(0));
        let condition = if by_draw { p.b.value(0, Ty::BOOL, cmp_lt(draw, zero)) } else { p.lane_differs(0) };
        let (arm, merge) = (p.b.block(), p.b.block());
        p.b.branch(0, condition, arm, merge);
        p.b.effect_phi(arm);
        let word = p.handle(arm, draw, ValueId(0), true);
        let inside = p.texture(arm, word);
        p.b.jump(arm, merge);
        p.b.effect_phi(merge);
        let joined = p.b.phi(merge, Ty::U32);
        p.b.set_phi(joined, vec![(edge_id(0, 1), zero), (edge_id(arm, 0), word)]);
        let after = p.texture(merge, joined);
        p.b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(arm))],
                no: Vec::new(),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        assert_eq!(p.uniform(&[inside, after]), [true, by_draw], "by_draw {by_draw}");
    }
}

/// 398971d1222d8f95 @b19: the ped's layers, one texture per trip; a lane that leaves early must not lend its trip to the others.
#[test]
fn a_loop_counter_is_uniform_when_the_draw_decides_the_trips() {
    for by_draw in [true, false] {
        let mut p = Material::new();
        let draw = p.draw;
        let zero = p.b.value(0, Ty::U32, Op::Bits(0));
        let one = p.b.value(0, Ty::U32, Op::Bits(1));
        let (header, body, exit) = (p.b.block(), p.b.block(), p.b.block());
        p.b.jump(0, header);
        p.b.effect_phi(header);
        let layer = p.b.phi(header, Ty::U32);
        let more = if by_draw { p.b.value(header, Ty::BOOL, cmp_lt(layer, draw)) } else { p.lane_differs(header) };
        p.b.branch(header, more, body, exit);
        p.b.effect_phi(body);
        let word = p.handle(body, layer, ValueId(0), true);
        let texture = p.texture(body, word);
        let next = p.b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[layer, one])));
        p.b.jump(body, header);
        p.b.set_phi(layer, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        p.b.effect_phi(exit);
        let last = p.texture(exit, layer);
        let alike = p.uniform(&[texture, last]);
        assert_eq!(alike, [by_draw, by_draw], "by_draw {by_draw}");
    }
}
