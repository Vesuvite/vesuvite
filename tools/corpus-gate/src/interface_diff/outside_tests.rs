use super::fixture::{Asm, Bytes, Seen, TEXELS, buffer};
use super::module::Name;
use super::world::{Input, Place, View};
use vesuvite_shader::emit_spirv::types::{builtin, dec, dim, exec_mode, exec_model, glsl_op, img_op, op, storage};

const PSB: u32 = storage::PHYSICAL_STORAGE_BUFFER;

fn compute() -> (Asm, u32) {
    let mut a = Asm::new(exec_model::GL_COMPUTE);
    let uint = a.uint();
    let buffers = a.buffers(uint, 4);
    (a, buffers)
}

#[test]
fn addresses_of_64_bits_reach_memory() {
    const BASE: u64 = 0x12_3456_7000;
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let long = a.ty(op::TYPE_INT, &[64, 0]);
    let pair = a.vector(uint, 2);
    // struct { uint head; uvec2 rows[] at byte 16, 32 apart }
    let rows = a.id();
    a.declare(op::TYPE_RUNTIME_ARRAY, &[rows, pair]);
    a.decorate(rows, dec::ARRAY_STRIDE, &[32]);
    let block = a.id();
    a.declare(op::TYPE_STRUCT, &[block, uint, rows]);
    a.decorate(block, dec::BLOCK, &[]);
    a.decorate_member(block, 0, dec::OFFSET, &[0]);
    a.decorate_member(block, 1, dec::OFFSET, &[16]);
    let to_block = a.pointer(PSB, block);
    let base = a.constant(long, &[BASE as u32, (BASE >> 32) as u32]);
    let [one, two] = [1, 2].map(|x| a.u(x));
    a.main();
    let p = a.op(op::CONVERT_U_TO_PTR, to_block, &[base]);
    let to_pair = a.pointer(PSB, pair);
    let row = a.op(op::ACCESS_CHAIN, to_pair, &[p, one, two]);
    let v = a.op(op::LOAD, pair, &[row, 2, 4]);
    let x = a.op(op::COMPOSITE_EXTRACT, uint, &[v, 1]);
    a.answer(buffers, 0, x);
    let to_uint = a.pointer(PSB, uint);
    let part = a.op(op::ACCESS_CHAIN, to_uint, &[row, one]);
    a.go(op::STORE, &[part, two, 2, 4]);
    let back = a.op(op::CONVERT_PTR_TO_U, long, &[part]);
    let low = a.op(op::U_CONVERT, uint, &[back]);
    a.answer(buffers, 1, low);
    a.end();
    let at = BASE + 16 + 2 * 32;
    let mut world = Bytes::with(&[&[0; 4]]);
    for (i, byte) in (0..).zip([[1, 2, 3, 4], [5, 6, 7, 8]].concat()) {
        world.memory.insert(at + i, byte);
    }
    a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0)[..2], [0x0807_0605, at as u32 + 4]);
    assert_eq!(world.seen[0], Seen::Load(Place::Address(at), 8, false));
    assert_eq!((0..4).map(|i| world.memory[&(at + 4 + i)]).collect::<Vec<_>>(), [2, 0, 0, 0]);
}

#[test]
fn a_read_past_a_buffer_gives_zero_and_its_length_is_asked() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let [zero, one, five] = [0, 1, 5].map(|x| a.u(x));
    a.main();
    for (at, index) in [(0, one), (1, five)] {
        let x = a.load(storage::STORAGE_BUFFER, uint, buffers, &[one, zero, index]);
        a.answer(buffers, at, x);
    }
    let block = a.element(buffers);
    let whole = a.chain(storage::STORAGE_BUFFER, block, buffers, &[one]);
    let length = a.op(op::ARRAY_LENGTH, uint, &[whole, 0]);
    a.answer(buffers, 2, length);
    a.end();
    let mut world = Bytes::with(&[&[9; 4], &[11, 22, 33]]);
    a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0), [22, 0, 3, 9]);
    assert_eq!(world.seen[2], Seen::Load(Place::View { view: buffer(1), byte: 20 }, 4, false));
    assert!(world.seen.contains(&Seen::Size(buffer(1), false)));
}

/// `NonUniform` on the pointer of a load reaches the world, and is missing where it is missing.
#[test]
fn the_mark_of_an_access_is_handed_on() {
    for marked in [false, true] {
        let (mut a, buffers) = compute();
        let uint = a.uint();
        let [zero, one] = [0, 1].map(|x| a.u(x));
        a.main();
        let p = a.chain(storage::STORAGE_BUFFER, uint, buffers, &[one, zero, zero]);
        if marked {
            a.decorate(p, dec::NON_UNIFORM, &[]);
        }
        let x = a.op(op::LOAD, uint, &[p]);
        a.answer(buffers, 0, x);
        a.end();
        let mut world = Bytes::with(&[&[0; 4], &[7]]);
        a.run(&mut world, &Input::default()).expect("followed");
        assert_eq!(world.seen, [
            Seen::Load(Place::View { view: buffer(1), byte: 0 }, 4, marked),
            Seen::Store(Place::View { view: buffer(0), byte: 0 }, vec![7, 0, 0, 0], false),
        ]);
    }
}

fn image(a: &mut Asm, sampled: u32) -> u32 {
    let uint = a.uint();
    a.ty(op::TYPE_IMAGE, &[uint, dim::DIM_2D, 0, 0, 0, sampled, 0])
}

#[test]
fn an_image_is_fetched_sampled_and_written() {
    let (mut a, buffers) = compute();
    let (uint, float, sampled, stored) = (a.uint(), a.float(), image(&mut a, 1), image(&mut a, 2));
    let (pair, four, place) = (a.vector(uint, 2), a.vector(uint, 4), a.vector(float, 2));
    let sampler = a.ty(op::TYPE_SAMPLER, &[]);
    let with_sampler = a.ty(op::TYPE_SAMPLED_IMAGE, &[sampled]);
    let textures = a.descriptors(storage::UNIFORM_CONSTANT, sampled, 0);
    let targets = a.descriptors(storage::UNIFORM_CONSTANT, stored, TEXELS);
    let samplers = a.descriptors(storage::UNIFORM_CONSTANT, sampler, 4);
    let [three, eight, nine] = [3, 8, 9].map(|x| a.u(x));
    let half = a.f(0.5);
    a.main();
    let texture = a.load(storage::UNIFORM_CONSTANT, sampled, textures, &[eight]);
    a.decorate(texture, dec::NON_UNIFORM, &[]);
    let at = a.op(op::COMPOSITE_CONSTRUCT, pair, &[three, nine]);
    let texel = a.op(op::IMAGE_FETCH, four, &[texture, at, img_op::LOD, three]);
    let x = a.op(op::COMPOSITE_EXTRACT, uint, &[texel, 2]);
    a.answer(buffers, 0, x);

    let filter = a.load(storage::UNIFORM_CONSTANT, sampler, samplers, &[three]);
    let both = a.op(op::SAMPLED_IMAGE, with_sampler, &[texture, filter]);
    let point = a.op(op::COMPOSITE_CONSTRUCT, place, &[half, half]);
    a.op(op::IMAGE_SAMPLE_EXPLICIT_LOD, four, &[both, point, img_op::GRAD | img_op::OFFSET, point, point, at]);

    let target = a.load(storage::UNIFORM_CONSTANT, stored, targets, &[nine]);
    a.go(op::IMAGE_WRITE, &[target, at, texel, img_op::NON_PRIVATE_TEXEL]);
    a.end();

    let mut world = Bytes { texel: [10, 20, 30, 40], ..Bytes::with(&[&[0; 4]]) };
    a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0)[0], 30);
    let images: Vec<_> = world.seen.iter().filter_map(|s| if let Seen::Image(o, i, marked) = s { Some((*o, i, *marked)) } else { None }).collect();
    let [(op::IMAGE_FETCH, fetch, true), (op::IMAGE_SAMPLE_EXPLICIT_LOD, sample, false), (op::IMAGE_WRITE, write, false)] = images[..] else {
        panic!("{images:?}")
    };
    let view = |binding, slot| View { set: 0, binding, slot };
    assert_eq!((fetch.view, &fetch.coordinates, &fetch.operands), (view(0, 8), &vec![3, 9], &vec![(img_op::LOD, vec![3])]));
    let half = u64::from(0.5f32.to_bits());
    assert_eq!((sample.view, sample.marked, sample.sampler), (view(0, 8), true, Some((view(4, 3), false))));
    assert_eq!(sample.operands, [(img_op::GRAD, vec![half; 4]), (img_op::OFFSET, vec![3, 9])]);
    assert_eq!((write.view, &write.texel, write.operands.len()), (view(TEXELS, 9), &vec![10, 20, 30, 40], 0));
}

#[test]
fn atomics_give_what_stood_there_and_leave_the_sum() {
    let (mut a, buffers) = compute();
    let (uint, stored) = (a.uint(), image(&mut a, 2));
    let pair = a.vector(uint, 2);
    let shared = a.variable(storage::WORKGROUP, uint);
    let targets = a.descriptors(storage::UNIFORM_CONSTANT, stored, TEXELS);
    let [zero, one, two, five] = [0, 1, 2, 5].map(|x| a.u(x));
    a.main();
    let p = a.chain(storage::STORAGE_BUFFER, uint, buffers, &[zero, zero, two]);
    let old = a.op(op::ATOMIC_I_ADD, uint, &[p, one, zero, five]);
    a.answer(buffers, 0, old);
    let swapped = a.op(op::ATOMIC_COMPARE_EXCHANGE, uint, &[p, one, zero, zero, one, two]);
    a.answer(buffers, 1, swapped);
    for _ in 0..2 {
        a.op(op::ATOMIC_I_ADD, uint, &[shared, two, zero, five]);
    }
    let sum = a.op(op::ATOMIC_LOAD, uint, &[shared, two, zero]);
    a.answer(buffers, 3, sum);
    let image = a.chain(storage::UNIFORM_CONSTANT, stored, targets, &[five]);
    let at = a.op(op::COMPOSITE_CONSTRUCT, pair, &[one, two]);
    let to_texel = a.pointer(storage::IMAGE, uint);
    let texel = a.op(op::IMAGE_TEXEL_POINTER, to_texel, &[image, at, zero]);
    a.op(op::ATOMIC_U_MAX, uint, &[texel, one, zero, five]);
    a.end();
    let mut world = Bytes::with(&[&[0, 0, 40, 0]]);
    a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0), [40, 45, 45, 10], "45 is not 2, so the exchange leaves it");
    let Some(Seen::ImageAtomic(image, atomic, false)) = world.seen.last() else { panic!("{:?}", world.seen) };
    assert_eq!((image.view, &image.coordinates, atomic.op, atomic.value), (View { set: 0, binding: TEXELS, slot: 5 }, &vec![1, 2], op::ATOMIC_U_MAX, 5));
}

#[test]
fn push_data_and_inputs_are_asked_for_by_place() {
    let mut a = Asm::new(exec_model::FRAGMENT);
    a.mode(exec_mode::ORIGIN_UPPER_LEFT, &[]);
    let (uint, float) = (a.uint(), a.float());
    let (pair, four) = (a.vector(float, 2), a.vector(float, 4));
    let buffers = a.buffers(uint, 4);
    let sixteen = a.u(16);
    let words = a.id();
    a.declare(op::TYPE_ARRAY, &[words, uint, sixteen]);
    a.decorate(words, dec::ARRAY_STRIDE, &[4]);
    let block = a.id();
    a.declare(op::TYPE_STRUCT, &[block, words]);
    a.decorate_member(block, 0, dec::OFFSET, &[8]);
    let push = a.variable(storage::PUSH_CONSTANT, block);
    let varying = a.named(storage::INPUT, pair, dec::LOCATION, 3);
    a.decorate(varying, dec::COMPONENT, &[1]);
    let three = a.u(3);
    let corners = a.ty(op::TYPE_ARRAY, &[pair, three]);
    let corner = a.named(storage::INPUT, corners, dec::LOCATION, 5);
    a.decorate(corner, dec::PER_VERTEX_KHR, &[]);
    let position = a.named(storage::INPUT, four, dec::BUILTIN, builtin::FRAG_COORD);
    let [zero, one, two] = [0, 1, 2].map(|x| a.u(x));
    a.main();
    let word = a.load(storage::PUSH_CONSTANT, uint, push, &[zero, two]);
    a.answer(buffers, 0, word);
    let y = a.load(storage::INPUT, float, position, &[one]);
    let y = a.op(op::BITCAST, uint, &[y]);
    a.answer(buffers, 1, y);
    let v = a.op(op::LOAD, pair, &[varying]);
    let v = a.op(op::COMPOSITE_EXTRACT, float, &[v, 1]);
    let v = a.op(op::CONVERT_F_TO_U, uint, &[v]);
    a.answer(buffers, 2, v);
    let v = a.ext(glsl_op::INTERPOLATE_AT_CENTROID, pair, &[varying]);
    let v = a.op(op::COMPOSITE_EXTRACT, float, &[v, 0]);
    let v = a.op(op::CONVERT_F_TO_U, uint, &[v]);
    a.answer(buffers, 3, v);
    let all = a.op(op::LOAD, corners, &[corner]);
    let v = a.op(op::COMPOSITE_EXTRACT, float, &[all, 2, 1]);
    let v = a.op(op::CONVERT_F_TO_U, uint, &[v]);
    a.answer(buffers, 4, v);
    a.end();
    let mut world = Bytes { push: vec![0, 1, 2, 3, 44], ..Bytes::with(&[&[0; 5]]) };
    let mut input = Input::default();
    let e = a.run(&mut world, &input).expect_err("no position");
    assert_eq!((e.what.as_str(), e.id), ("no value for the built-in 15", position));
    input.built_ins.insert(builtin::FRAG_COORD, [1, 2, 3, 4]);
    a.run(&mut world, &input).expect("followed");
    // Location 3, component 1, number 1 of the vector; number 0 of it at the centroid; location 5, corner 2, number 1.
    assert_eq!(world.words(0), [44, 2, 311, 1310, 5021]);
}

#[test]
fn outputs_come_out_as_they_stand_at_the_end() {
    let mut a = Asm::new(exec_model::MESH_EXT);
    a.mode(exec_mode::OUTPUT_TRIANGLES_EXT, &[]);
    a.mode(exec_mode::OUTPUT_VERTICES, &[3]);
    a.mode(exec_mode::OUTPUT_PRIMITIVES_EXT, &[1]);
    let float = a.float();
    let four = a.vector(float, 4);
    let three = a.u(3);
    let block = a.id();
    a.declare(op::TYPE_STRUCT, &[block, four, float]);
    a.decorate(block, dec::BLOCK, &[]);
    a.decorate_member(block, 0, dec::BUILTIN, &[builtin::POSITION]);
    a.decorate_member(block, 1, dec::BUILTIN, &[builtin::CLIP_DISTANCE]);
    let vertices = a.ty(op::TYPE_ARRAY, &[block, three]);
    let positions = a.variable(storage::OUTPUT, vertices);
    let colours = a.ty(op::TYPE_ARRAY, &[four, three]);
    let colour = a.named(storage::OUTPUT, colours, dec::LOCATION, 2);
    let [zero, one, two] = [0, 1, 2].map(|x| a.u(x));
    let [x, y] = [1.5, 2.5].map(|x| a.f(x));
    a.main();
    a.go(op::SET_MESH_OUTPUTS_EXT, &[three, one]);
    let v = a.op(op::COMPOSITE_CONSTRUCT, four, &[x, x, x, y]);
    a.store(storage::OUTPUT, four, positions, &[two, zero], v);
    a.store(storage::OUTPUT, float, positions, &[two, zero, one], y);
    a.store(storage::OUTPUT, float, colour, &[one, two], x);
    a.end();
    let mut world = Bytes::default();
    a.run(&mut world, &Input::default()).expect("followed");
    let [x, y] = [1.5f32, 2.5].map(|x| u64::from(x.to_bits()));
    let position = |part: u32, value| (Name::BuiltIn(builtin::POSITION), vec![2, part], value);
    assert_eq!(world.exports, [
        position(0, x),
        position(1, y),
        position(2, x),
        position(3, y),
        (Name::Location { location: 2, component: 0 }, vec![1, 2], x),
    ]);
    assert_eq!(world.mesh, Some((3, 1)));
}

#[test]
fn the_static_accesses_leave_out_the_lanes_own_memory() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let own = a.variable(storage::PRIVATE, uint);
    let one = a.u(1);
    a.main();
    a.go(op::STORE, &[own, one]);
    let x = a.op(op::LOAD, uint, &[own]);
    a.answer(buffers, 0, x);
    a.end();
    let accesses: Vec<u16> = a.module().expect("known").accesses().map(|(_, code)| code).collect();
    assert_eq!(accesses, [op::STORE]);
}
