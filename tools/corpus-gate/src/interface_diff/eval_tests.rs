use super::fixture::{Asm, Bytes};
use super::made_up::MadeUp;
use super::world::Input;
use super::{NotFollowed, Steps, run};
use vesuvite_shader::emit_spirv::types::{exec_mode, exec_model, glsl_op, op, storage};

fn compute() -> (Asm, u32) {
    let mut a = Asm::new(exec_model::GL_COMPUTE);
    let uint = a.uint();
    let buffers = a.buffers(uint, 4);
    (a, buffers)
}

/// Runs `a` with four zeros in buffer 0 and gives what stands there after it.
fn answers(a: &Asm) -> Vec<u32> {
    let mut world = Bytes::with(&[&[0; 4]]);
    a.run(&mut world, &Input::default()).expect("followed");
    world.words(0)
}

/// `for i in 0..10 { for j in 0..10 { if i * j == 12 { break 'out } if j > i { break } sum += i * j } }`, with the exit
/// from both loops told by a phi of a phi.
#[test]
fn nested_loops_leave_early() {
    let (mut a, buffers) = compute();
    let (uint, bool) = (a.uint(), a.bool());
    let [zero, one, ten, twelve] = [0, 1, 10, 12].map(|x| a.u(x));
    a.main();
    let [entry, outer, outer_body, inner, inner_test, inner_body, inner_next, inner_done, outer_next, done] = [(); 10].map(|()| a.id());
    let [i, j, i_next, j_next, sum_outer, sum_inner, sum_next] = [(); 7].map(|()| a.id());
    a.go(op::BRANCH, &[entry]);
    a.go(op::LABEL, &[entry]);
    a.go(op::BRANCH, &[outer]);

    a.go(op::LABEL, &[outer]);
    a.go(op::PHI, &[uint, i, zero, entry, i_next, outer_next]);
    a.go(op::PHI, &[uint, sum_outer, zero, entry, sum_inner, outer_next]);
    a.go(op::LOOP_MERGE, &[done, outer_next, 0]);
    let more = a.op(op::U_LESS_THAN, bool, &[i, ten]);
    a.go(op::BRANCH_CONDITIONAL, &[more, outer_body, done]);
    a.go(op::LABEL, &[outer_body]);
    a.go(op::BRANCH, &[inner]);

    a.go(op::LABEL, &[inner]);
    a.go(op::PHI, &[uint, j, zero, outer_body, j_next, inner_next]);
    a.go(op::PHI, &[uint, sum_inner, sum_outer, outer_body, sum_next, inner_next]);
    a.go(op::LOOP_MERGE, &[inner_done, inner_next, 0]);
    let product = a.op(op::I_MUL, uint, &[i, j]);
    let hit = a.op(op::I_EQUAL, bool, &[product, twelve]);
    a.go(op::BRANCH_CONDITIONAL, &[hit, inner_done, inner_test]);
    a.go(op::LABEL, &[inner_test]);
    let past = a.op(op::U_GREATER_THAN, bool, &[j, i]);
    a.go(op::BRANCH_CONDITIONAL, &[past, inner_done, inner_body]);
    a.go(op::LABEL, &[inner_body]);
    a.go(op::BRANCH, &[inner_next]);
    a.go(op::LABEL, &[inner_next]);
    a.go(op::I_ADD, &[uint, sum_next, sum_inner, product]);
    a.go(op::I_ADD, &[uint, j_next, j, one]);
    a.go(op::BRANCH, &[inner]);

    a.go(op::LABEL, &[inner_done]);
    let out = a.op(op::PHI, bool, &[hit, inner, past, inner_test]);
    let found = a.op(op::I_EQUAL, bool, &[product, twelve]);
    let leave = a.op(op::LOGICAL_AND, bool, &[out, found]);
    a.go(op::BRANCH_CONDITIONAL, &[leave, done, outer_next]);
    a.go(op::LABEL, &[outer_next]);
    a.go(op::I_ADD, &[uint, i_next, i, one]);
    a.go(op::BRANCH, &[outer]);

    a.go(op::LABEL, &[done]);
    let last = a.op(op::PHI, uint, &[sum_outer, outer, sum_inner, inner_done]);
    a.answer(buffers, 0, last);
    a.answer(buffers, 1, i);
    a.answer(buffers, 2, j);
    a.end();

    let mut want = [0, 10, 0, 0];
    'out: for i in 0..10 {
        for j in 0..10 {
            if i * j == 12 {
                (want[1], want[2]) = (i, j);
                break 'out;
            }
            if j > i {
                break;
            }
            want[0] += i * j;
        }
    }
    assert_eq!(answers(&a), want);
}

#[test]
fn phis_of_one_block_read_before_any_is_written() {
    let (mut a, buffers) = compute();
    let (uint, bool) = (a.uint(), a.bool());
    let [zero, one, three, x0, y0] = [0, 1, 3, 111, 222].map(|x| a.u(x));
    a.main();
    let [entry, head, next, done, x, y, n, n_next] = [(); 8].map(|()| a.id());
    a.go(op::BRANCH, &[entry]);
    a.go(op::LABEL, &[entry]);
    a.go(op::BRANCH, &[head]);
    a.go(op::LABEL, &[head]);
    a.go(op::PHI, &[uint, x, x0, entry, y, next]);
    a.go(op::PHI, &[uint, y, y0, entry, x, next]);
    a.go(op::PHI, &[uint, n, zero, entry, n_next, next]);
    a.go(op::LOOP_MERGE, &[done, next, 0]);
    let more = a.op(op::U_LESS_THAN, bool, &[n, three]);
    a.go(op::BRANCH_CONDITIONAL, &[more, next, done]);
    a.go(op::LABEL, &[next]);
    a.go(op::I_ADD, &[uint, n_next, n, one]);
    a.go(op::BRANCH, &[head]);
    a.go(op::LABEL, &[done]);
    a.answer(buffers, 0, x);
    a.answer(buffers, 1, y);
    a.end();
    assert_eq!(answers(&a)[..2], [222, 111]);
}

/// Picks by `OpSwitch`, hands the choice through a function, and joins it with a phi.
#[test]
fn switches_and_calls_give_their_values() {
    for (selector, want) in [(4, 40 + 1), (7, 70 + 1), (5, 90 + 1)] {
        let (mut a, buffers) = compute();
        let uint = a.uint();
        let [one, forty, seventy, ninety] = [1, 40, 70, 90].map(|x| a.u(x));
        let picked = a.u(selector);
        let raise = a.id();
        a.main();
        let [four, seven, other, join] = [(); 4].map(|()| a.id());
        a.go(op::SELECTION_MERGE, &[join, 0]);
        a.go(op::SWITCH, &[picked, other, 4, four, 7, seven]);
        for label in [four, seven, other] {
            a.go(op::LABEL, &[label]);
            a.go(op::BRANCH, &[join]);
        }
        a.go(op::LABEL, &[join]);
        let value = a.op(op::PHI, uint, &[forty, four, seventy, seven, ninety, other]);
        let raised = a.op(op::FUNCTION_CALL, uint, &[raise, value]);
        a.answer(buffers, 0, raised);
        a.end();
        let parameter = a.begin(raise, uint, &[uint])[0];
        let block = a.id();
        a.go(op::LABEL, &[block]);
        let sum = a.op(op::I_ADD, uint, &[parameter, one]);
        a.go(op::RETURN_VALUE, &[sum]);
        a.go(op::FUNCTION_END, &[]);
        assert_eq!(answers(&a)[0], want, "selector {selector}");
    }
}

fn endless() -> Asm {
    let (mut a, _) = compute();
    a.main();
    let [head, next, done] = [(); 3].map(|()| a.id());
    a.go(op::BRANCH, &[head]);
    a.go(op::LABEL, &[head]);
    a.go(op::LOOP_MERGE, &[done, next, 0]);
    a.go(op::BRANCH, &[next]);
    a.go(op::LABEL, &[next]);
    a.go(op::BRANCH, &[head]);
    a.go(op::LABEL, &[done]);
    a.end();
    a
}

#[test]
fn a_loop_without_an_end_is_not_followed() {
    let module = endless().module().expect("known");
    let e = run(&module, &mut MadeUp::new(1), &Input::default(), Steps(1000)).expect_err("endless");
    assert!(e.what.contains("limit"), "{e}");
}

/// A branch no run takes holds the instruction; the module is refused all the same.
fn with_dead_code(put: impl FnOnce(&mut Asm)) -> Result<(), NotFollowed> {
    let (mut a, _) = compute();
    let (bool, no) = (a.bool(), a.id());
    a.declare(op::CONSTANT_FALSE, &[bool, no]);
    a.main();
    let [dead, done] = [(); 2].map(|()| a.id());
    a.go(op::SELECTION_MERGE, &[done, 0]);
    a.go(op::BRANCH_CONDITIONAL, &[no, dead, done]);
    a.go(op::LABEL, &[dead]);
    put(&mut a);
    a.go(op::BRANCH, &[done]);
    a.go(op::LABEL, &[done]);
    a.end();
    a.run(&mut Bytes::default(), &Input::default()).map(|_| ())
}

#[test]
fn what_is_not_known_is_never_guessed() {
    assert_eq!(with_dead_code(|_| {}), Ok(()));
    let float = |a: &mut Asm| (a.float(), a.f(1.0));
    let refused = |what: &str, put: &dyn Fn(&mut Asm)| {
        let e = with_dead_code(|a| put(a)).expect_err(what);
        assert!(e.what.contains(what), "{e} instead of {what}");
        assert_ne!(e.id, 0, "{e}");
    };
    refused("the instruction 207", &|a| {
        let (float, one) = float(a);
        a.op(op::DPDX, float, &[one]);
    });
    refused("the instruction 1", &|a| {
        let uint = a.uint();
        a.op(op::UNDEF, uint, &[]);
    });
    refused("the extended instruction 19", &|a| {
        let (float, one) = float(a);
        a.ext(glsl_op::SINH, float, &[one]);
    });
    refused("the decoration 44", &|a| {
        let one = a.u(1);
        a.decorate(one, 44, &[4]);
    });
    refused("the type", &|a| {
        a.ty(op::TYPE_RAY_QUERY_KHR, &[]);
    });
    refused("the execution mode 4463", &|a| a.mode(4463, &[16]));
    refused("denormals of another width", &|a| a.mode(4460, &[16]));
}

#[test]
fn a_killed_lane_stops_and_a_helper_stores_nothing() {
    let build = |kill: bool| {
        let mut a = Asm::new(exec_model::FRAGMENT);
        a.mode(exec_mode::ORIGIN_UPPER_LEFT, &[]);
        let uint = a.uint();
        let buffers = a.buffers(uint, 4);
        let seven = a.u(7);
        a.main();
        a.answer(buffers, 0, seven);
        if kill {
            a.go(op::KILL, &[]);
            a.go(op::FUNCTION_END, &[]);
        } else {
            a.go(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            a.answer(buffers, 1, seven);
            a.go(op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            a.end();
        }
        a
    };
    for kill in [true, false] {
        let mut world = Bytes::with(&[&[0; 4]]);
        let outcome = build(kill).run(&mut world, &Input::default()).expect("followed");
        assert!(outcome.discarded);
        assert_eq!((world.words(0), world.discards), (vec![7, 0, 0, 0], 1));
    }
}

#[test]
fn variables_hold_what_was_put_and_zero_before() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let four = a.u(4);
    let array = a.ty(op::TYPE_ARRAY, &[uint, four]);
    let shared = a.variable(storage::WORKGROUP, array);
    let [one, three, nine, past] = [1, 3, 9, 4].map(|x| a.u(x));
    a.main();
    a.store(storage::WORKGROUP, uint, shared, &[one], nine);
    a.store(storage::WORKGROUP, uint, shared, &[past], nine);
    for (at, index) in [(0, one), (1, three), (2, past)] {
        let x = a.load(storage::WORKGROUP, uint, shared, &[index]);
        a.answer(buffers, at, x);
    }
    let whole = a.op(op::LOAD, array, &[shared]);
    let x = a.op(op::COMPOSITE_EXTRACT, uint, &[whole, 1]);
    a.answer(buffers, 3, x);
    a.end();
    let mut world = Bytes::with(&[&[5; 4]]);
    let outcome = a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0), [9, 0, 0, 9]);
    assert_eq!(outcome.out_of_range, 2, "one store and one load past the end");
}

#[test]
fn a_lane_alone_is_its_whole_subgroup() {
    let (mut a, buffers) = compute();
    let (uint, bool) = (a.uint(), a.bool());
    let ballot = a.vector(uint, 4);
    let (scope, x) = (a.u(3), a.u(77));
    let yes = a.id();
    a.declare(op::CONSTANT_TRUE, &[bool, yes]);
    a.main();
    let all = a.op(op::GROUP_NON_UNIFORM_BALLOT, ballot, &[scope, yes]);
    let first = a.op(op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB, uint, &[scope, all]);
    a.answer(buffers, 0, first);
    let low = a.op(op::COMPOSITE_EXTRACT, uint, &[all, 0]);
    a.answer(buffers, 1, low);
    let sum = a.op(op::GROUP_NON_UNIFORM_I_ADD, uint, &[scope, 0, x]);
    a.answer(buffers, 2, sum);
    let before = a.op(op::GROUP_NON_UNIFORM_I_ADD, uint, &[scope, 2, x]);
    a.answer(buffers, 3, before);
    a.end();
    let mut world = Bytes::with(&[&[0; 4]]);
    a.run(&mut world, &Input { lane: 13, ..Input::default() }).expect("followed");
    assert_eq!(world.words(0), [13, 1 << 13, 77, 0]);
}

#[test]
fn casts_and_vectors_keep_their_bits() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let short = a.ty(op::TYPE_INT, &[16, 0]);
    let long = a.ty(op::TYPE_INT, &[64, 0]);
    let (shorts, pair, four) = (a.vector(short, 2), a.vector(uint, 2), a.vector(uint, 4));
    let wide = a.constant(long, &[0x1111_2222, 0x3333_4444]);
    a.main();
    let two = a.op(op::BITCAST, pair, &[wide]);
    let high = a.op(op::COMPOSITE_EXTRACT, uint, &[two, 1]);
    a.answer(buffers, 0, high);
    let halves = a.op(op::BITCAST, shorts, &[high]);
    let half = a.op(op::COMPOSITE_EXTRACT, short, &[halves, 0]);
    let half = a.op(op::U_CONVERT, uint, &[half]);
    a.answer(buffers, 1, half);
    let all = a.op(op::COMPOSITE_CONSTRUCT, four, &[two, half, high]);
    let turned = a.op(op::VECTOR_SHUFFLE, pair, &[all, two, 2, 4]);
    let back = a.op(op::BITCAST, long, &[turned]);
    let low = a.op(op::U_CONVERT, uint, &[back]);
    a.answer(buffers, 2, low);
    let last = a.op(op::COMPOSITE_EXTRACT, uint, &[turned, 1]);
    a.answer(buffers, 3, last);
    a.end();
    assert_eq!(answers(&a), [0x3333_4444, 0x4444, 0x4444, 0x1111_2222]);
}

#[test]
fn a_seed_gives_one_world() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let [zero, one] = [0, 1].map(|x| a.u(x));
    a.main();
    let x = a.load(storage::STORAGE_BUFFER, uint, buffers, &[one, zero, zero]);
    a.answer(buffers, 0, x);
    a.end();
    let module = a.module().expect("known");
    let go = |seed: u64| {
        let mut world = MadeUp::new(seed);
        let input = world.input(&module);
        run(&module, &mut world, &input, Steps(1000)).expect("followed");
        format!("{world:?}{input:?}")
    };
    assert_eq!(go(3), go(3));
    assert_ne!(go(3), go(4));
    let mut world = MadeUp::new(3);
    run(&module, &mut world, &Input::default(), Steps(1000)).expect("followed");
    assert_eq!(module.accesses().map(|(at, _)| at).collect::<Vec<_>>(), world.ran.into_iter().collect::<Vec<_>>());
}

#[test]
fn a_variable_starts_with_its_constant() {
    let (mut a, buffers) = compute();
    let uint = a.uint();
    let two = a.u(2);
    let array = a.ty(op::TYPE_ARRAY, &[uint, two]);
    let [six, eight, nothing] = [6, 8, 0].map(|x| if x == 0 { a.id() } else { a.u(x) });
    a.declare(op::CONSTANT_NULL, &[array, nothing]);
    let pair = a.id();
    a.declare(op::CONSTANT_COMPOSITE, &[array, pair, six, eight]);
    let zeroed = a.initial(storage::WORKGROUP, array, nothing);
    let filled = a.initial(storage::PRIVATE, array, pair);
    let one = a.u(1);
    a.main();
    let x = a.load(storage::WORKGROUP, uint, zeroed, &[one]);
    a.answer(buffers, 0, x);
    let x = a.load(storage::PRIVATE, uint, filled, &[one]);
    a.answer(buffers, 1, x);
    a.end();
    let mut world = Bytes::with(&[&[5; 2]]);
    a.run(&mut world, &Input::default()).expect("followed");
    assert_eq!(world.words(0), [0, 8]);
}
