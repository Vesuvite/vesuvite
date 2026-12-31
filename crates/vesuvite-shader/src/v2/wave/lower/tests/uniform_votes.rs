use std::collections::BTreeMap;

use super::workgroup_oracle::run_workgroup;
use super::*;
use crate::v2::opt::post::{PostCtx, uniform_votes};
use crate::v2::wave::barriers::Uniformity;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

/// Wave `w` makes `w + 1` passes, each storing `lane + pass` where its lanes collide, `lds[2 * w + (lane & 1)]`; `lds[4 + ..]` gets its passes.
fn colliding_stores_in_a_loop() -> Module {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let [zero, one, two, three] = [0, 1, 2, 3].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let column = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[odd, two])));
    let row = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[wave, three])));
    let address = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[row, column])));
    let passes = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[wave, one])));
    let [head, body, brk, cont, exit] = [(); 5].map(|()| b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let pass = b.phi(head, Ty::U32);
    b.jump(head, body);
    b.effect_phi(body);
    let data = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[lane, pass])));
    b.effect(body, |a| lds_store(a, address, data));
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[pass, one])));
    let done = b.value(body, Ty::BOOL, cmp_eq(next, passes));
    b.branch(body, done, brk, cont);
    let edge = |to: usize| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(edge(exit));
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(edge(head));
    b.set_phi(pass, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.effect_phi(exit);
    let made = b.phi(exit, Ty::U32);
    b.set_phi(made, vec![(edge_id(brk, 0), next)]);
    let sixteen = b.value(exit, Ty::U32, Op::Bits(16));
    let after = b.value(exit, Ty::U32, Op::Int(IntOp::Add, args(&[address, sixteen])));
    b.effect(exit, |a| lds_store(a, after, made));
    b.m.lds_bytes = 32;
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

/// Whether some branch reads a subgroup vote on a word only a `VoteRead` in its block gives.
fn votes_on_readbacks(host: &HostModule) -> usize {
    let m = &host.module;
    let value = |v: ValueId| &m.values[v.index()].op;
    let wraps = |c: ValueId| match value(c) {
        Op::Host(HostOp::SubgroupAnyBool { pred }) => matches!(value(*pred), Op::Int(IntOp::Cmp { .. }, _)),
        _ => false,
    };
    m.blocks.iter().filter(|b| matches!(b.terminator, Terminator::If { condition, .. } if wraps(condition))).count()
}

#[test]
fn a_split_if_and_loop_compute_the_same_with_uniform_votes() {
    let (one_wave, _) = colliding_lds_store(128, false, true);
    let cases = [
        ("if", one_wave, &[62, 63, 0, 0][..]),
        ("loop", colliding_stores_in_a_loop(), &[62, 63, 127, 128, 1, 1, 2, 2]),
    ];
    for (name, m, want) in cases {
        let plan = |disable_opt: bool| {
            let mut o = options(split_target());
            o.disable_opt = disable_opt;
            // `post::loop_caps` cannot steer a capped loop around the waterfalls of an ordered LDS store.
            o.loops.limit = 0;
            let plan = WavePlan::seal(Wave.lower(clone_module(&m), o).unwrap());
            assert_eq!(plan.model(), WaveModel::SplitExchange, "{name}");
            encode_and_validate(&plan, name);
            plan
        };
        let (optimized, plain) = (plan(false), plan(true));
        assert!(votes_on_readbacks(optimized.host()) > votes_on_readbacks(plain.host()), "{name}: opt::post wraps a vote");
        let (without, mut with) = (relower(&plain), relower(&plain));
        let ctx = PostCtx::new(plain.execution(), plain.route(), 16384, &NO_UNIFORMITY, 0);
        let dom = Dominance::forward(&with.module);
        let remap = uniform_votes::run_with_dom(&mut with, &ctx, &dom);
        assert!(remap.new_len() > without.module.values.len(), "{name}: the pass alone wraps a vote");
        with.verify().unwrap();
        for seed in 0..8 {
            for (route, host) in [("without", &without), ("with", &with), ("plain", plain.host()), ("optimized", optimized.host())] {
                let ran = run_workgroup(host, seed, &[], &BTreeMap::new());
                assert_eq!((&ran.lds[..], ran.races), (want, 0), "{name} {route} seed={seed}");
            }
        }
    }
}
