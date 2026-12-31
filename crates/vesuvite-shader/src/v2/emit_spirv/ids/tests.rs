use super::*;
use super::super::types::TypeKey;

fn count(body: &Body, opcode: u16) -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < body.words.len() {
        n += usize::from(body.words[i] as u16 == opcode);
        i += (body.words[i] >> 16) as usize;
    }
    n
}

#[test]
fn phi_value_patches_rewrite_direct_and_transitive_operands() {
    let mut body = Body { words: vec![0; 6], ..Body::default() };
    body.record_phi_val_patch(1, 10);
    body.record_phi_val_patch(3, 10);
    body.record_phi_val_patch(4, 20);
    assert_eq!(body.phi_val_refs(10), 2);
    assert!(body.patch_phi_val(10, 20));
    assert_eq!((body.words[1], body.words[3], body.words[4]), (20, 20, 0));
    assert_eq!(body.phi_val_refs(10), 0);
    assert_eq!(body.phi_val_refs(20), 3, "a still-pending replacement inherits the rewritten operands");
    assert!(body.patch_phi_val(20, 30));
    assert_eq!((body.words[1], body.words[3], body.words[4]), (30, 30, 30));
    assert!(!body.patch_phi_val(10, 40), "a settled placeholder has no operands left");
    assert_eq!(body.words, vec![0, 30, 0, 30, 30, 0]);
}

#[test]
fn rebind_replaces_a_forward_placeholder_and_layout_records_the_final_id() {
    let mut spv = Spv::new();
    let mut ids = ValueIds::default();
    let v = ValueId(7);
    let r = ids.get(&mut spv, v);
    assert_eq!(ids.get(&mut spv, v), r);
    assert_eq!(ids.forward_reads(r), 2);
    assert_eq!(ids.undefined(), Some(v));
    assert!(!ids.is_defined(v));
    let id = spv.id();
    ids.rebind(v, id);
    ids.define(v, id);
    assert_eq!(ids.forward_reads(r), 0);
    assert_eq!(ids.lookup(v), Some(id));
    assert!(ids.is_defined(v));
    assert_eq!(ids.layout(), vec![(Lanes::Native, v, id)], "the layout never names the discarded placeholder");
    assert_eq!(ids.undefined(), None);
    assert_eq!(ids.get(&mut spv, v), id);
    assert_eq!(ids.forward_reads(id), 0, "reads of a defined value are not forward reads");
    let w = ValueId(8);
    let p = ids.get(&mut spv, w);
    ids.define(w, p);
    assert_eq!(ids.forward_reads(p), 0, "defining a value under its placeholder settles it");
    let mut sized = ValueIds::new(4);
    let a = ValueId(2);
    let aid = spv.id();
    assert!(sized.alias(a, aid));
    assert!(sized.alias(a, aid));
    assert!(!sized.alias(a, spv.id()));
    sized.define(a, aid);
    assert_eq!(sized.lookup(a), Some(aid));
    assert_eq!(sized.layout(), vec![(Lanes::Native, a, aid)]);
}

#[test]
fn body_op_emits_flat_one_to_one_without_raw_id_cse() {
    let mut spv = Spv::new();
    let mut body = Body::default();
    let (u, x, y) = (spv.u32(), spv.uc(3), spv.uc(5));
    let (b0, b1) = (spv.id(), spv.id());
    body.label(b0);
    let a = body.op(&mut spv, op::I_ADD, u, &[x, y]);
    let b = body.op(&mut spv, op::I_ADD, u, &[x, y]);
    assert_ne!(a, b, "same-block calls emit 1:1 without raw-ID CSE");
    body.label(b1);
    let c = body.op(&mut spv, op::I_ADD, u, &[x, y]);
    assert_ne!(c, a);
    assert_ne!(c, b);
    assert_eq!(count(&body, op::I_ADD), 3);
}

#[test]
fn glsl_fma_is_decorated_no_contraction() {
    let mut spv = Spv::new();
    let mut body = Body::default();
    let f = spv.f32();
    let one = spv.fc(1.0);
    let fma = body.ext(&mut spv, f, glsl::FMA, &[one, one, one]);
    let min = body.ext(&mut spv, f, glsl::N_MIN, &[one, one]);
    body.flush_contraction(&mut spv);
    let mut found_fma = false;
    let mut found_min = false;
    let mut i = 0;
    while i < spv.annotations.len() {
        let wc = (spv.annotations[i] >> 16) as usize;
        let opc = (spv.annotations[i] & 0xffff) as u16;
        if opc == op::DECORATE && wc >= 3 && spv.annotations[i + 2] == dec::NO_CONTRACTION {
            if spv.annotations[i + 1] == fma {
                found_fma = true;
            }
            if spv.annotations[i + 1] == min {
                found_min = true;
            }
        }
        i += wc;
    }
    assert!(found_fma, "GLSL.Fma must carry NoContraction");
    assert!(!found_min, "non-FMA ext insts must not carry NoContraction");
}

#[test]
fn a_multiply_feeding_several_adds_is_recorded_and_decorated_once() {
    let mut spv = Spv::new();
    let mut body = Body::default();
    let f = spv.f32();
    let one = spv.fc(1.0);
    body.label(spv.id());
    let m = body.op(&mut spv, op::F_MUL, f, &[one, one]);
    let neg = body.op(&mut spv, op::F_NEGATE, f, &[m]);
    body.op(&mut spv, op::F_ADD, f, &[m, one]);
    body.op(&mut spv, op::F_SUB, f, &[one, m]);
    body.op(&mut spv, op::F_ADD, f, &[neg, m]);
    assert_eq!(body.no_contraction, vec![m], "one multiply, one record");
    let decorated = |spv: &Spv| {
        let mut n = 0;
        let mut i = 0;
        while i < spv.annotations.len() {
            let wc = (spv.annotations[i] >> 16) as usize;
            n += usize::from(spv.annotations[i] as u16 == op::DECORATE && spv.annotations[i + 1] == m && spv.annotations[i + 2] == dec::NO_CONTRACTION);
            i += wc;
        }
        n
    };
    body.flush_contraction(&mut spv);
    assert_eq!(decorated(&spv), 1);
    assert!(body.no_contraction.is_empty());
    body.mark_no_contraction(m);
    assert_eq!(body.no_contraction, vec![m], "a flush resets the set, so a later request records again");
    let far = spv.id() + 1000;
    body.mark_no_contraction(far);
    body.mark_no_contraction(far);
    assert_eq!(body.no_contraction, vec![m, far]);
}

#[test]
fn ext_operands_past_the_stack_buffer_are_kept() {
    let mut spv = Spv::new();
    let mut body = Body::default();
    let f = spv.f32();
    let one = spv.fc(1.0);
    body.label(spv.id());
    for n in 1..=6 {
        let args = vec![one; n];
        let id = body.ext(&mut spv, f, glsl::N_MIN, &args);
        let at = body.words.len() - (n + 5);
        assert_eq!(body.words[at] >> 16, n as u32 + 5, "{n} operands");
        assert_eq!(&body.words[at + 1..], [&[f, id, spv.glsl(), glsl::N_MIN][..], &args].concat().as_slice());
    }
}

#[test]
fn a_freely_contracting_body_tracks_only_explicit_requests() {
    let mut spv = Spv::new();
    let mut body = Body { contract_freely: true, ..Body::default() };
    let f = spv.f32();
    let one = spv.fc(1.0);
    let m = body.op(&mut spv, op::F_MUL, f, &[one, one]);
    body.op(&mut spv, op::F_ADD, f, &[m, one]);
    body.ext(&mut spv, f, glsl::FMA, &[one, one, one]);
    assert!(body.no_contraction.is_empty(), "the host may fuse FMul + FAdd and split GLSL.Fma");
    let s = body.op(&mut spv, op::F_ADD, f, &[one, one]);
    body.no_contraction.push(s);
    assert_eq!(body.no_contraction, vec![s], "an exact sum still asks for NoContraction");
}

#[test]
fn position_arithmetic_of_every_width_is_marked_whatever_reads_it() {
    let mut spv = Spv::new();
    let h = spv.ty(TypeKey::Float(16));
    let f = spv.f32();
    let one = spv.fc(1.0);
    for ty in [f, h, spv.vec(h, 2), spv.vec(f, 3), spv.f64()] {
        let mut body = Body { contract_freely: true, own_rounding: true, ..Body::default() };
        let ops = [op::F_MUL, op::F_ADD, op::F_SUB].map(|o| body.op(&mut spv, o, ty, &[one, one]));
        let fma = body.ext(&mut spv, ty, glsl::FMA, &[one, one, one]);
        body.op(&mut spv, op::F_NEGATE, ty, &[one]);
        assert_eq!(body.no_contraction, [&ops[..], &[fma]].concat(), "type %{ty}");
    }
}

#[test]
fn a_freely_contracting_body_keeps_f16_and_f64_single_rounding() {
    let mut spv = Spv::new();
    let h = spv.ty(TypeKey::Float(16));
    let d = spv.f64();
    for t in [h, d] {
        let mut body = Body { contract_freely: true, ..Body::default() };
        let one = spv.constant(t, if t == d { &[0, 0x3ff0_0000] } else { &[0x3c00] });
        let m = body.op(&mut spv, op::F_MUL, t, &[one, one]);
        body.op(&mut spv, op::F_ADD, t, &[m, one]);
        let fma = body.ext(&mut spv, t, glsl::FMA, &[one, one, one]);
        assert_eq!(body.no_contraction, vec![m, fma], "f16/f64 FMul + FAdd and GLSL.Fma keep NoContraction");
    }
}
