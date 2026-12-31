use super::*;

/// Each instruction of `words` as (opcode, operands).
fn insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        out.push((words[i] as u16, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

#[test]
fn scalar_helpers_and_constant_share_deduplicated_ids() {
    let mut s = Spv::new();
    let (u, i, f, d, h, l, b) = (s.u32(), s.i32(), s.f32(), s.f64(), s.f16(), s.u64(), s.bool());
    assert_eq!(s.uc(7), s.constant(u, &[7]));
    assert_eq!(s.constant(u, &[9]), s.uc(9));
    assert_eq!(s.ic(-3), s.constant(i, &[(-3i32) as u32]));
    assert_eq!(s.fc(1.5), s.constant(f, &[1.5f32.to_bits()]));
    let bits = 2.25f64.to_bits();
    assert_eq!(s.dc(2.25), s.constant(d, &[bits as u32, (bits >> 32) as u32]));
    assert_eq!(s.constant(h, &[0x3c00]), s.constant(h, &[0x3c00]));
    assert_eq!(s.constant(l, &[1, 2]), s.constant(l, &[1, 2]));
    assert_ne!(s.constant(l, &[1, 2]), s.constant(d, &[1, 2]), "u64 and f64 bits are distinct constants");
    assert_ne!(s.uc(1), s.ic(1), "u32 and i32 are distinct constants");
    assert_ne!(s.uc(0x3f80_0000), s.fc(1.0));
    assert_eq!(s.bc(true), s.constant(b, &[1]));
    assert_eq!(s.bc(false), s.constant(b, &[0]));
    assert_ne!(s.bc(true), s.bc(false));
    let v = s.uvec(2);
    let (x, y) = (s.uc(1), s.uc(2));
    assert_eq!(s.composite(v, &[x, y]), s.composite(v, &[x, y]));
    assert_ne!(s.composite(v, &[x, y]), s.composite(v, &[y, x]));
    let consts = insts(&s.globals).iter().filter(|(o, _)| *o == op::CONSTANT).count();
    assert_eq!(consts, 13, "each distinct scalar constant is emitted exactly once");
    let composites = insts(&s.globals).iter().filter(|(o, _)| *o == op::CONSTANT_COMPOSITE).count();
    assert_eq!(composites, 2);
}

#[test]
fn primitive_caches_and_type_keys_agree() {
    let mut s = Spv::new();
    let cases = [
        (s.void(), TypeKey::Void),
        (s.bool(), TypeKey::Bool),
        (s.u32(), TypeKey::Int(32, false)),
        (s.i32(), TypeKey::Int(32, true)),
        (s.u64(), TypeKey::Int(64, false)),
        (s.f16(), TypeKey::Float(16)),
        (s.f32(), TypeKey::Float(32)),
        (s.f64(), TypeKey::Float(64)),
    ];
    for (id, key) in cases {
        assert_eq!(s.ty(key.clone()), id, "{key:?}");
        assert_eq!(s.key(id), Some(&key));
    }
    let mut t = Spv::new();
    let via_key = t.ty(TypeKey::Float(32));
    assert_eq!(t.f32(), via_key, "a type interned by key fills the primitive cache");
    let u = t.u32();
    let v = t.ty(TypeKey::Vector(u, 3));
    assert_eq!(t.vec(u, 3), v);
    assert_eq!(t.uvec(3), v);
    assert_eq!(t.key(v), Some(&TypeKey::Vector(u, 3)));
    let p = t.ptr(storage::FUNCTION, v);
    assert_eq!(t.ty(TypeKey::Pointer(storage::FUNCTION, v)), p);
    assert_eq!(t.key(p), Some(&TypeKey::Pointer(storage::FUNCTION, v)));
    let types = insts(&t.globals).iter().filter(|(o, _)| matches!(*o, op::TYPE_FLOAT | op::TYPE_INT | op::TYPE_VECTOR | op::TYPE_POINTER)).count();
    assert_eq!(types, 4, "every type is declared once");
    assert!(t.caps.contains(&cap::SHADER) && !t.caps.contains(&cap::FLOAT64));
    t.f64();
    t.u64();
    t.f16();
    assert!(t.caps.contains(&cap::FLOAT64) && t.caps.contains(&cap::INT64) && t.caps.contains(&cap::FLOAT16));
}

#[test]
fn block_offsets_count_arrays_sized_by_uc() {
    let mut s = Spv::new();
    let (u, f) = (s.u32(), s.f32());
    let four = s.uc(4);
    let arr = s.ty(TypeKey::Array(u, four, Some(4)));
    let v3 = s.vec(f, 3);
    let n = s.constant(u, &[2]);
    let arr2 = s.ty(TypeKey::Array(v3, n, None));
    let block = s.ty(TypeKey::Struct(vec![arr, f, arr2, u], true));
    let offsets: Vec<(u32, u32)> = insts(&s.annotations)
        .into_iter()
        .filter(|(o, a)| *o == op::MEMBER_DECORATE && a[0] == block && a[2] == dec::OFFSET)
        .map(|(_, a)| (a[1], a[3]))
        .collect();
    assert_eq!(offsets, vec![(0, 0), (1, 16), (2, 20), (3, 44)]);
    let decs: Vec<_> = insts(&s.annotations).into_iter().filter(|(o, _)| *o == op::DECORATE).collect();
    assert!(decs.iter().any(|(_, a)| *a == [arr, dec::ARRAY_STRIDE, 4]));
    assert!(decs.iter().any(|(_, a)| *a == [block, dec::BLOCK]));
    let st = insts(&s.globals).into_iter().find(|(o, _)| *o == op::TYPE_STRUCT).unwrap().1.to_vec();
    assert_eq!(st, vec![block, arr, f, arr2, u]);
}

#[test]
fn bool_const_is_u32_const_and_ro_block_decorations() {
    let mut s = Spv::new();
    let before = s.globals.len();
    assert_eq!(s.bool_const(0), None);
    assert_eq!(s.bool_const(1), None);
    assert_eq!(s.globals.len(), before);
    let f_id = s.bc(false);
    let t_id = s.bc(true);
    assert_eq!(s.bool_const(f_id), Some(false));
    assert_eq!(s.bool_const(t_id), Some(true));
    assert_eq!(s.bool_const(0), None);

    let c7 = s.uc(7);
    assert!(s.is_u32_const(c7));
    assert!(!s.is_u32_const(f_id));
    assert!(!s.is_u32_const(0));

    let u = s.u32();
    let rta = s.ty(TypeKey::RuntimeArray(u, Some(4)));
    let ro = s.ty(TypeKey::RoBlock(vec![rta]));
    let ann = insts(&s.annotations);
    assert!(ann.iter().any(|(o, a)| *o == op::DECORATE && *a == [ro, dec::BLOCK]));
    assert!(ann.iter().any(|(o, a)| *o == op::MEMBER_DECORATE && *a == [ro, 0, dec::OFFSET, 0]));
    assert!(ann.iter().any(|(o, a)| *o == op::MEMBER_DECORATE && *a == [ro, 0, dec::NON_WRITABLE]));
}
