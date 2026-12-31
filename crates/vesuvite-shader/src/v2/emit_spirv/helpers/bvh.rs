use super::super::types::{MEMORY_ALIGNED, TypeKey, glsl, op, storage};
use super::super::{Ctx, R};
use super::{GLSL_UNPACK_HALF_2X16, HelperKey};
use crate::bvh;

impl Ctx<'_> {
    fn bvh_u64c(&mut self, v: u64) -> u32 {
        let t = self.s.ty(TypeKey::Int(64, false));
        self.s.constant(t, &[v as u32, (v >> 32) as u32])
    }

    // Node addresses are 64-byte aligned (`(base << 8) + ((ptr >> 3) << 6)`), so 16-byte `v4uint` loads are always valid.
    fn bvh_words(&mut self, addr: u32, start_quad: u32, count_quads: u32) -> Vec<u32> {
        let (u, u4, u64t) = (self.s.u32(), self.s.uvec(4), self.s.ty(TypeKey::Int(64, false)));
        let p = self.s.ptr(storage::PHYSICAL_STORAGE_BUFFER, u4);
        let mut out = Vec::with_capacity((count_quads * 4) as usize);
        for q in start_quad..start_quad + count_quads {
            let a = if q == 0 {
                addr
            } else {
                let off = self.bvh_u64c(u64::from(16 * q));
                self.o(op::I_ADD, u64t, &[addr, off])
            };
            let ptr = self.o(op::CONVERT_U_TO_PTR, p, &[a]);
            let v = self.o(op::LOAD, u4, &[ptr, MEMORY_ALIGNED, 16]);
            for i in 0..4u32 {
                out.push(self.o(op::COMPOSITE_EXTRACT, u, &[v, i]));
            }
        }
        out
    }

    fn bvh_uvec4(&mut self, w: [u32; 4]) -> u32 {
        let u4 = self.s.uvec(4);
        self.o(op::COMPOSITE_CONSTRUCT, u4, &w)
    }

    fn bvh_miss(&mut self) -> u32 {
        let (u, u4) = (self.s.u32(), self.s.uvec(4));
        let w: Vec<u32> = bvh::MISS.iter().map(|m| self.s.constant(u, &[m.to_bits()])).collect();
        self.s.composite(u4, &w)
    }

    /// One node: the pointer's kind picks a triangle, box16, box32 or miss body; only the chosen body reads memory.
    pub(super) fn bvh_node(&mut self, p: &[u32]) -> R<u32> {
        let (u, f, u64t, u4) = (self.s.u32(), self.s.f32(), self.s.ty(TypeKey::Int(64, false)), self.s.uvec(4));
        let (base, sort, ptr, extent) = (p[0], p[1], p[2], p[3]);
        let comps = |c: &mut Self, v: u32| -> [u32; 3] {
            [0, 1, 2].map(|i| c.o(op::COMPOSITE_EXTRACT, f, &[v, i]))
        };
        let (origin, dir, inv) = (comps(self, p[4]), comps(self, p[5]), comps(self, p[6]));
        let seven = self.bvh_u64c(7);
        let k64 = self.o(op::BITWISE_AND, u64t, &[ptr, seven]);
        let kind = self.o(op::U_CONVERT, u, &[k64]);
        let (three, six) = (self.bvh_u64c(3), self.bvh_u64c(6));
        let idx = self.o(op::SHIFT_RIGHT_LOGICAL, u64t, &[ptr, three]);
        let off = self.o(op::SHIFT_LEFT_LOGICAL, u64t, &[idx, six]);
        let addr = self.o(op::I_ADD, u64t, &[base, off]);
        let (tri, box_arm, other, merge) = (self.s.id(), self.s.id(), self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[merge, 0]);
        self.f.raw(
            op::SWITCH,
            &[kind, other, 0, tri, 1, tri, 2, tri, 3, tri, 4, box_arm, 5, box_arm],
        );
        let mut arms = Vec::new();
        self.f.label(tri);
        let r = self.bvh_triangle(addr, kind, origin, dir)?;
        arms.extend([r, self.f.label]);
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(box_arm);
        let r = self.bvh_box(addr, kind, sort, origin, inv, extent)?;
        arms.extend([r, self.f.label]);
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(other);
        let miss = self.bvh_miss();
        arms.extend([miss, other]);
        self.f.raw(op::BRANCH, &[merge]);
        self.f.label(merge);
        Ok(self.o(op::PHI, u4, &arms))
    }

    /// Box node: children whose box the ray enters before `extent`, nearest entry first when `sort` is set.
    fn bvh_box(&mut self, addr: u32, kind: u32, sort: u32, o: [u32; 3], inv: [u32; 3], extent: u32) -> R<u32> {
        let (u, f, bt) = (self.s.u32(), self.s.f32(), self.s.bool());
        let children = self.bvh_words(addr, 0, 1);
        let five = self.uc(5);
        let is_wide = self.icmp(op::I_EQUAL, kind, five);
        let (b16, b32, box_merge) = (self.s.id(), self.s.id(), self.s.id());
        self.f.raw(op::SELECTION_MERGE, &[box_merge, 0]);
        self.f.raw(op::BRANCH_CONDITIONAL, &[is_wide, b32, b16]);
        self.f.label(b16);
        let words16 = self.bvh_words(addr, 1, 3);
        let mut coords16 = [0u32; 24];
        if self.relaxed() {
            let v2 = self.s.vec(f, 2);
            for k in 0..12usize {
                let pair = self.g(GLSL_UNPACK_HALF_2X16, v2, &[words16[k]]);
                coords16[2 * k] = self.o(op::COMPOSITE_EXTRACT, f, &[pair, 0]);
                coords16[2 * k + 1] = self.o(op::COMPOSITE_EXTRACT, f, &[pair, 1]);
            }
        } else {
            let (s16, m16) = (self.uc(16), self.uc(0xffff));
            for h in 0..24usize {
                let w = words16[h / 2];
                let w = if h % 2 == 1 {
                    self.uop(op::SHIFT_RIGHT_LOGICAL, w, s16)
                } else {
                    w
                };
                let w = self.uop(op::BITWISE_AND, w, m16);
                coords16[h] = self.call(HelperKey::H2F, &[w])?;
            }
        }
        let b16_tail = self.f.label;
        self.f.raw(op::BRANCH, &[box_merge]);
        self.f.label(b32);
        let words32 = self.bvh_words(addr, 1, 6);
        let mut coords32 = [0u32; 24];
        for h in 0..24usize {
            coords32[h] = self.bitcast(f, words32[h]);
        }
        let b32_tail = self.f.label;
        self.f.raw(op::BRANCH, &[box_merge]);
        self.f.label(box_merge);
        let mut coords = [0u32; 24];
        for h in 0..24usize {
            coords[h] = self.o(op::PHI, f, &[coords16[h], b16_tail, coords32[h], b32_tail]);
        }
        let (zero, inf, none) = (self.s.fc(0.0), self.s.fc(f32::INFINITY), self.uc(bvh::NONE));
        let mut dist = Vec::with_capacity(4);
        let mut res = Vec::with_capacity(4);
        for i in 0..4usize {
            let mut lo = Vec::with_capacity(3);
            let mut hi = Vec::with_capacity(3);
            for a in 0..3usize {
                let (mn, mx) = (coords[6 * i + a], coords[6 * i + a + 3]);
                let d0 = self.bin(op::F_SUB, f, mn, o[a]);
                let d1 = self.bin(op::F_SUB, f, mx, o[a]);
                let t0 = self.bin(op::F_MUL, f, d0, inv[a]);
                let t1 = self.bin(op::F_MUL, f, d1, inv[a]);
                lo.push(self.g(glsl::N_MIN, f, &[t0, t1]));
                hi.push(self.g(glsl::N_MAX, f, &[t0, t1]));
            }
            let e = self.g(glsl::N_MAX, f, &[lo[0], lo[1]]);
            let entry = self.g(glsl::N_MAX, f, &[e, lo[2]]);
            let x = self.g(glsl::N_MIN, f, &[hi[0], hi[1]]);
            let exit = self.g(glsl::N_MIN, f, &[x, hi[2]]);
            let ordered = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, exit, entry);
            let ahead = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, exit, zero);
            let near = self.bin(op::F_ORD_LESS_THAN, bt, entry, extent);
            let present = self.icmp(op::I_NOT_EQUAL, children[i], none);
            let h = self.band(ordered, ahead);
            let h = self.band(h, near);
            let hit = self.band(h, present);
            dist.push(self.sel(f, hit, entry, inf));
            res.push(self.sel(u, hit, children[i], none));
        }
        let mut sd = dist.clone();
        let mut sr = res.clone();
        for (i, j) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            let swap = self.bin(op::F_ORD_LESS_THAN, bt, sd[j], sd[i]);
            let (di, dj) = (self.sel(f, swap, sd[j], sd[i]), self.sel(f, swap, sd[i], sd[j]));
            let (ri, rj) = (self.sel(u, swap, sr[j], sr[i]), self.sel(u, swap, sr[i], sr[j]));
            (sd[i], sd[j], sr[i], sr[j]) = (di, dj, ri, rj);
        }
        let zero_u = self.uc(0);
        let sorted = self.icmp(op::I_NOT_EQUAL, sort, zero_u);
        let out: Vec<u32> = (0..4).map(|i| self.sel(u, sorted, sr[i], res[i])).collect();
        Ok(self.bvh_uvec4([out[0], out[1], out[2], out[3]]))
    }

    /// Triangle `kind` of a triangle node: the watertight test, returning `(t num, denom, I num, J num)` or a miss.
    fn bvh_triangle(&mut self, addr: u32, kind: u32, o: [u32; 3], d: [u32; 3]) -> R<u32> {
        let (u, f, bt) = (self.s.u32(), self.s.f32(), self.s.bool());
        let words = self.bvh_words(addr, 0, 4);
        let pick_u = |c: &mut Self, sel: u32, vals: &[u32]| -> u32 {
            let mut r = vals[0];
            for (n, &v) in vals.iter().enumerate().skip(1) {
                let k = c.uc(n as u32);
                let is = c.icmp(op::I_EQUAL, sel, k);
                r = c.sel(u, is, v, r);
            }
            r
        };
        let maps: Vec<u32> = (0..4).map(|k| self.uc(bvh::vertex_map(k))).collect();
        let map = pick_u(self, kind, &maps);
        let mut verts = Vec::new();
        for j in 0..3u32 {
            let (sh, m) = (self.uc(4 * j), self.uc(0xf));
            let n = self.uop(op::SHIFT_RIGHT_LOGICAL, map, sh);
            let n = self.uop(op::BITWISE_AND, n, m);
            let mut v = [0; 3];
            for (c, slot) in v.iter_mut().enumerate() {
                let all: Vec<u32> = (0..5).map(|n| words[3 * n + c]).collect();
                let bits = pick_u(self, n, &all);
                let x = self.bitcast(f, bits);
                *slot = self.bin(op::F_SUB, f, x, o[c]);
            }
            verts.push(v);
        }
        let abs: Vec<u32> = d.iter().map(|&x| self.g(glsl::F_ABS, f, &[x])).collect();
        let xy = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, abs[0], abs[1]);
        let xz = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, abs[0], abs[2]);
        let zx = self.band(xy, xz);
        let yz = self.bin(op::F_ORD_GREATER_THAN_EQUAL, bt, abs[1], abs[2]);
        let nzx = self.bnot(zx);
        let zy = self.band(nzx, yz);
        let perm = |c: &mut Self, v: [u32; 3]| -> [u32; 3] {
            let by = |c: &mut Self, a: usize, b: usize, z: usize| {
                let t = c.sel(f, zy, v[b], v[z]);
                c.sel(f, zx, v[a], t)
            };
            [by(c, 1, 2, 0), by(c, 2, 0, 1), by(c, 0, 1, 2)]
        };
        let pd = perm(self, d);
        let zero = self.s.fc(0.0);
        let flip = self.bin(op::F_ORD_LESS_THAN, bt, pd[2], zero);
        let orient = |c: &mut Self, v: [u32; 3]| -> [u32; 3] {
            let x = c.sel(f, flip, v[1], v[0]);
            let y = c.sel(f, flip, v[0], v[1]);
            [x, y, v[2]]
        };
        let pd = orient(self, pd);
        let one = self.s.fc(1.0);
        let sx = self.bin(op::F_DIV, f, pd[0], pd[2]);
        let sy = self.bin(op::F_DIV, f, pd[1], pd[2]);
        let sz = self.bin(op::F_DIV, f, one, pd[2]);
        let mut e = Vec::new();
        for v in &verts {
            let v = perm(self, *v);
            let v = orient(self, v);
            let mx = self.bin(op::F_MUL, f, sx, v[2]);
            let my = self.bin(op::F_MUL, f, sy, v[2]);
            let ex = self.bin(op::F_SUB, f, v[0], mx);
            let ey = self.bin(op::F_SUB, f, v[1], my);
            let ez = self.bin(op::F_MUL, f, sz, v[2]);
            e.push([ex, ey, ez]);
        }
        let (a, b, c) = (e[0], e[1], e[2]);
        let cross = |s: &mut Self, p: [u32; 3], q: [u32; 3]| {
            let l = s.bin(op::F_MUL, f, p[0], q[1]);
            let r = s.bin(op::F_MUL, f, p[1], q[0]);
            s.bin(op::F_SUB, f, l, r)
        };
        let bu = cross(self, c, b);
        let bv = cross(self, a, c);
        let bw = cross(self, b, a);
        let any = |s: &mut Self, o: u16| {
            let x = s.bin(o, bt, bu, zero);
            let y = s.bin(o, bt, bv, zero);
            let z = s.bin(o, bt, bw, zero);
            let xy = s.bor(x, y);
            s.bor(xy, z)
        };
        let neg = any(self, op::F_ORD_LESS_THAN);
        let pos = any(self, op::F_ORD_GREATER_THAN);
        let mixed = self.band(neg, pos);
        let inside = self.bnot(mixed);
        let det = self.bin(op::F_ADD, f, bu, bv);
        let det = self.bin(op::F_ADD, f, det, bw);
        let nonzero = self.bin(op::F_ORD_NOT_EQUAL, bt, det, zero);
        let hit = self.band(inside, nonzero);
        let ta = self.bin(op::F_MUL, f, bu, a[2]);
        let tb = self.bin(op::F_MUL, f, bv, b[2]);
        let tc = self.bin(op::F_MUL, f, bw, c[2]);
        let t = self.bin(op::F_ADD, f, ta, tb);
        let t = self.bin(op::F_ADD, f, t, tc);
        let (k8, ff, three, two) = (self.uc(8), self.uc(0xff), self.uc(3), self.uc(2));
        let sh = self.uop(op::I_MUL, kind, k8);
        let byte = self.uop(op::SHIFT_RIGHT_LOGICAL, words[15], sh);
        let byte = self.uop(op::BITWISE_AND, byte, ff);
        let iv = self.uop(op::BITWISE_AND, byte, three);
        let jv = self.uop(op::SHIFT_RIGHT_LOGICAL, byte, two);
        let jv = self.uop(op::BITWISE_AND, jv, three);
        let bary = |s: &mut Self, which: u32| {
            let (k0, k1) = (s.uc(0), s.uc(1));
            let is0 = s.icmp(op::I_EQUAL, which, k0);
            let is1 = s.icmp(op::I_EQUAL, which, k1);
            let r = s.sel(f, is1, bv, bw);
            s.sel(f, is0, bu, r)
        };
        let (bi, bj) = (bary(self, iv), bary(self, jv));
        let w = [t, det, bi, bj].map(|x| self.bitcast(u, x));
        let found = self.bvh_uvec4(w);
        let miss = self.bvh_miss();
        let u4 = self.s.uvec(4);
        Ok(self.sel(u4, hit, found, miss))
    }
}
