"""ruleset.py: the rules in the form our modules hold them, for apply.py. Each entry names the proof it rests on (prove.py rule, smt.py line or normsearch)"""
import struct; from rules import *
fl32 = lambda n: struct.unpack('<f', struct.pack('<I', n))[0]
v = var('v', 'f'); n = var('n', 'u'); N = lambda name, t='u': var('#' + name, t)
ordered = lambda k: fl32(k['lo']) < fl32(k['hi'])
S = {}
def rule(name, proof, pat, rep, guard=None): S[name] = (pat, rep, guard, proof)
sub_x = lambda e, new: E(e.op, e.t, *[(new if x.op == 'in' else sub_x(x, new)) if isinstance(x, E) else x for x in e.a]) if e.op not in ('in', 'const') else (new if e.op == 'in' else e)
rule('f2u', 'prove f2u native', sub_x(RULES['f2u'][1], v), o('ConvertFToU', 'u', v))
rule('f2s', 'prove f2s native', sub_x(RULES['f2s'][1], v), bits(o('ConvertFToS', 's', v)))
rule('med3', 'smt median', nmax(nmin(v, N('lo', 'f')), nmin(nmax(v, N('lo', 'f')), N('hi', 'f'))), nmin(nmax(v, N('lo', 'f')), N('hi', 'f')), ordered)
rule('addr const', 'smt address', sel(o('UGreaterThanEqual', 'b', add(n, N('s')), N('s')), umin(add(n, N('s')), u(0xffffffe0)), u(0xffffffe0)), lambda k: add(umin(n, u(0xffffffe0 - k['s'])), u(k['s'])), lambda k: k['s'] <= 0xffffffe0)
off = var('off'); rule('addr offset', 'smt address', sel(o('UGreaterThanEqual', 'b', add(n, off), off), umin(add(n, off), u(0xffffffe0)), u(0xffffffe0)), add(umin(n, sub(u(0xffffffe0), off)), off))
a = var('a', 'f'); q = o('FMul', 'f', a, N('r', 'f')); steps = fma(fma(q, N('d', 'f'), a), N('r', 'f'), q)
def two(k): d = -fl32(k['d']); c = fl32(k['r']); return fma(a, fb(k['r']), o('FMul', 'f', a, f(1.0 / d - c)))
rule('norm', 'normsearch, all formats', steps, two, lambda k: -fl32(k['d']) in (3, 31, 63, 127, 255, 511, 1023, 2047, 4095, 32767, 65535) and k['r'] == f(1.0 / -fl32(k['d'])).a[0])
# cube face selection: words of flushed floats
c, e = var('c'), var('e'); SG, AB, IN = u(0x80000000), u(0x7fffffff), u(0x7f800000); big = lambda z: o('UGreaterThan', 'b', z, IN)
mag = lambda z: band(z, AB); rule('cube below zero', 'smt axis below zero (inputs flushed)', land(land(ne(band(c, SG), u(0)), ne(mag(c), u(0))), lnot(big(mag(c)))), o('FOrdLessThan', 'b', bits(c, 'f'), F0))
rule('cube larger axis', 'smt larger axis (inputs flushed)', land(o('UGreaterThanEqual', 'b', mag(c), mag(e)), lnot(lor(big(mag(c)), big(mag(e))))), o('FOrdGreaterThanEqual', 'b', fabs(bits(c, 'f')), fabs(bits(e, 'f'))))
E = E
def cube_ma(z):
    ex, sg, mm = band(z, IN), band(z, SG), mag(z); r = sel(eq(ex, u(0)), bor(sg, shl(mm, 1)), add(z, u(1 << 23))); r = sel(eq(ex, u(254 << 23)), bor(sg, IN), r); r = sel(eq(ex, IN), z, r); return sel(eq(mm, u(0)), u(0), r)
rule('cube major', 'prove cube_ma 2m+0', cube_ma(c), bits(fma(bits(c, 'f'), f(2.0), F0)))
# half bits to float; the word may be masked to 16 bits before
def soft(h): return soft_h2f(h)
rule('half to float', 'prove h2f, quiet bit back', soft(n), None)  # replacement needs to know whether the half was made from a float: see apply_all
x_ = v; ln = var('lane')
q3_ = band(ln, u(3)); rule('quad lane', '32 lanes, all constants', add(sub(ln, q3_), band(shr(N('p'), mul(q3_, u(2))), u(3))), lambda k: swizzle(k['p']), lambda k: swizzle(k['p']) is not None)
def swizzle(p):
    s = [p >> 2 * i & 3 for i in range(4)]
    for k in range(4):
        if s == [i ^ k for i in range(4)]: return xor(ln, u(k))
        if s == [k] * 4: return bor(band(ln, u(0xfffffffc)), u(k)) if k else band(ln, u(0xfffffffc))
    if s == [1, 1, 3, 3]: return bor(ln, u(1))
    if s == [0, 0, 2, 2]: return band(ln, u(0xfffffffe))
    if s == [2, 3, 2, 3]: return bor(ln, u(2))
    if s == [0, 1, 0, 1]: return band(ln, u(0xfffffffd))
    return None
rowof = lambda f_: add(sub(ln, band(ln, u(15))), f_)
rule('row mirror', '32 lanes', rowof(sub(u(15), band(ln, u(15)))), xor(ln, u(15)))
rule('row xmask', '32 lanes', rowof(xor(band(ln, u(15)), N('k'))), lambda k: xor(ln, u(k['k'])), lambda k: k['k'] < 16)
