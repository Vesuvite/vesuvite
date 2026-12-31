"""rules.py: today's form and candidate forms of each pattern. RULES[name] = (inputs, today, {candidate: form}, note)"""
from expr import *
x = var('x', 'f'); w = var('x', 'u')
F0, F1, MIN = f(0.0), f(1.0), fb(0x00800000)
nmax = lambda a, b: g('NMax', 'f', a, b); nmin = lambda a, b: g('NMin', 'f', a, b); fabs = lambda a: g('FAbs', 'f', a); fma = lambda a, b, c: g('Fma', 'f', a, b, c)
band = lambda a, b: o('BitwiseAnd', 'u', a, b); bor = lambda a, b: o('BitwiseOr', 'u', a, b); shl = lambda a, n: o('ShiftLeftLogical', 'u', a, n if isinstance(n, E) else u(n)); shr = lambda a, n: o('ShiftRightLogical', 'u', a, n if isinstance(n, E) else u(n))
add = lambda a, b: o('IAdd', 'u', a, b); sub = lambda a, b: o('ISub', 'u', a, b); eq = lambda a, b: o('IEqual', 'b', a, b); ne = lambda a, b: o('INotEqual', 'b', a, b); land = lambda *a: a[0] if len(a) == 1 else o('LogicalAnd', 'b', a[0], land(*a[1:])); lor = lambda a, b: o('LogicalOr', 'b', a, b); lnot = lambda a: o('LogicalNot', 'b', a)
umin = lambda a, b: g('UMin', 'u', a, b)
RULES = {}
# float to unsigned and signed word, as emit_spirv/math/cvt.rs::to_int
RULES['f2u'] = (as_f32, sel(o('FOrdGreaterThanEqual', 'b', x, f(4294967296.0)), u(0xffffffff), o('ConvertFToU', 'u', nmin(nmax(x, F0), f(4294967040.0)))),
    {'native': o('ConvertFToU', 'u', x), 'low clamp': o('ConvertFToU', 'u', nmax(x, F0))}, '')
s32 = o('ConvertFToS', 's', nmin(nmax(x, f(-2147483648.0)), f(2147483520.0)))
RULES['f2s'] = (as_f32, sel(o('IsNan', 'b', x), u(0), sel(o('FOrdGreaterThanEqual', 'b', x, f(2147483648.0)), u(0x7fffffff), bits(s32))), {'native': bits(o('ConvertFToS', 's', x))}, '')
# half bits to float, as emit_spirv/helpers/fp_bits.rs::h2f_bits
h = band(w, u(0xffff)); sign = shl(band(h, u(0x8000)), 16); e5 = band(shr(h, 10), u(31)); mant = band(h, u(0x3ff))
nrm = bor(bor(sign, shl(sel(eq(e5, u(31)), u(255), add(e5, u(112))), 23)), shl(mant, 13)); den = bor(bits(o('FMul', 'f', o('ConvertUToF', 'f', mant), fb((127 - 24) << 23))), sign)
h16 = E('OpBitcast', 'h', o('UConvert', 'w', w)); wide = o('FConvert', 'f', h16)
unp = E('OpCompositeExtract', 'f', E('UnpackHalf2x16', '%v2f', w), 0)
# a quiet bit set by the conversion is taken back where the exponent is full and the source bit 9 is clear
quiet = lambda v: bits(sel(eq(band(w, u(0x7e00)), u(0x7c00)), band(bits(v), u(0xffbfffff)), bits(v)), 'f')
RULES['h2f'] = (as_u32, bits(sel(eq(e5, u(0)), den, nrm), 'f'), {'convert': wide, 'unpack': unp, 'convert, quiet bit back': quiet(wide), 'unpack, quiet bit back': quiet(unp)}, 'all 65536 halves, under every high half')
# cube face arithmetic on one input, inputs already flushed, as fp_lower/fp32.rs::lower_cube
m = bits(sel(o('FUnordGreaterThanEqual', 'b', fabs(x), MIN), x, F0)); mm = band(m, u(0x7fffffff)); ex = band(m, u(0x7f800000)); sg = band(m, u(0x80000000))
ma = sel(eq(ex, u(0)), bor(sg, shl(mm, 1)), add(m, u(1 << 23))); ma = sel(eq(ex, u(254 << 23)), bor(sg, u(0x7f800000)), ma); ma = sel(eq(ex, u(0x7f800000)), m, ma); ma = sel(eq(mm, u(0)), u(0), ma)
mf = bits(m, 'f')
RULES['cube_ma'] = (as_f32, bits(ma, 'f'), {'2m+0': fma(mf, f(2.0), F0), 'm+m': o('FAdd', 'f', mf, mf)}, '')
RULES['cube_neg'] = (as_f32, land(ne(sg, u(0)), ne(mm, u(0)), lnot(o('UGreaterThan', 'b', mm, u(0x7f800000)))), {'below zero': o('FOrdLessThan', 'b', mf, F0)}, '')
# float rounded to half and widened again; the driver folds convert(convert(x)) to x, so today widens with integers
toh = o('FConvert', 'h', x); hb = o('UConvert', 'u', E('OpBitcast', 'w', toh)); pack = g('PackHalf2x16', 'u', E('OpCompositeConstruct', '%v2f', x, F0))
unpack = lambda n: E('OpCompositeExtract', 'f', E('UnpackHalf2x16', '%v2f', n), 0)
def soft_h2f(h):
    sign = shl(band(h, u(0x8000)), 16); e5 = band(shr(h, 10), u(31)); mant = band(h, u(0x3ff))
    nrm = bor(bor(sign, shl(sel(eq(e5, u(31)), u(255), add(e5, u(112))), 23)), shl(mant, 13)); den = bor(bits(o('FMul', 'f', o('ConvertUToF', 'f', mant), fb((127 - 24) << 23))), sign)
    return bits(sel(eq(e5, u(0)), den, nrm), 'f')
RULES['round_half'] = (as_f32, soft_h2f(hb), {'convert convert': o('FConvert', 'f', toh), 'unpack(convert)': unpack(hb), 'unpack(pack)': unpack(pack)}, '')
RULES['f2h_pack'] = (as_f32, hb, {'pack': pack}, '')
# float to half towards zero, as half_bits.rs::emit_f2h_rtz_native_f16: against rounding to nearest and one step back where that went up
e8 = band(shr(bits(x), 23), u(255)); sh = g('SMax', 'u', g('SMin', 'u', sub(u(126), e8), u(31)), u(13)); tf = bits(band(bits(x), shl(u(0xffffffff), sh)), 'f')
cf = nmin(nmax(tf, f(-65504.0)), f(65504.0)); rtz = o('UConvert', 'u', E('OpBitcast', 'w', o('FConvert', 'h', sel(eq(e8, u(255)), x, cf))))
back = lambda n: sub(n, sel(o('FOrdGreaterThan', 'b', fabs(unpack(n)), fabs(x)), u(1), u(0)))
RULES['f2h_rtz'] = (as_f32, rtz, {'nearest, one back': back(hb), 'pack, one back': back(pack)}, '')
# median with ordered constants, as fp32.rs::min_max_op Med3 with plain min and max
def med(a, lo, hi): l, h_ = nmin(a, lo), nmax(a, lo); return nmax(l, nmin(h_, hi))
for n, (a, b) in {'med3_0_65504': (F0, f(65504.0)), 'med3_-1_1': (f(-1.0), F1), 'med3_1_8': (F1, f(8.0))}.items(): RULES[n] = (as_f32, med(x, a, b), {'min(max)': nmin(nmax(x, a), b), 'max(min)': nmax(nmin(x, b), a)}, '')
# lowest set bit of 64: the running number gives two words with every pair of lowest bits and the empty word
ffs = lambda a: bits(g('FindILsb', 's', a))
def two_words(m, x):
    """lo from the low 16 bits, hi from the high 16 bits: a one shifted by 0-31 under other bits, or nothing"""
    out = {}
    for n, s in (('lo', 0), ('hi', 16)):
        c = lambda k: m.const('u', k); v = m.op('OpShiftRightLogical', '%u', x, c(s)); k = m.op('OpBitwiseAnd', '%u', v, c(31)); hi = m.op('OpBitwiseAnd', '%u', m.op('OpShiftRightLogical', '%u', v, c(5)), c(0x3ff))
        w = m.op('OpShiftLeftLogical', '%u', m.op('OpBitwiseOr', '%u', m.op('OpIMul', '%u', hi, c(0x200802)), c(1)), k); none = m.op('OpIEqual', '%b', m.op('OpBitwiseAnd', '%u', v, c(0x8000)), c(0)); out[n] = m.op('OpSelect', '%u', none, w, c(0))
    return out
lo, hi = var('lo'), var('hi')
RULES['ffs64'] = (two_words, sel(eq(lo, u(0)), sel(eq(hi, u(0)), u(0xffffffff), add(ffs(hi), u(32))), ffs(lo)), {'min(low, high|32)': umin(ffs(lo), bor(ffs(hi), u(32)))}, 'SMT proof as well')
# byte address plus a small offset, kept from wrapping
for k in (4, 28): RULES[f'addr_sat_{k}'] = (as_u32, sel(o('UGreaterThanEqual', 'b', add(w, u(k)), u(k)), umin(add(w, u(k)), u(0xffffffe0)), u(0xffffffe0)), {'limit first': add(umin(w, u(0xffffffe0 - k)), u(k))}, 'SMT proof for every offset')
# normalized integers: today a rounded division in three steps
def norm(a, d, signed): v = o('ConvertSToF' if signed else 'ConvertUToF', 'f', bits(a, 's') if signed else a); q = o('FMul', 'f', v, f(1.0 / d)); return v, fma(fma(q, f(-d), v), f(1.0 / d), q)
one = lambda m, x: {'x': m.op('OpBitwiseAnd', '%u', x, m.const('u', 255))}
def norm3(d): v, r = norm(w, d, False); return v, r
for d in (255, 65535):
    v, r = norm3(float(d)); import struct as _s; c0 = _s.unpack('<f', _s.pack('<f', 1.0 / d))[0]
    RULES[f'unorm_{d}'] = ((lambda d: lambda m, x: {'x': m.op('OpBitwiseAnd', '%u', x, m.const('u', d))})(d), r, {'fma(a,c1,a*c2)': fma(v, f(c0), o('FMul', 'f', v, f(1.0 / d - c0)))}, 'normsearch.c for all formats')
def axis(m, x):  # both axes from one number: 16 bits each as the top half of a float
    c = lambda k: m.const('u', k); return {'a': m.op('OpBitcast', '%f', m.op('OpBitwiseAnd', '%u', x, c(0xffff0000))), 'b': m.op('OpBitcast', '%f', m.op('OpShiftLeftLogical', '%u', x, c(16)))}
a_, b_ = var('a', 'f'), var('b', 'f'); fl = lambda v: sel(o('FUnordGreaterThanEqual', 'b', fabs(v), MIN), v, F0); ma_, mb_ = (band(bits(fl(v)), u(0x7fffffff)) for v in (a_, b_)); nn = lambda k: o('UGreaterThan', 'b', k, u(0x7f800000))
RULES['cube_ge'] = (axis, land(o('UGreaterThanEqual', 'b', ma_, mb_), lnot(lor(nn(ma_), nn(mb_)))), {'|a| >= |b|': o('FOrdGreaterThanEqual', 'b', fabs(fl(a_)), fabs(fl(b_)))}, 'SMT proof for all inputs')
# the driver takes unpack(pack(x)) for x, also with every fast-math flag off; a zero it cannot see keeps the rounding
z = var('z')
RULES['round_half'] = (with_zero, soft_h2f(hb), {'unpack(convert | z)': unpack(bor(hb, z)), 'unpack(pack | z)': unpack(bor(pack, z)), 'convert convert': o('FConvert', 'f', toh)}, 'z: a zero the driver cannot see')
RULES['f2h_rtz'] = (with_zero, rtz, {}, '')
def step(n): r_ = unpack(bor(n, z)); return sub(n, sel(o('FOrdGreaterThan', 'b', fabs(r_), fabs(x)), u(1), u(0)))
RULES['f2h_rtz'][2].update({'nearest, one back': step(hb), 'pack, one back': step(pack)})
# source lane of quad and row swizzles, as emit_spirv/math/lanes.rs::quad_source and dpp_source; the lane number has five bits
lane = lambda m, x: {'x': m.op('OpBitwiseAnd', '%u', x, m.const('u', 31))}
xor = lambda a, b: o('BitwiseXor', 'u', a, b); mul = lambda a, b: o('IMul', 'u', a, b); q3 = band(w, u(3)); keep4 = band(w, u(~3)); r15 = band(w, u(15)); row = sub(w, r15)
def quad(p): return add(sub(w, q3), band(shr(u(p), mul(q3, u(2))), u(3)))
RULES['quad_swap_x'] = (lane, quad(0xb1), {'lane ^ 1': xor(w, u(1))}, ''); RULES['quad_swap_y'] = (lane, quad(0x4e), {'lane ^ 2': xor(w, u(2))}, '')
RULES['quad_first'] = (lane, quad(0x00), {'lane & ~3': keep4}, ''); RULES['quad_yyww'] = (lane, quad(0xf5), {'lane | 1': bor(w, u(1))}, '')
RULES['quad_any'] = (lane, quad(0x9c), {'wide constant': bor(keep4, band(shr(u(0x9c9c9c9c), shl(w, 1)), u(3)))}, 'shift counts of 32 and more are not defined in SPIR-V, so only lanes below 16'); del RULES['quad_any']
RULES['row_mirror'] = (lane, add(row, sub(u(15), r15)), {'lane ^ 15': xor(w, u(15))}, ''); RULES['row_xmask_3'] = (lane, add(row, xor(r15, u(3))), {'lane ^ k': xor(w, u(3))}, '')
RULES['row_ror_1'] = (lane, add(row, band(add(r15, u(15)), u(15))), {'mixed': bor(band(w, u(~15)), band(sub(w, u(1)), u(15)))}, '')
# which operations of the card erase the payload of a NaN: the same operation on the input and on the input with every NaN replaced by one
xn = bits(sel(o('UGreaterThan', 'b', band(bits(x), u(0x7fffffff)), u(0x7f800000)), u(0x7fc12345), bits(x)), 'f'); K = f(3.25); H_ = o('FConvert', 'h', x)
for nm, op in {'mul': lambda a: o('FMul', 'f', a, K), 'add': lambda a: o('FAdd', 'f', a, K), 'sub': lambda a: o('FSub', 'f', K, a), 'fma_0': lambda a: fma(a, K, F1), 'fma_2': lambda a: fma(K, F1, a), 'square': lambda a: o('FMul', 'f', a, a), 'div': lambda a: o('FDiv', 'f', F1, a),
               'min_const': lambda a: nmin(a, K), 'max_const': lambda a: nmax(a, K), 'min_self': lambda a: nmin(a, a), 'floor': lambda a: g('Floor', 'f', a), 'sqrt': lambda a: g('Sqrt', 'f', a), 'rsq': lambda a: g('InverseSqrt', 'f', a), 'exp2': lambda a: g('Exp2', 'f', a),
               'log2': lambda a: g('Log2', 'f', a), 'to_half': lambda a: o('UConvert', 'u', E('OpBitcast', 'w', o('FConvert', 'h', a))), 'less': lambda a: o('FOrdLessThan', 'b', a, K), 'neg': lambda a: o('FNegate', 'f', a), 'abs': lambda a: fabs(a), 'to_uint': lambda a: o('ConvertFToU', 'u', a)}.items():
    RULES['nan ' + nm] = (as_f32, op(x), {'payload erased': op(xn)}, '')
# medians against a reference of integer operations only: the driver joins min and max pairs, max(min(x, 1), 0) becomes its saturate, which gives 0 for a NaN
import json as _j, os as _o
isn = lambda b: o('UGreaterThan', 'b', band(b, u(0x7fffffff)), u(0x7f800000)); order_ = lambda b: sel(ne(band(b, u(0x80000000)), u(0)), o('Not', 'u', b), bor(b, u(0x80000000)))
okey = lambda n: (~n & 0xffffffff) if n >> 31 else n | 0x80000000
def ref_med(b, lo, hi): k = order_(b); r = sel(o('ULessThan', 'b', k, u(okey(lo))), u(lo), b); r = sel(o('UGreaterThan', 'b', k, u(okey(hi))), u(hi), r); return bits(sel(isn(b), u(lo), r), 'f')
hide = lambda e: bits(xor(bits(e), z), 'f'); W1 = {'x': lambda a: a, 'min(x,1)': lambda a: nmin(a, F1), 'max(x,0)': lambda a: nmax(a, F0), 'max(min(x,1),0)': lambda a: nmax(nmin(a, F1), F0), 'min(max(x,0),1)': lambda a: nmin(nmax(a, F0), F1), 'max(x,-1)': lambda a: nmax(a, f(-1.0)), 'x*255': lambda a: o('FMul', 'f', a, f(255.0)), '|x|': fabs, '-x': lambda a: o('FNegate', 'f', a)}
_p = '/opt/vesuvite-lab/parity-4090/rule-finder/med3pairs.json'
if _o.path.exists(_p):
    for lo_, hi_, n_, ms_ in _j.load(open(_p)):
        L_, H1 = fb(lo_), fb(hi_); nm = 'lim %g..%g' % (struct.unpack('<f', struct.pack('<I', lo_))[0], struct.unpack('<f', struct.pack('<I', hi_))[0])
        RULES[nm] = (with_zero, ref_med(bits(x), lo_, hi_), {'today': med(x, L_, H1), 'min(max)': nmin(nmax(x, L_), H1)}, '')
        if nm in ('lim 0..1', 'lim -1..1', 'lim -1..0', 'lim 0.0001..1'):
            for wn, wf in list(W1.items())[1:]: RULES[f'ctx {nm[4:]} of {wn}'] = (with_zero, ref_med(bits(hide(wf(x))), lo_, hi_), {'today': med(wf(x), L_, H1), 'min(max)': nmin(nmax(wf(x), L_), H1)}, '')
sub_in = lambda e, new: new if isinstance(e, E) and e.op == 'in' else E(e.op, e.t, *[sub_in(a, new) for a in e.a]) if isinstance(e, E) and e.op != 'const' else e
for k_, conv in (('f2u', o('ConvertFToU', 'u', x)), ('f2s', bits(o('ConvertFToS', 's', x)))):
    for wn, wf in list(W1.items())[1:]: RULES[f'ctx {k_} of {wn}'] = (with_zero, sub_in(RULES[k_][1], hide(wf(x))), {'today': sub_in(RULES[k_][1], wf(x)), 'native': sub_in(conv, wf(x))}, '')
# the short median directly against today's median behind every neighbour, both as the driver compiles them
for nm, lo_, hi_ in (('0..1', 0.0, 1.0), ('-1..1', -1.0, 1.0), ('-1..0', -1.0, 0.0), ('0.0001..1', 0.0001, 1.0)):
    for wn, wf in W1.items(): RULES[f'same {nm} of {wn}'] = (with_zero, med(wf(x), f(lo_), f(hi_)), {'min(max)': nmin(nmax(wf(x), f(lo_)), f(hi_))}, '')
# shorter forms the search found; does the driver not do them itself?
two_u = lambda m, x: {'x': x, 'y': m.op('OpIMul', '%u', x, m.const('u', 0x9e3779b1)), 'v': m.op('OpIAdd', '%u', x, m.const('u', 77))}
yv = var('y'); a_ = add(w, u(32)); b1, b2, b3 = eq(band(w, u(64)), u(0)), eq(band(yv, u(64)), u(0)), eq(band(var('v'), u(128)), u(0))
for nm, t_, s_ in (('align down', sub(w, band(w, u(15))), band(w, u(0xfffffff0))), ('align after add', sub(a_, band(a_, u(15))), band(a_, u(0xfffffff0))), ('mask before shift', shl(band(w, u(0xffff)), 16), shl(w, 16)), ('high half', shl(band(shr(w, 16), u(0xffff)), 16), band(w, u(0xffff0000))),
                   ('one to n', land(o('UGreaterThanEqual', 'b', w, u(1)), o('ULessThanEqual', 'b', w, yv)), o('ULessThan', 'b', sub(w, u(1)), yv)), ('exponent is zero', eq(band(shr(band(w, u(0xffff)), 10), u(31)), u(0)), eq(band(w, u(0x7c00)), u(0))), ('and of ands', land(land(b1, b2), land(b1, b3)), land(b1, land(b2, b3))), ('or of ands', lor(land(b1, b2), land(b1, b3)), land(b1, lor(b2, b3)))):
    RULES['int ' + nm] = (two_u, t_, {'short': s_}, 'smt')
RULES['one over x'] = (as_f32, o('FDiv', 'f', F1, x), {'rsq(x*x), sign apart': o('FMul', 'f', g('InverseSqrt', 'f', o('FMul', 'f', x, x)), g('FSign', 'f', x)), 'fma(1/x,1,0)': fma(o('FDiv', 'f', F1, x), F1, F0)}, 'only to see the driver code')
# what reads the converted word: a compiler may join conversion and reader because SPIR-V leaves NaN and out of range open. Truth: today's form with its result hidden
hideu = lambda e: xor(e, z); S_ = lambda a: bits(a, 's')
READ_U = {'float(u)': lambda a: o('ConvertUToF', 'f', a), 'float(s)': lambda a: o('ConvertSToF', 'f', S_(a)), 'u < 5': lambda a: o('ULessThan', 'b', a, u(5)), 'u > 0x7fffffff': lambda a: o('UGreaterThan', 'b', a, u(0x7fffffff)), 's < 0': lambda a: o('SLessThan', 'b', S_(a), bits(u(0), 's')), 'u == 0': lambda a: eq(a, u(0)), 'u == ~0': lambda a: eq(a, u(0xffffffff)), 'u & 255': lambda a: band(a, u(255)), 'u >> 8': lambda a: shr(a, 8), 'min(u,15)': lambda a: umin(a, u(15)), 'u << 4': lambda a: shl(a, 4), 'u + 1': lambda a: add(a, u(1)), 'float(u & 255)': lambda a: o('ConvertUToF', 'f', band(a, u(255))), 'half bits': lambda a: o('UConvert', 'w', a), 'u*12 + 4': lambda a: add(mul(a, u(12)), u(4)), 'sel u == 0': lambda a: sel(eq(a, u(0)), u(7), a)}
for k_, conv in (('f2u', o('ConvertFToU', 'u', x)), ('f2s', bits(o('ConvertFToS', 's', x)))):
    for rn, rd in READ_U.items(): RULES[f'use {k_} {rn}'] = (with_zero, rd(hideu(RULES[k_][1])), {'native': rd(conv)}, '')
    for wn, wf in (('floor', lambda a: g('Floor', 'f', a)), ('floor(x+0.5)', lambda a: g('Floor', 'f', o('FAdd', 'f', a, f(0.5)))), ('float(u)', lambda a: o('ConvertUToF', 'f', bits(a))), ('float(s)', lambda a: o('ConvertSToF', 'f', bits(a, 's')))):
        RULES[f'use {k_} of {wn}'] = (with_zero, sub_in(RULES[k_][1], hide(wf(x))), {'native': sub_in(conv, wf(x))}, '')
# the half round trip read in other ways
RT = unpack(bor(hb, z))
for rn, rd in {'x*3': lambda a: o('FMul', 'f', a, f(3.0)), 'x+1': lambda a: o('FAdd', 'f', a, F1), 'x < 0.1': lambda a: o('FOrdLessThan', 'b', a, f(0.1)), 'to half again': lambda a: o('FConvert', 'h', a), 'uint(x)': lambda a: o('ConvertFToU', 'u', a), 'fma(x,x,-x)': lambda a: fma(a, a, o('FNegate', 'f', a)), 'minus source': lambda a: o('FSub', 'f', a, x)}.items():
    RULES[f'use half {rn}'] = (with_zero, rd(hide(soft_h2f(hb))), {'unpack(convert | z)': rd(RT)}, '')
# the rest of the operations rule 2 trusts to erase a payload
for nm, op in {'ceil': lambda a: g('Ceil', 'f', a), 'trunc': lambda a: g('Trunc', 'f', a), 'round even': lambda a: g('RoundEven', 'f', a), 'fma_1': lambda a: fma(K, a, F1), 'clamp 0 1': lambda a: nmin(nmax(a, F0), F1), 'to_int': lambda a: bits(o('ConvertFToS', 's', a)), 'div over': lambda a: o('FDiv', 'f', a, K)}.items():
    RULES['pay ' + nm] = (as_f32, op(x), {'payload erased': op(xn)}, '')
