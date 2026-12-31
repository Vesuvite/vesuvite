"""ranges.py: what is certain about a float of a module: (lowest, highest, may be NaN). Interval arithmetic rounded outwards by one float; anything unknown is (-inf, inf, True).
Used to count the float to integer conversions whose input is proven in range, so that the plain conversion is defined by SPIR-V itself."""
import math, struct
INF = math.inf; TOP = (-INF, INF, True)
def f32(n): return struct.unpack('<f', struct.pack('<I', n))[0]
def out(lo, hi, nan):
    if math.isnan(lo) or math.isnan(hi): return TOP
    def rnd(x, up):
        if math.isinf(x) or x == 0: return x
        if abs(x) >= 3.4028235e38: return math.copysign(INF, x) if (x > 0) == up else math.copysign(3.4028234663852886e38, x)
        w = struct.unpack('<I', struct.pack('<f', x))[0]; y = f32(w)
        if (y < x) if up else (y > x): y = f32(w + (1 if (x > 0) == up else -1))
        return y
    return (rnd(lo, False), rnd(hi, True), nan)
def mul(a, b):
    c = [0.0 if x == 0 or y == 0 else x * y for x in a[:2] for y in b[:2]]; zero = lambda r: r[0] <= 0 <= r[1]; inf = lambda r: math.isinf(r[0]) or math.isinf(r[1])
    return out(min(c), max(c), a[2] or b[2] or zero(a) and inf(b) or zero(b) and inf(a))
def add(a, b):
    lo, hi = a[0] + b[0], a[1] + b[1]; nan = a[2] or b[2] or a[1] == INF and b[0] == -INF or a[0] == -INF and b[1] == INF
    return out(-INF if math.isnan(lo) else lo, INF if math.isnan(hi) else hi, nan)
class Ranges:
    def __init__(s, m): s.m = m; s.memo = {}
    def top_int(s, v, d=0):
        """largest value of an unsigned word"""
        m = s.m
        if v in m.val: return m.val[v]
        l = m.at.get(v); full = 0xffffffff
        if d > 20 or l is None: return full
        o, a = l[1], l[2]; g = lambda i: s.top_int(a[i], d + 1); low = lambda n: (1 << n.bit_length()) - 1
        if o == 'OpBitwiseAnd': return min(g(1), g(2))
        if o in ('OpBitwiseOr', 'OpBitwiseXor'): return low(g(1) | g(2))
        if o == 'OpShiftRightLogical' and a[2] in m.val and m.val[a[2]] < 32: return g(1) >> m.val[a[2]]
        if o == 'OpShiftLeftLogical' and a[2] in m.val and m.val[a[2]] < 32: n = g(1) << m.val[a[2]]; return n if n <= full else full
        if o == 'OpIAdd': n = g(1) + g(2); return n if n <= full else full
        if o == 'OpIMul': n = g(1) * g(2); return n if n <= full else full
        if o == 'OpSelect': return max(g(2), g(3))
        if o == 'OpExtInst' and a[2] == 'UMin': return min(g(3), g(4))
        if o == 'OpExtInst' and a[2] == 'UMax': return max(g(3), g(4))
        if o == 'OpUConvert': return 0xffff
        if o == 'OpBitCount': return 32
        if o == 'OpBitcast' and m.tyof(a[1]) in 'us': return g(1)
        if o == 'OpPhi': return full
        return full
    def of(s, v, d=0):
        if v in s.memo: return s.memo[v]
        m = s.m
        if v in m.val and m.tyof(v) in 'fu': x = f32(m.val[v]); return TOP if math.isnan(x) else (x, x, False)
        l = m.at.get(v)
        if l is None or d > 60: return TOP
        s.memo[v] = TOP; r = s.step(l, d + 1); s.memo[v] = r; return r
    def step(s, l, d):
        o, a = l[1], l[2]; g = lambda i: s.of(a[i], d); m = s.m
        if o in ('OpBitcast', 'OpCopyObject'): return g(1)
        if o == 'OpFMul' and a[1] == a[2]: q = mul(g(1), g(1)); return (max(0.0, q[0]), q[1], g(1)[2])
        if o == 'OpFMul': return mul(g(1), g(2))
        if o == 'OpFAdd': return add(g(1), g(2))
        if o == 'OpFNegate': q = g(1); return (-q[1], -q[0], q[2])
        if o == 'OpFSub': q = g(2); return add(g(1), (-q[1], -q[0], q[2]))
        if o == 'OpFDiv':
            p, q = g(1), g(2)
            if q[0] > 0 or q[1] < 0: return mul(p, out(min(1 / q[0], 1 / q[1]), max(1 / q[0], 1 / q[1]), q[2]))
            return TOP
        if o == 'OpConvertUToF': return out(0.0, float(s.top_int(a[1])), False)
        if o == 'OpConvertSToF': n = s.top_int(a[1]); return (0.0, float(n), False) if n < 1 << 31 else (-2147483648.0, 2147483648.0, False)
        if o == 'OpSelect':
            p, q = g(2), g(3); c = m.at.get(a[1])
            if c and c[1] == 'OpFUnordGreaterThanEqual' and p != TOP: pass
            return (min(p[0], q[0]), max(p[1], q[1]), p[2] or q[2])
        if o == 'OpPhi': return TOP
        if o == 'OpFConvert' and m.tyof(a[1]) == 'h': return (-INF, INF, True)
        if o != 'OpExtInst': return TOP
        k = a[2]; g = lambda i: s.of(a[i], d)
        if k in ('NMin', 'NMax'):
            p, q = g(3), g(4); f = min if k == 'NMin' else max; lo, hi = f(p[0], q[0]), f(p[1], q[1])
            if p[2]: lo, hi = min(lo, q[0]), max(hi, q[1])
            if q[2]: lo, hi = min(lo, p[0]), max(hi, p[1])
            return (lo, hi, p[2] and q[2])
        if k == 'Fma': return add(mul(g(3), g(4)), g(5))
        if k == 'FAbs': p = g(3); return (0.0 if p[0] <= 0 <= p[1] else min(abs(p[0]), abs(p[1])), max(abs(p[0]), abs(p[1])), p[2])
        if k in ('Floor', 'Trunc', 'Ceil', 'RoundEven'):
            p = g(3); f = {'Floor': math.floor, 'Trunc': math.trunc, 'Ceil': math.ceil, 'RoundEven': round}[k]; e = lambda x: x if math.isinf(x) else float(f(x)); return (e(p[0]), e(p[1]), p[2])
        if k == 'Sqrt': p = g(3); return out(math.sqrt(max(p[0], 0.0)), math.sqrt(max(p[1], 0.0)) * (1 + 1e-6), p[2] or p[0] < 0)
        if k in ('Sin', 'Cos'): return (-1.0001, 1.0001, True)
        if k == 'Exp2': p = g(3); return (0.0, INF if p[1] >= 128 else 2.0 ** p[1] * (1 + 1e-5), p[2])
        return TOP
def fits_u32(r): return not r[2] and r[0] > -1 and r[1] < 4294967296.0
def fits_s32(r): return not r[2] and r[0] > -2147483904.0 and r[1] < 2147483648.0
if __name__ == '__main__':  # the fallible parts, checked against numbers
    import random; from types import SimpleNamespace as NS
    for _ in range(200000):
        a, b = sorted(random.uniform(-9, 9) * 10 ** random.randint(-20, 20) for _ in 'ab'); c, e = sorted(random.uniform(-9, 9) * 10 ** random.randint(-20, 20) for _ in 'ab'); x, y = random.uniform(a, b), random.uniform(c, e)
        f = lambda t: struct.unpack('<f', struct.pack('<f', t))[0]
        for q, v in ((mul((a, b, False), (c, e, False)), x * y), (add((a, b, False), (c, e, False)), x + y)):
            if abs(v) < 3e38: assert q[0] <= f(v) <= q[1], (a, b, c, e, x, y, q)
    print('interval arithmetic holds for 200000 random boxes')
