"""search.py <trees> [threads]: superoptimizer. Takes the commonest expression trees of the census (census.pkl) by card time and enumerates all shorter expressions over the host operations, bottom up,
equal ones by their values on test inputs kept once. What agrees with a tree on every test input is a candidate, not a rule: it goes to smt.py or prove.py. Values follow the card: denormals are zero for
arithmetic, arithmetic makes one NaN, min and max give the other operand of a NaN and order the zeros. -> out/search.jsonl, resumable; "cut": the budget ended before all shorter expressions were tried"""
import sys, re, os, json, time, pickle, collections, numpy as np; from multiprocessing import Pool
sys.path.insert(1, '/opt/vesuvite-lab/parity-4090/rule-finder'); D = '/opt/vesuvite-lab/parity-4090/rule-finder/'; U = np.uint32; NAN = U(0x7fffffff); np.seterr(all='ignore')
fl = lambda a: a.view(np.float32)
def flush(a): return np.where((a & 0x7f800000) == 0, a & 0x80000000, a).astype(U)
def res(r): r = np.ascontiguousarray(r.astype(np.float32)).view(U); return np.where((r & 0x7fffffff) > 0x7f800000, NAN, flush(r)).astype(U)
def two(f): return lambda a, b: res(f(fl(flush(a)), fl(flush(b))))
def fma(a, b, c): x, y, z = (fl(flush(v)).astype(np.float64) for v in (a, b, c)); return res(x * y + z)
isnan = lambda a: (a & 0x7fffffff) > 0x7f800000
def key(a): return np.where(a >> 31 != 0, ~a, a | 0x80000000).astype(U)
def fmin(a, b): return np.where(isnan(a), b, np.where(isnan(b), a, np.where(key(a) < key(b), a, b))).astype(U)
def fmax(a, b): return np.where(isnan(a), b, np.where(isnan(b), a, np.where(key(a) < key(b), b, a))).astype(U)
def cmpf(f, unordered=False): return lambda a, b: np.where(isnan(a) | isnan(b), unordered, f(fl(flush(a)), fl(flush(b))))
s32 = lambda a: a.astype(np.int32) if a.dtype != np.int32 else a
sv = lambda a: a.view(np.int32)
def tou(a): x = fl(a); return np.where(isnan(a) | (x <= 0), 0, np.where(x >= 4294967296.0, 0xffffffff, np.clip(x, 0, 4294967040.0).astype(np.uint64))).astype(U)
def tos(a): x = fl(a); return np.where(isnan(a), 0, np.where(x >= 2147483648.0, 0x7fffffff, np.clip(np.nan_to_num(x), -2147483648.0, 2147483520.0).astype(np.int64) & 0xffffffff)).astype(U)
def lsb(a): r = np.full(a.shape, 0xffffffff, U); [np.putmask(r, (a >> i) & 1 != 0, U(i)) for i in range(31, -1, -1)]; return r
OP2 = {'IAdd': lambda a, b: a + b, 'ISub': lambda a, b: a - b, 'IMul': lambda a, b: a * b, 'BitwiseAnd': lambda a, b: a & b, 'BitwiseOr': lambda a, b: a | b, 'BitwiseXor': lambda a, b: a ^ b, 'ShiftLeftLogical': lambda a, b: a << (b & 31),
       'ShiftRightLogical': lambda a, b: a >> (b & 31), 'ShiftRightArithmetic': lambda a, b: (sv(a) >> (b & 31).astype(np.int32)).view(U), 'UMin': np.minimum, 'UMax': np.maximum, 'SMin': lambda a, b: np.minimum(sv(a), sv(b)).view(U), 'SMax': lambda a, b: np.maximum(sv(a), sv(b)).view(U),
       'FMul': two(lambda a, b: a * b), 'FAdd': two(lambda a, b: a + b), 'FSub': two(lambda a, b: a - b), 'NMin': fmin, 'NMax': fmax}
CMP = {'IEqual': lambda a, b: a == b, 'INotEqual': lambda a, b: a != b, 'ULessThan': lambda a, b: a < b, 'ULessThanEqual': lambda a, b: a <= b, 'UGreaterThan': lambda a, b: a > b, 'UGreaterThanEqual': lambda a, b: a >= b,
       'SLessThan': lambda a, b: sv(a) < sv(b), 'SGreaterThanEqual': lambda a, b: sv(a) >= sv(b), 'SGreaterThan': lambda a, b: sv(a) > sv(b), 'SLessThanEqual': lambda a, b: sv(a) <= sv(b), 'FOrdEqual': cmpf(np.equal), 'FOrdNotEqual': cmpf(np.not_equal), 'FUnordNotEqual': cmpf(np.not_equal, True),
       'FOrdLessThan': cmpf(np.less), 'FOrdGreaterThan': cmpf(np.greater), 'FOrdLessThanEqual': cmpf(np.less_equal), 'FOrdGreaterThanEqual': cmpf(np.greater_equal), 'FUnordGreaterThanEqual': cmpf(np.greater_equal, True), 'FUnordLessThan': cmpf(np.less, True), 'FUnordGreaterThan': cmpf(np.greater, True), 'FUnordLessThanEqual': cmpf(np.less_equal, True)}
OP1 = {'FAbs': lambda a: a & U(0x7fffffff), 'FNegate': lambda a: a ^ U(0x80000000), 'Not': lambda a: ~a, 'ConvertUToF': lambda a: a.astype(np.float32).view(U), 'ConvertSToF': lambda a: sv(a).astype(np.float32).view(U), 'ConvertFToU': tou, 'ConvertFToS': tos,
       'Floor': lambda a: res(np.floor(fl(flush(a)))), 'FindILsb': lsb, 'BitCount': lambda a: np.bitwise_count(a).astype(U)}
BOOL = {'LogicalAnd': np.logical_and, 'LogicalOr': np.logical_or, 'LogicalNotEqual': np.not_equal, 'LogicalEqual': np.equal}
def parse(s):
    """the census text as nested tuples; None for operations outside the search"""
    p = [0]
    def go():
        m = re.compile(r'[^(),]+').match(s, p[0]); t = m[0]; p[0] = m.end()
        if p[0] < len(s) and s[p[0]] == '(':
            p[0] += 1; a = []
            while True:
                a.append(go()); c = s[p[0]]; p[0] += 1
                if c == ')': break
            return (t.split(':')[0] if t.endswith((':f32', ':u32')) else t, *a)
        if re.fullmatch(r'x\d+', t): return t
        if t in ('true', 'false'): raise KeyError(t)
        if t.endswith('f') and not t.startswith('0x') or t in ('inf', '-inf'): return ('c', int(np.array([float(t.rstrip('f'))], np.float32).view(U)[0]))
        return ('c', int(t, 0) & 0xffffffff)
    r = go(); return r
def size(t): return 0 if isinstance(t, str) or t[0] == 'c' else 1 + sum(size(a) for a in t[1:])
def distinct(t, seen=None):
    seen = set() if seen is None else seen
    if not isinstance(t, str) and t[0] != 'c':
        for a in t[1:]: distinct(a, seen)
        seen.add(t)
    return len(seen)
def show(t): return t if isinstance(t, str) else (hex(t[1]) if t[1] < 1 << 20 or t[1] > 0xfff00000 else '%gf' % np.array([t[1]], U).view(np.float32)[0]) if t[0] == 'c' else t[0] + '(' + ', '.join(show(a) for a in t[1:]) + ')'
def run(t, env, n):
    if isinstance(t, str): return env[t]
    if t[0] == 'c': return np.full(n, t[1], U)
    a = [run(x, env, n) for x in t[1:]]; o = t[0]
    if o == 'Select':
        if a[0].dtype != bool: raise KeyError('select')
        return np.where(a[0], a[1], a[2])
    if o == 'Fma': return fma(*a)
    if o == 'LogicalNot': return ~a[0]
    f = OP2.get(o) or CMP.get(o) or OP1.get(o) or BOOL.get(o)
    if f is None: raise KeyError(o)
    if (o in BOOL) != (a[0].dtype == bool): raise KeyError('types')
    return f(*a)
SPECIAL = [0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 255, 256, 0x3ff, 0xffff, 0x10000, 0x1fffff, 0x7ffff, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe, 0xffffffff, 0xffffffe0, 0xffffffdf, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0xffc12345, 0x00800000, 0x00400000, 0x807fffff, 0x80800000, 0x437f0000, 0x4f800000, 0x4f000000, 0xcf000000, 0x477fe000, 0x3727c5ac, 0xc1200000, 0x42c80000]
def inputs(names, bools, consts, n, seed=1):
    r = np.random.default_rng(seed); sp = np.array(SPECIAL + [c + d & 0xffffffff for c in consts for d in (-1, 0, 1)], np.uint64).astype(U); env = {}
    for x in names:
        if x in bools: env[x] = r.integers(0, 2, n).astype(bool); continue
        k = r.integers(0, 5, n); v = np.where(k < 2, r.choice(sp, n), np.where(k == 2, r.integers(0, 1 << 32, n, dtype=np.uint64).astype(U), np.where(k == 3, (r.normal(0, 4, n)).astype(np.float32).view(U), r.integers(0, 4096, n).astype(U)))).astype(U); env[x] = v
    same = r.integers(0, 6, n) == 0; words = [x for x in names if x not in bools]
    for x in words[1:]: env[x] = np.where(same, env[words[0]], env[x]).astype(U)
    return env
def boolean(t, out=None, want=False):
    """names used as conditions"""
    out = set() if out is None else out
    if isinstance(t, str):
        if want: out.add(t)
    elif t[0] != 'c':
        for i, a in enumerate(t[1:]): boolean(a, out, t[0] in BOOL or t[0] == 'LogicalNot' or t[0] == 'Select' and i == 0)
    return out
def consts(t, out):
    if not isinstance(t, str):
        if t[0] == 'c': out.add(t[1])
        else: [consts(a, out) for a in t[1:]]
    return out
NEAR = 128; LIMIT = 40000; BUDGET = 25.0  # seconds of processor time a tree
def search(job):
    """the shortest expressions equal to the tree on the test inputs, at most two operations below its size and at most three operations"""
    text, weight, sites = job
    try: t = parse(text)
    except (KeyError, ValueError, AttributeError, IndexError): return None
    names = sorted(set(re.findall(r'\bx\d+\b', text))); b = boolean(t); cs = consts(t, set()); full = distinct(t)
    if len(names) > 4 or full < 2: return None
    env = inputs(names, b, cs, NEAR)
    try: goal = run(t, env, NEAR)
    except KeyError: return None
    want = goal.tobytes(); more = min(3, full - 1); pool = sorted(cs | {0, 1, 0xffffffff} | {c + d & 0xffffffff for c in cs for d in (-1, 1)} | {~c & 0xffffffff for c in cs} | {x - y & 0xffffffff for x in cs for y in cs if x > y} | ({31} if any(c < 64 for c in cs) else set()) | ({0x3f800000} if any(0x30000000 < c < 0x50000000 for c in cs) else set()))
    words = [(x, env[x]) for x in names if x not in b] + [(('c', c), np.full(NEAR, c, U)) for c in pool]; conds = [(x, env[x]) for x in names if x in b]; seen = {v.tobytes() for _, v in words + conds}; found = []
    level = {0: (words, conds)}; stop = time.process_time() + BUDGET; late = lambda: time.process_time() > stop; cut = False
    for x, v in words + conds:
        if v.dtype == goal.dtype and v.tobytes() == want: return text, weight, sites, full, [(0, show(x))], False
    for k in range(1, more + 1):
        nw, nc = [], []; last = k == more
        def put(e, v, lst):
            q = v.tobytes()
            if q == want and v.dtype == goal.dtype: found.append((k, show(e))); return
            if last or q in seen: return
            seen.add(q); lst.append((e, v))
        def pairs(which):
            for i in range(k):
                j = k - 1 - i
                for x in level[i][which]:
                    for y in level[j][which]: yield x, y
        count = 0
        for (x, v), (y, w) in pairs(0):
            if isinstance(x, tuple) and x[0] == 'c' and isinstance(y, tuple) and y[0] == 'c': continue
            count += 1
            if count > LIMIT or len(found) > 5 or count % 64 == 0 and late(): cut = cut or count > LIMIT or late(); break
            order = str(x) <= str(y)
            for o, f in OP2.items():
                if not order and o in ('IAdd', 'IMul', 'BitwiseAnd', 'BitwiseOr', 'BitwiseXor', 'UMin', 'UMax', 'SMin', 'SMax', 'FMul', 'FAdd', 'NMin', 'NMax'): continue
                put((o, x, y), f(v, w), nw)
            if goal.dtype == bool or not last:
                for o, f in CMP.items(): put((o, x, y), f(v, w), nc)
        for (x, v) in level[k - 1][0]:
            for o, f in OP1.items(): put((o, x), f(v), nw)
        for (x, v) in level[k - 1][1]: put(('LogicalNot', x), ~v, nc)
        for (x, v), (y, w) in pairs(1):
            for o, f in BOOL.items(): put((o, x, y), f(v, w), nc)
        for i in range(k):
            for c, cv in level[i][1]:
                if late(): cut = True; break
                for j in range(k - i):
                    for x, v in level[j][0]:
                        if late(): break
                        for y, w in level[k - 1 - i - j][0]:
                            if x is not y: put(('Select', c, x, y), np.where(cv, v, w), nw)
                    if len(found) > 5: break
        if k == 1 or not last:
            for x, v in level[k - 1][0]:
                if late(): cut = True; break
                for y, w in words:
                    for z, q in words: put(('Fma', x, y, z), fma(v, w, q), nw)
        level[k] = (nw, nc)
        if found: break
    good = []
    for k, e in dict.fromkeys(found): good.append((k, e))
    return text, weight, sites, full, good, cut
def confirm(text, e):
    """the candidate on a million other inputs"""
    t = parse(text); c = parse(re.sub(r'(?<![\w.])(-?[\d.]+(?:e[+-]?\d+)?)f', r'\1f', e.replace(' ', ''))); names = sorted(set(re.findall(r'\bx\d+\b', text))); b = boolean(t); cs = consts(t, set()); n = 1 << 20; env = inputs(names, b, cs, n, 7); a, d = run(t, env, n), run(c, env, n); return int((a != d).sum())
def both(job): return job[0], search(job)
if __name__ == '__main__':
    import ir; W = ir.W; C = pickle.load(open(D + 'census.pkl', 'rb')); w = collections.Counter(); s = collections.Counter(); pr = collections.Counter()
    skip = re.compile(r'1\.17549435e-38|Select\(FOrdEqual|FUnordGreaterThanEqual\(FAbs|:u64|:f16|u32x2|Image|0xb7a00000')
    for h, v in C.items():
        for k, (n, one, z) in v[6].items():
            if 2 <= z <= 8 and not skip.search(k): w[k] += W[h][1] * n * z / v[0]; s[k] += n; pr[k] += 1
    jobs = [(k, v, s[k]) for k, v in w.most_common() if pr[k] >= 4][:int(sys.argv[1])]; T = sum(W[h][1] for h in C); path = D + 'out/search.jsonl'; have = {json.loads(l)['tree'] for l in open(path)} if os.path.exists(path) else set()
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 1) as p, open(path, 'a') as out:
        for k, r in p.imap_unordered(both, [j for j in jobs if j[0] not in have], 1):
            ok = []
            for n, e in (r[4] if r else []):
                try: bad = confirm(k, e)
                except Exception as x: bad = repr(x)[:60]
                if bad == 0: ok.append((n, e))
            print(json.dumps({'tree': k, 'share': 100 * w[k] / T, 'sites': s[k], 'inside': r is not None, 'size': r and r[3], 'forms': ok, 'cut': r and r[5]}), file=out, flush=True)
