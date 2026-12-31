"""apply.py: rewrites a real module with rules, for measuring only. A rule is (pattern, replacement, guard): the same expressions the proofs use. Variables bind any value; a variable '#name' binds a constant.
Bitcasts are looked through, operands of commutative operations match in both orders. The new operations stand right before the root of the match; what nobody reads any more is taken out."""
import re, subprocess, struct, collections, sys; from expr import *
COMM = {'OpBitwiseAnd', 'OpBitwiseOr', 'OpBitwiseXor', 'OpIAdd', 'OpIMul', 'OpFMul', 'OpFAdd', 'OpIEqual', 'OpINotEqual', 'OpLogicalAnd', 'OpLogicalOr', 'OpFOrdEqual', 'NMin', 'NMax', 'UMin', 'UMax'}
PURE = ('OpSelect', 'OpI', 'OpU', 'OpS', 'OpF', 'OpBit', 'OpShift', 'OpNot', 'OpLogical', 'OpComposite', 'OpConvert', 'OpExtInst', 'OpVectorShuffle', 'OpPhi', 'OpCopyObject')
KEEP = ('OpStore', 'OpSwitch', 'OpFunction', 'OpImage', 'OpUnreachable', 'OpSelectionMerge', 'OpSetMesh')
class Mod:
    def __init__(s, path):
        t = subprocess.run(['spirv-dis', '--no-color', '--raw-id', path], capture_output=True, text=True, check=True).stdout.split('\n'); s.lines = []
        for l in t:
            if l.startswith(';') or not l.strip(): continue
            m = re.match(r'\s*(?:(%\d+) = )?(Op\w+)\s?(.*)', l); s.lines.append([m[1], m[2], re.findall(r'"[^"]*"|\S+', m[3])])
        s.bound = 1 + max(int(l[0][1:]) for l in s.lines if l[0]); s.at = {l[0]: l for l in s.lines if l[0]}; s.glsl = next(l[0] for l in s.lines if l[1] == 'OpExtInstImport')
        s.types = {}; s.made = []; s.dec = []
        for r, o, a in s.lines:
            if o == 'OpTypeInt': s.types[r] = {('32', '0'): 'u', ('32', '1'): 's', ('16', '0'): 'w', ('64', '0'): 'l'}.get(tuple(a), '?')
            elif o == 'OpTypeFloat': s.types[r] = {'32': 'f', '16': 'h'}.get(a[0], '?')
            elif o == 'OpTypeBool': s.types[r] = 'b'
        s.ty = {v: k for k, v in s.types.items()}
        s.con = {}; s.val = {}
        for r, o, a in s.lines:
            if o == 'OpConstant' and s.types.get(a[0], '?') in 'usfhw':
                t = s.types[a[0]]; v = a[1]
                if t in 'usw': n = int(v) & 0xffffffff
                elif t == 'f': n = struct.unpack('<I', struct.pack('<f', float.fromhex(v) if 'x' in v else float(v)))[0] if not v.endswith('p+128') else (0x80000000 if v[0] == '-' else 0) | 0x7f800000 | int((v.split('.') + ['0p'])[1].split('p')[0].ljust(6, '0') or '0', 16) >> 1
                else: n = struct.unpack('<H', struct.pack('<e', float.fromhex(v) if 'x' in v else float(v)))[0] if not v.endswith('p+16') else (0x8000 if v[0] == '-' else 0) | 0x7c00 | (int(v.split('.')[1].split('p')[0].ljust(3, '0'), 16) >> 2 if '.' in v else 0)
                s.val[r] = n; s.con.setdefault((t, n), r)
            elif o == 'OpConstantNull' and s.types.get(a[0], '?') in 'usfhw': s.val[r] = 0; s.con.setdefault((s.types[a[0]], 0), r)
    def new(s): s.bound += 1; return f'%{s.bound - 1}'
    def typ(s, t):
        if t in s.ty: return s.ty[t]
        r = s.new(); decl = {'u': ('OpTypeInt', ['32', '0']), 's': ('OpTypeInt', ['32', '1']), 'w': ('OpTypeInt', ['16', '0']), 'f': ('OpTypeFloat', ['32']), 'h': ('OpTypeFloat', ['16']), 'b': ('OpTypeBool', [])}
        if t in decl: l = [r, *decl[t]]
        elif t in ('%v2f', '%v2u', '%v2h'):
            q = s.typ(t[3]); l = [r, 'OpTypeVector', [q, '2']]; have = next((x for x in s.lines + s.made if x[1] == 'OpTypeVector' and x[2] == [q, '2']), None)
            if have: s.ty[t] = have[0]; return have[0]
        else: raise KeyError(t)
        s.made.append(l); s.ty[t] = r; s.types[r] = t; s.at[r] = l; return r
    def const(s, t, n):
        if (t, n) not in s.con:
            ty = s.typ(t); r = s.new(); txt = hexf(n) if t == 'f' else hexh(n) if t == 'h' else str(n - (1 << 32) if t == 's' and n >> 31 else n); l = [r, 'OpConstant', [ty, txt]]; s.made.append(l); s.at[r] = l; s.con[t, n] = r; s.val[r] = n
        return s.con[t, n]
    def tyof(s, v): return s.types.get(s.at[v][2][0], s.at[v][2][0])
    def strip(s, v):
        while s.at[v][1] == 'OpBitcast' and s.tyof(v) in ('u', 's', 'f'): v = s.at[v][2][1]
        return v
    def match(s, e, v, env):
        """binds the variables of e so that e is the value v; True when it fits"""
        if e.op == 'in':
            n = e.a[0]; b = s.strip(v)
            if n[0] == '#' and b not in s.val: return False
            if n in env: return env[n] == b or b in s.val and s.val[b] == s.val.get(env[n])
            env[n] = b; return True
        if e.op == 'const':
            b = s.strip(v); return b in s.val and s.val[b] == e.a[0] & 0xffffffff or e.t == 'b' and s.at[v][1] == ('OpConstantTrue' if e.a[0] else 'OpConstantFalse')
        if e.op == 'OpBitcast' and e.t in 'usf': return s.match(e.a[0], v, env)
        b = v if e.op == 'OpBitcast' else s.strip(v); l = s.at[b]
        if e.op[:2] == 'Op':
            if l[1] != e.op: return False
            a = l[2][1:]
        else:
            if l[1] != 'OpExtInst' or l[2][2] != e.op: return False
            a = l[2][3:]
        if len(a) != len(e.a): return False
        def fit(order, env):
            for x, y in zip(e.a, order):
                if isinstance(x, E):
                    if y[0] != '%' or not s.match(x, y, env): return False
                elif str(x) != y: return False
            return True
        for order in ([a, a[::-1]] if e.op in COMM and len(a) == 2 else [a]):
            q = dict(env)
            if fit(order, q): env.clear(); env.update(q); return True
        return False
    def build(s, e, env, out, memo):
        if e.k in memo: return memo[e.k]
        if e.op == 'in':
            v = env[e.a[0]]
            if v in s.val: r = s.const(e.t, s.val[v])
            elif s.tyof(v) == e.t: r = v
            else: r = s.new(); l = [r, 'OpBitcast', [s.typ(e.t), v]]; out.append(l); s.at[r] = l
        elif e.op == 'const': r = s.const(e.t, e.a[0])
        else:
            a = [s.build(x, env, out, memo) if isinstance(x, E) else str(x) for x in e.a]; t = s.typ(e.t); r = s.new()
            l = [r, e.op, [t, *a]] if e.op[:2] == 'Op' else [r, 'OpExtInst', [t, s.glsl, e.op, *a]]; out.append(l); s.at[r] = l
            if e.op in EXACT: s.dec.append([None, 'OpDecorate', [r, 'NoContraction']])
        memo[e.k] = r; return r
    def zero(s):
        """a zero no compiler can know: the top byte of the first pushed address (cards address below 2^47)"""
        if not hasattr(s, 'z'):
            pc = next(l for l in s.lines if l[1] == 'OpVariable' and l[2][1] == 'PushConstant'); pu = next(l[0] for l in s.lines if l[1] == 'OpTypePointer' and l[2] == ['PushConstant', s.ty['u']])
            a, b, s.z = s.new(), s.new(), s.new(); k = lambda n: s.const('u', n); s.first = [[a, 'OpAccessChain', [pu, pc[0], k(0), k(1)]], [b, 'OpLoad', [s.ty['u'], a]], [s.z, 'OpShiftRightLogical', [s.ty['u'], b, k(24)]]]
            for l in s.first: s.at[l[0]] = l
        return s.z
    def run(s, rules, place=None):
        """rules: {name: (pattern, replacement or function of the constants, guard(constants) or None)}. place(name, root, bindings) -> False: not here, True: here, or another replacement"""
        n = collections.Counter(); body = next(i for i, l in enumerate(s.lines) if l[1] == 'OpFunction'); out = []; sub = {}; roots = collections.defaultdict(list)
        for name, (pat, rep, guard) in rules.items(): roots[pat.op].append((name, pat, rep, guard))
        for l in s.lines[body:]:
            if l[0] and l[1] not in ('OpPhi', 'OpLabel', 'OpFunction'):
                for name, pat, rep, guard in roots.get(l[1] if l[1] != 'OpExtInst' else l[2][2], ()):
                    env = {}
                    if s.types.get(l[2][0], '?') not in {'u': 'usf', 's': 'usf', 'f': 'usf'}.get(pat.t, pat.t) or not s.match(pat, l[0], env): continue
                    k = {c[1:]: s.val[v] for c, v in env.items() if c[0] == '#'}
                    if guard and not guard(k): continue
                    here = place(name, l, env) if place else True
                    if here is False: continue
                    e = here if isinstance(here, E) else rep(k) if callable(rep) else rep; add = []; v = s.build(e, env, add, {}); out += add; t = l[2][0]
                    if s.tyof(v) != s.types[t]: l[1:] = ['OpBitcast', [t, v]]
                    else: l[1:] = ['OpCopyObject', [t, v]]
                    n[name] += 1; break
            out.append(l)
        s.lines[body:] = out
        if hasattr(s, 'first'):
            main = next(l[2][1] for l in s.lines if l[1] == 'OpEntryPoint'); i = next(i for i, l in enumerate(s.lines) if l[1] == 'OpFunction' and l[0] == main); i = next(j for j in range(i, len(s.lines)) if s.lines[j][1] == 'OpLabel') + 1
            while s.lines[i][1] == 'OpVariable': i += 1
            s.lines[i:i] = s.first
        if s.dec: i = next(i for i, l in enumerate(s.lines) if l[1].startswith('OpType')); s.lines[i:i] = s.dec
        i = next(i for i, l in enumerate(s.lines) if l[1] == 'OpFunction'); s.lines[i:i] = s.made; s.clean(); return dict(n)
    def clean(s):
        while True:
            used = {x for l in s.lines if l[1] not in ('OpDecorate', 'OpName', 'OpEntryPoint') for x in l[2] if x[0] == '%'}
            dead = {l[0] for l in s.lines if l[0] and l[0] not in used and l[1].startswith(PURE) and not l[1].startswith(KEEP)}
            if not dead: return
            s.lines = [l for l in s.lines if l[0] not in dead and not (l[1] == 'OpDecorate' and l[2][0] in dead)]
    def write(s, path):
        t = '\n'.join((f'{r} = ' if r else '') + o + ' ' + ' '.join(a) for r, o, a in s.lines); p = subprocess.run(['spirv-as', '--target-env', 'spv1.6', '--preserve-numeric-ids', '-', '-o', path], input=t, capture_output=True, text=True)
        if p.returncode: raise SystemExit('spirv-as: ' + p.stderr[:600])
        v = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', '--scalar-block-layout', path], capture_output=True, text=True)
        if v.returncode: raise SystemExit('spirv-val: ' + (v.stdout + v.stderr)[:900])
