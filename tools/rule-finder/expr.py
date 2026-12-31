"""expr.py: expressions over the host operations we emit, as SPIR-V. Types: u 32-bit word, s signed view of it, f f32, h f16, w 16-bit word, b bool.
prove(): a module that compares two expressions for 2^25 inputs a push, bit for bit, and lists the first inputs they differ in. cost(): a module that evaluates one expression many times.
The execution modes are those of our own modules, so the driver treats both sides as it treats the game's programs."""
import subprocess, struct
TY = {'u': '%u', 's': '%s32', 'f': '%f', 'h': '%h', 'w': '%w', 'b': '%b', 'l': '%l'}
class E:
    __slots__ = ('op', 't', 'a', 'k')
    def __init__(s, op, t, *a): s.op, s.t, s.a = op, t, a; s.k = (op, t) + tuple(x.k if isinstance(x, E) else x for x in a)
    def size(s): return len({n.k for n in s.walk() if n.op not in ('in', 'const', 'OpBitcast')})
    def walk(s):
        yield s
        for x in s.a:
            if isinstance(x, E): yield from x.walk()
    def text(s):
        if s.op == 'in': return s.a[0]
        if s.op == 'const': return hex(s.a[0]) if s.t in 'usw' else str(struct.unpack('<f', struct.pack('<I', s.a[0]))[0]) + 'f' if s.t == 'f' else str(s.a[0])
        if s.op == 'OpBitcast': return s.t + ':' + s.a[0].text()
        return s.op.replace('Op', '') + '(' + ', '.join(x.text() if isinstance(x, E) else str(x) for x in s.a) + ')'
def u(n): return E('const', 'u', n & 0xffffffff)
def f(x): return E('const', 'f', struct.unpack('<I', struct.pack('<f', x))[0])
def fb(n): return E('const', 'f', n)
def var(name, t='u'): return E('in', t, name)
def bits(x, t='u'): return x if x.t == t else x.a[0] if x.op == 'OpBitcast' and x.a[0].t == t else E('OpBitcast', t, x)
def o(op, t, *a): return E('Op' + op, t, *a)
def g(op, t, *a): return E(op, t, *a)  # GLSL.std.450
def sel(c, a, b): return E('OpSelect', a.t, c, a, b)
HEAD = '''OpCapability Shader
OpCapability Float16
OpCapability Int16
OpCapability Int64
OpCapability SignedZeroInfNanPreserve
OpCapability GroupNonUniform
OpExtension "SPV_KHR_maximal_reconvergence"
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid %buf %pc
OpExecutionMode %main LocalSize 1024 1 1
OpExecutionMode %main MaximallyReconvergesKHR
OpExecutionMode %main SignedZeroInfNanPreserve 32
OpExecutionMode %main SignedZeroInfNanPreserve 16
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
OpDecorate %push Block
OpMemberDecorate %push 0 Offset 0
'''
TYPES = '''%void = OpTypeVoid
%fn = OpTypeFunction %void
%u = OpTypeInt 32 0
%s32 = OpTypeInt 32 1
%w = OpTypeInt 16 0
%l = OpTypeInt 64 0
%f = OpTypeFloat 32
%h = OpTypeFloat 16
%b = OpTypeBool
%v3 = OpTypeVector %u 3
%v2h = OpTypeVector %h 2
%v2f = OpTypeVector %f 2
%v2u = OpTypeVector %u 2
%v2w = OpTypeVector %w 2
%res2 = OpTypeStruct %u %u
%arr = OpTypeRuntimeArray %u
%block = OpTypeStruct %arr
%push = OpTypeStruct %u
%p_in = OpTypePointer Input %v3
%p_buf = OpTypePointer StorageBuffer %block
%p_u = OpTypePointer StorageBuffer %u
%p_push = OpTypePointer PushConstant %push
%p_pu = OpTypePointer PushConstant %u
%gid = OpVariable %p_in Input
%buf = OpVariable %p_buf StorageBuffer
%pc = OpVariable %p_push PushConstant
'''
EXACT = {'OpFMul', 'OpFAdd', 'OpFSub', 'OpFDiv', 'Fma', 'OpFNegate'}
class Module:
    def __init__(s): s.con = {}; s.dec = []; s.body = []; s.n = 0
    def id(s): s.n += 1; return f'%t{s.n}'
    def const(s, t, n):
        k = (t, n)
        if k not in s.con: s.con[k] = f'%c{len(s.con)}'
        return s.con[k]
    def emit(s, line): s.body.append(line)
    def op(s, op, t, *a): r = s.id(); s.emit(f'{r} = {op} {t} ' + ' '.join(a)); return r
    def put(s, e, env, memo):
        if e.k in memo: return memo[e.k]
        if e.op == 'in': r = env[e.a[0]]
        elif e.op == 'const': r = s.const(e.t, e.a[0])
        else:
            a = [s.put(x, env, memo) if isinstance(x, E) else str(x) for x in e.a]
            if e.op[:2] == 'Op': r = s.op(e.op, TY[e.t] if e.t in TY else e.t, *a)
            else: r = s.op('OpExtInst', TY[e.t] if e.t in TY else e.t, '%glsl', e.op, *a)
            if e.op in EXACT: s.dec.append(f'OpDecorate {r} NoContraction')
        memo[e.k] = r; return r
    def write(s, path):
        out = [HEAD] + s.dec + [TYPES]
        for (t, n), r in s.con.items():
            if t == 'b': out.append(f'{r} = OpConstant{"True" if n else "False"} %b')
            elif t == 'f': out.append(f'{r} = OpConstant %f {hexf(n)}')
            elif t == 'h': out.append(f'{r} = OpConstant %h {hexh(n)}')
            elif t == 's': out.append(f'{r} = OpConstant %s32 {n - (1 << 32) if n >> 31 else n}')
            else: out.append(f'{r} = OpConstant {TY[t]} {n}')
        text = '\n'.join(out + ['%main = OpFunction %void None %fn', '%entry = OpLabel'] + s.body + ['OpReturn', 'OpFunctionEnd', ''])
        p = subprocess.run(['spirv-as', '--target-env', 'spv1.6', '-', '-o', path], input=text, capture_output=True, text=True)
        if p.returncode: raise SystemExit('spirv-as: ' + p.stderr[:800] + '\n' + '\n'.join(f'{i + 1} {l}' for i, l in enumerate(text.split('\n')) if str(i + 1) in p.stderr[:200]))
        v = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', path], capture_output=True, text=True)
        if v.returncode: raise SystemExit('spirv-val: ' + (v.stdout + v.stderr)[:800])
def hexf(n):
    e, m, sg = n >> 23 & 255, n & 0x7fffff, '-' if n >> 31 else ''
    if e == 255: return f'{sg}0x1.{m << 1:06x}p+128'
    if e == 0: return f'{sg}0x0p+0' if m == 0 else f'{sg}0x0.{m << 1:06x}p-126'
    return f'{sg}0x1.{m << 1:06x}p{e - 127:+d}'
def hexh(n):
    e, m, sg = n >> 10 & 31, n & 0x3ff, '-' if n >> 15 else ''
    if e == 31: return f'{sg}0x1.{m << 2:03x}p+16'
    if e == 0: return f'{sg}0x0p+0' if m == 0 else f'{sg}0x0.{m << 2:03x}p-14'
    return f'{sg}0x1.{m << 2:03x}p{e - 15:+d}'
def start(m):
    c0 = m.const('u', 0); i = m.op('OpLoad', '%v3', '%gid'); i = m.op('OpCompositeExtract', '%u', i, '0')
    p = m.op('OpLoad', '%u', m.op('OpAccessChain', '%p_pu', '%pc', c0)); return i, p
SHOW = 10
def word(m, e, r):
    if e.t == 'u': return r
    if e.t in 'fs': return m.op('OpBitcast', '%u', r)
    if e.t == 'b': return m.op('OpSelect', '%u', r, m.const('u', 1), m.const('u', 0))
    return m.op('OpUConvert', '%u', r if e.t == 'w' else m.op('OpBitcast', '%w', r))
def prove(path, pairs):
    """pairs: (a, b, inputs, nan_equal). inputs(m, x) -> {name: id} from the running number x, which takes all 2^32 values over 128 pushes.
    Pair j owns the words from 32 j: how many inputs differ, then (x, a, b) of the first ten. Every index is below 32 x pairs by construction"""
    m = Module(); i, p = start(m); m.p = p; x = m.op('OpBitwiseOr', '%u', i, m.op('OpShiftLeftLogical', '%u', p, m.const('u', 25))); one, c0 = m.const('u', 1), m.const('u', 0)
    assert len(pairs) * 32 <= 1 << 18
    for j, (a, b, inputs, nan_equal) in enumerate(pairs):
        env = inputs(m, x); env['x'] = env.get('x', x); ua, ub = word(m, a, m.put(a, env, {})), word(m, b, m.put(b, env, {})); bad = m.op('OpINotEqual', '%b', ua, ub)
        if nan_equal:
            n = [m.op('OpUGreaterThan', '%b', m.op('OpBitwiseAnd', '%u', r, m.const('u', 0x7fffffff if a.t == 'f' else 0x7fff)), m.const('u', 0x7f800000 if a.t == 'f' else 0x7c00)) for r in (ua, ub)]
            bad = m.op('OpLogicalAnd', '%b', bad, m.op('OpLogicalNot', '%b', m.op('OpLogicalAnd', '%b', *n)))
        y, z, y2, z2 = m.id(), m.id(), m.id(), m.id(); at = m.const('u', 32 * j)
        m.emit(f'OpSelectionMerge {z} None'); m.emit(f'OpBranchConditional {bad} {y} {z}'); m.emit(f'{y} = OpLabel')
        k = m.op('OpAtomicIAdd', '%u', m.op('OpAccessChain', '%p_u', '%buf', c0, at), one, c0, one); few = m.op('OpULessThan', '%b', k, m.const('u', SHOW))
        m.emit(f'OpSelectionMerge {z2} None'); m.emit(f'OpBranchConditional {few} {y2} {z2}'); m.emit(f'{y2} = OpLabel'); w = m.op('OpIAdd', '%u', m.op('OpIMul', '%u', k, m.const('u', 3)), m.const('u', 32 * j + 1))
        for q, v in enumerate((x, ua, ub)): m.emit(f'OpStore {m.op("OpAccessChain", "%p_u", "%buf", c0, m.op("OpIAdd", "%u", w, m.const("u", q)))} {v}')
        for l in (z2, z): m.emit(f'OpBranch {l}'); m.emit(f'{l} = OpLabel')
    m.write(path)
def cost(path, e, inputs, turns=64, copies=16):
    """every thread evaluates `copies` instances on different inputs in each of `turns` rounds and folds the results into its next inputs"""
    m = Module(); i, p = start(m); m.p = p; hd, bd, ct, ex = (m.id() for _ in range(4)); c0, one = m.const('u', 0), m.const('u', 1); n, acc, n2, acc2 = (m.id() for _ in range(4))
    pre = '%entry'; m.emit(f'OpBranch {hd}'); m.emit(f'{hd} = OpLabel'); m.emit(f'{n} = OpPhi %u {c0} {pre} {n2} {ct}'); m.emit(f'{acc} = OpPhi %u {i} {pre} {acc2} {ct}')
    go = m.op('OpULessThan', '%b', n, m.op('OpIAdd', '%u', p, m.const('u', turns))); m.emit(f'OpLoopMerge {ex} {ct} DontUnroll'); m.emit(f'OpBranchConditional {go} {bd} {ex}'); m.emit(f'{bd} = OpLabel'); r = acc
    for k in range(copies):
        x = m.op('OpIAdd', '%u', m.op('OpIMul', '%u', r, m.const('u', 1664525 + 2 * k)), m.const('u', 1013904223 + k)); env = inputs(m, x); env['x'] = env.get('x', x)
        v = m.put(e, env, {}); v = v if e.t == 'u' else m.op('OpBitcast', '%u', v) if e.t in 'fs' else m.op('OpSelect', '%u', v, one, c0) if e.t == 'b' else m.op('OpUConvert', '%u', v if e.t == 'w' else m.op('OpBitcast', '%w', v)); r = m.op('OpBitwiseXor', '%u', r, v)
    m.emit(f'OpBranch {ct}'); m.emit(f'{ct} = OpLabel'); m.emit(f'{n2} = OpIAdd %u {n} {one}'); m.emit(f'{acc2} = OpCopyObject %u {r}'); m.emit(f'OpBranch {hd}'); m.emit(f'{ex} = OpLabel')
    z = m.op('OpIEqual', '%b', acc, m.const('u', 0x12345678)); a, b = m.id(), m.id(); m.emit(f'OpSelectionMerge {b} None'); m.emit(f'OpBranchConditional {z} {a} {b}'); m.emit(f'{a} = OpLabel')
    m.emit(f'OpStore {m.op("OpAccessChain", "%p_u", "%buf", c0, one)} {acc}'); m.emit(f'OpBranch {b}'); m.emit(f'{b} = OpLabel'); m.write(path)
def as_f32(m, x): return {'x': m.op('OpBitcast', '%f', x)}
def as_u32(m, x): return {'x': x}
def with_zero(m, x):
    """z is 0 in every run and the driver cannot know it: the top bit of the push word"""
    return {'x': m.op('OpBitcast', '%f', x), 'z': m.op('OpShiftRightLogical', '%u', m.p, m.const('u', 31))}
