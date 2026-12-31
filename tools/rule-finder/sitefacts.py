"""sitefacts.py: what a rule must know about the place it fires in: who can see the payload of a NaN, whether a half was made from a float, whether a conversion's input is in range"""
from ranges import *
# operations that give the same bits for every NaN payload on the card (prove.py c, rows 'nan ...'); numbers of the operands that may be the NaN
ERASE = {'OpFMul', 'OpFAdd', 'OpFSub', 'OpFDiv', 'OpFOrdLessThan', 'OpFOrdGreaterThan', 'OpFOrdLessThanEqual', 'OpFOrdGreaterThanEqual', 'OpFOrdEqual', 'OpFUnordNotEqual', 'OpFUnordGreaterThanEqual', 'OpFUnordLessThan', 'OpFUnordGreaterThan', 'OpFUnordLessThanEqual', 'OpFOrdNotEqual', 'OpFUnordEqual', 'OpConvertFToU', 'OpConvertFToS', 'OpIsNan', 'OpIsInf'}
ERASE_EXT = {'Fma', 'Sqrt', 'InverseSqrt', 'Exp2', 'Log2', 'Floor', 'Trunc', 'Ceil', 'RoundEven'}
PASS = {'OpSelect', 'OpPhi', 'OpFNegate', 'OpBitcast', 'OpCopyObject'}
class Facts:
    def __init__(s, m):
        s.m = m; s.uses = {}; s.r = Ranges(m)
        for l in m.lines:
            if l[1] in ('OpDecorate', 'OpName', 'OpEntryPoint'): continue
            for x in dict.fromkeys(l[2]):
                if x[0] == '%': s.uses.setdefault(x, []).append(l)
    def payload_unseen(s, v, seen=None, left=200):
        """True when every way out of v goes through an operation that erases the payload. A bitcast to a word counts as a way on only while the word goes back to a float"""
        seen = seen if seen is not None else set()
        if v in seen: return True
        seen.add(v)
        if len(seen) > left: return False
        for l in s.uses.get(v, ()):
            o, a = l[1], l[2]
            if o in ERASE: continue
            if o == 'OpExtInst':
                if a[2] in ERASE_EXT: continue
                if a[2] in ('NMin', 'NMax') and any(not s.r.of(y)[2] for y in a[3:] if y != v): continue
                if a[2] in ('FAbs', 'NMin', 'NMax') and s.payload_unseen(l[0], seen, left): continue
                return False
            if o in PASS and s.m.tyof(l[0]) in 'fus' and s.payload_unseen(l[0], seen, left): continue
            return False
        return True
    def from_float(s, v, seen=None):
        """may this word hold a half the card rounded from a float? Then the driver would fold a plain conversion back"""
        seen = seen if seen is not None else set(); v = s.m.strip(v)
        if v in seen or v in s.m.val: return False
        seen.add(v); l = s.m.at.get(v)
        if l is None or len(seen) > 64: return True
        o, a = l[1], l[2]
        if o == 'OpFConvert': return s.m.tyof(v) == 'h' and s.m.tyof(a[1]) != 'h'
        if o == 'OpExtInst': return True
        if o == 'OpLoad': return s.storage(a[1]) not in ('StorageBuffer', 'PhysicalStorageBuffer', 'PushConstant', 'Input', 'UniformConstant')  # the driver forwards stores of its own memory
        if o in ('OpFunctionParameter', 'OpFunctionCall'): return True
        if o.startswith(('OpImage', 'OpGroupNon', 'OpAtomic')): return o.startswith('OpGroupNon')
        k = a[1:] if o != 'OpPhi' else a[1::2]
        if o == 'OpSelect': k = a[2:]
        if o in ('OpShiftLeftLogical', 'OpShiftRightLogical'): k = a[1:2]
        return any(s.from_float(x, seen) for x in k if x[0] == '%')
    def storage(s, p):
        l = s.m.at.get(p)
        while l and l[1] in ('OpAccessChain', 'OpInBoundsAccessChain', 'OpPtrAccessChain'): l = s.m.at.get(l[2][1])
        if l is None: return '?'
        return l[2][1] if l[1] == 'OpVariable' else 'PhysicalStorageBuffer' if l[1] in ('OpConvertUToPtr', 'OpBitcast') else '?'
    def flushed(s, v, seen=None):
        """no denormal: the cube rules are proven only for such words. Sign and magnitude masks keep it"""
        seen = seen if seen is not None else set(); m = s.m; v = m.strip(v)
        if v in m.val: k = m.val[v] & 0x7fffffff; return k == 0 or k >= 0x00800000
        if v in seen: return True
        seen.add(v); l = m.at.get(v)
        if l is None or len(seen) > 64: return False
        o, a = l[1], l[2]; f = lambda x: s.flushed(x, seen)
        if o in ('OpFMul', 'OpFAdd', 'OpFSub', 'OpConvertUToF', 'OpConvertSToF') or o == 'OpFConvert' and m.tyof(a[1]) == 'h': return True
        if o == 'OpExtInst' and a[2] in ('Fma', 'Sqrt', 'InverseSqrt', 'Floor'): return True
        if o == 'OpExtInst' and a[2] in ('NMin', 'NMax'): return f(a[3]) and f(a[4])
        if o == 'OpExtInst' and a[2] == 'FAbs': return f(a[3])
        if o == 'OpFNegate': return f(a[1])
        if o == 'OpBitwiseXor' or o == 'OpBitwiseAnd':
            for x, y in ((a[1], a[2]), (a[2], a[1])):
                if m.val.get(m.strip(y)) == (0x80000000 if o == 'OpBitwiseXor' else 0x7fffffff): return f(x)
            return False
        if o == 'OpPhi': return all(f(x) for x in a[1::2])
        if o == 'OpSelect':
            c = m.at.get(a[1])
            if c and c[1] == 'OpFUnordGreaterThanEqual' and m.val.get(m.strip(c[2][2])) == 0x00800000:
                b = m.at.get(m.strip(c[2][1])); y = b[2][3] if b and b[1] == 'OpExtInst' and b[2][2] == 'FAbs' else None
                if y and m.strip(y) == m.strip(a[2]) and f(a[3]): return True
            return f(a[2]) and f(a[3])
        return False
    def integer_of(s, v, den):
        """v is an integer converted to float and inside the normalized format of this denominator"""
        l = s.m.at.get(s.m.strip(v))
        if l is None or l[1] not in ('OpConvertUToF', 'OpConvertSToF'): return False
        return all(s.r.top_int(x) <= den if l[1] == 'OpConvertUToF' else den in (127, 511, 32767) and s.signed_top(x, den) for x in s.sources(l[2][1]))
    def sources(s, v):
        """the value itself, or what every call passes for a parameter"""
        m = s.m; v = m.strip(v)
        if v in m.val or m.at[v][1] != 'OpFunctionParameter': return [v]
        fn = i = None
        for l in m.lines:
            if l[1] == 'OpFunction': fn, i = l[0], 0
            elif l[1] == 'OpFunctionParameter':
                if l[0] == v: break
                i += 1
        out = [l[2][2 + i] for l in m.lines if l[1] == 'OpFunctionCall' and l[2][1] == fn]
        return out or [v]
    def signed_top(s, v, den):
        """a sign-extended field of the width of the format: shift left, arithmetic shift right; or a signed limit from below on one"""
        m = s.m; v = m.strip(v); l = m.at.get(v)
        if v in m.val: return True
        if l is None: return False
        if l[1] == 'OpShiftRightArithmetic': n = m.val.get(l[2][2]); return n is not None and 32 - n <= {127: 8, 511: 10, 32767: 16}[den]
        if l[1] == 'OpBitFieldSExtract': n = m.val.get(l[2][3]); return n is not None and n <= {127: 8, 511: 10, 32767: 16}[den]
        if l[1] == 'OpExtInst' and l[2][2] == 'SMax': return all(s.signed_top(x, den) for x in l[2][3:])
        return False
    def allows(s, name, env, k):
        """what the proof of a rule needs from its site beyond the pattern"""
        if name == 'cube larger axis': return s.flushed(env['c']) and s.flushed(env['e'])
        if name in ('cube below zero', 'cube major'): return s.flushed(env['c'])
        if name == 'norm': return s.integer_of(env['a'], -int(f32(k['d'])))
        return True
