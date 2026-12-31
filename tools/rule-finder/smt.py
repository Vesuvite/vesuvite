"""smt.py: rules with several inputs, proven over bit vectors and IEEE floats by Z3. unsat = no input tells the two forms apart. Each query also has a planted wrong twin that must be found."""
import time; from z3 import *
u = lambda n: BitVecVal(n, 32); R = []
def rule(name, a, b, wrong, *given): R.append((name, a, b, wrong, given))
def ffs(x):  # FindILsb: all ones for 0
    r = u(0xffffffff)
    for i in reversed(range(32)): r = If(Extract(i, i, x) == 1, u(i), r)
    return r
umin = lambda a, b: If(ULT(a, b), a, b); x, y, z, s = BitVecs('x y z s', 32); C = u(0xffffffe0)
today = If(x == 0, If(y == 0, u(0xffffffff), ffs(y) + 32), ffs(x))
rule('lowest bit of 64: min(low, high|32)', today, umin(ffs(x), ffs(y) | 32), umin(ffs(x), ffs(y) + 32))
held = If(UGE(x + s, s), umin(x + s, C), C)
rule('address + offset without wrap: min(x, C-s)+s, s <= C', held, umin(x, C - s) + s, umin(x, u(0xffffffff) - s) + s, ULE(s, C))
rule('the same as a word index', LShR(held, 2), LShR(umin(x, C - s) + s, 2), LShR(umin(x, C) + s, 2), ULE(s, C))
F = Float32(); fx, fy = fpBVToFP(x, F), fpBVToFP(y, F); M = u(0x7fffffff); INF = u(0x7f800000); mx, my = x & M, y & M
flushed = lambda b: Or((b & M) == 0, UGE(b & M, u(0x00800000)))
nan = lambda m: UGT(m, INF)
rule('cube: larger axis', And(UGE(mx, my), Not(Or(nan(mx), nan(my)))), fpGEQ(fpAbs(fx), fpAbs(fy)), fpGT(fpAbs(fx), fpAbs(fy)), flushed(x), flushed(y))
rule('cube: axis below zero', And((x & u(1 << 31)) != 0, mx != 0, Not(nan(mx))), fpLT(fx, FPVal(0, F)), fpLEQ(fx, FPVal(0, F)), flushed(x))
# min and max of the card: a NaN gives the other operand, -0 is below +0
key = lambda b: If(b & u(1 << 31) != 0, ~b, b | u(1 << 31)); lt = lambda a, b: ULT(key(a), key(b))
fmin = lambda a, b: If(nan(a & M), b, If(nan(b & M), a, If(lt(a, b), a, b))); fmax = lambda a, b: If(nan(a & M), b, If(nan(b & M), a, If(lt(a, b), b, a)))
ordered = And(Not(nan(y & M)), Not(nan(z & M)), Not(lt(z, y))); med = fmax(fmin(x, y), fmin(fmax(x, y), z))
rule('median with ordered limits: min(max(x,lo),hi)', med, fmin(fmax(x, y), z), fmax(fmin(x, z), y), ordered)
q3 = x & 3; swz = lambda p: (x - q3) + (LShR(u(p), q3 * 2) & 3)
rule('quad swap: lane ^ 1', swz(0xb1), x ^ 1, x ^ 2); rule('quad swap: lane ^ 2', swz(0x4e), x ^ 2, x ^ 1); rule('quad: lane | 1', swz(0xf5), x | 1, x ^ 1); rule('quad: lane & ~3', swz(0), x & u(0xfffffffc), x)
rule('row mirror: lane ^ 15', (x - (x & 15)) + (15 - (x & 15)), x ^ 15, x ^ 7); rule('row xmask: lane ^ k, k < 16', (x - (x & 15)) + ((x & 15) ^ y), x ^ y, x | y, ULT(y, 16))
p1, p2, p3 = Bools('p1 p2 p3')
rule('align down', x - (x & 15), x & u(0xfffffff0), x & u(0xfffffff8)); rule('mask before shift', (x & 0xffff) << 16, x << 16, x << 15); rule('high half', (LShR(x, 16) & 0xffff) << 16, x & u(0xffff0000), x & u(0xfffff000)); rule('one to n', And(UGE(x, 1), ULE(x, y)), ULT(x - 1, y), ULT(x, y))
rule('exponent of a half is zero', (LShR(x & 0xffff, 10) & 31) == 0, (x & 0x7c00) == 0, (x & 0x7800) == 0); rule('and of ands', And(And(p1, p2), And(p1, p3)), And(p1, p2, p3), And(p1, p2)); rule('or of ands', Or(And(p1, p2), And(p1, p3)), And(p1, Or(p2, p3)), And(p1, p2))
for name, a, b, wrong, given in R:
    out = []
    for f in (b, wrong):
        q = Solver(); q.set('timeout', 300000); q.add(*given); q.add(a != f); t = time.time(); out.append((q.check(), time.time() - t, q))
    ok = out[0][0] == unsat and out[1][0] == sat
    print('%-9s %-58s %s in %.1f s; planted fault %s' % ('PROVEN' if ok else 'NOT', name, out[0][0], out[0][1], 'found' if out[1][0] == sat else out[1][0]), '' if out[0][0] == unsat else out[0][2].model() if out[0][0] == sat else '')
