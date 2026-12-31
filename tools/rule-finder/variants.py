"""variants.py <dir> <program>...: from <dir>/<program>.today.spv one module with all rules (all), one for each rule that fires, and addr apart, because it changes an address. Prints the sites; for measuring only"""
import sys, collections; from apply import *; import ruleset as rs, sitefacts
from rules import unpack, bor, bits, o
GROUP = {'f2u': 'toint', 'f2s': 'toint', 'med3': 'med3', 'norm': 'norm', 'cube below zero': 'cube', 'cube larger axis': 'cube', 'cube major': 'cube', 'half to float': 'half', 'quad lane': 'lane', 'row mirror': 'lane', 'row xmask': 'lane', 'addr const': 'addr', 'addr offset': 'addr'}
def make(path, only, closed=False):
    """closed: only what holds on every driver, so no conversion of open range and no half made from a float"""
    m = Mod(path); f = sitefacts.Facts(m); main = next(l[2][1] for l in m.lines if l[1] == 'OpEntryPoint'); inside = {}; cur = None
    for l in m.lines:
        if l[1] == 'OpFunction': cur = l[0]
        if l[0]: inside[l[0]] = cur
    skipped = collections.Counter()
    def place(name, root, env):
        if not f.allows(name, env, {c[1:]: m.val[x] for c, x in env.items() if c[0] == '#'}): skipped[name + ': site not proven'] += 1; return False
        if closed and name in ('f2u', 'f2s') and not (sitefacts.fits_u32 if name == 'f2u' else sitefacts.fits_s32)(f.r.of(env['v'])): skipped[name + ': range open'] += 1; return False
        if closed and name == 'half to float' and f.from_float(env['n']): skipped['half: from a float'] += 1; return False
        if name == 'half to float':
            if not f.payload_unseen(root[0]): skipped['half: payload seen'] += 1; return False
            n = var('n', 'u')
            if not f.from_float(env['n']): return unpack(n)
            if inside[root[0]] != main: skipped['half: in a helper'] += 1; return False
            env['z'] = m.zero(); return unpack(bor(n, var('z')))
        if name == 'cube major' and not f.payload_unseen(root[0]): skipped['cube major: payload seen'] += 1; return False
        return True
    n = m.run({k: v[:3] if v[1] is not None else (v[0], v[0], v[2]) for k, v in rs.S.items() if GROUP[k] in only}, place); return m, n, dict(skipped)
if __name__ == '__main__':
    d = sys.argv[1].rstrip('/') + '/'; every = sorted(set(GROUP.values()) - {'addr'})
    for h in sys.argv[2:]:
        t = d + h + '.today.spv'; m, n, k = make(t, every); print(h, 'all', n, 'left out', k); m.write(d + h + '.all.spv'); hit = {GROUP[r] for r in n}
        for g_ in (sorted(hit) if len(hit) > 1 else []) + ['addr']:
            m, n, k = make(t, [g_])
            if n: m.write(d + f'{h}.{g_}.spv'); print('   ', g_, n)
