"""fires.py <first> <last> [threads]: how often each rule of ruleset.py fires in our modules, split by what its place proves, by card time -> out/fires.txt, fires.json {program: {rule: sites}}"""
import sys, json, os, collections; from multiprocessing import Pool
R = '/opt/vesuvite-lab/parity-4090/rule-finder/'; W = json.load(open(R + 'weights.json'))
def one(h):
    import apply, ruleset, sitefacts, traceback
    try:
        m = apply.Mod(R + f'spv/{h}.spv'); f = sitefacts.Facts(m); n = collections.Counter(); by = collections.defaultdict(list)
        for k, (pat, *_) in ruleset.S.items(): by[pat.op].append((k, pat, _[1]))
        for l in m.lines:
            if not l[0] or l[1] in ('OpPhi', 'OpLabel', 'OpFunction') or not l[2]: continue
            for k, pat, guard in by.get(l[1] if l[1] != 'OpExtInst' else l[2][2], ()):
                env = {}
                if m.types.get(l[2][0], '?') not in {'u': 'usf', 's': 'usf', 'f': 'usf'}.get(pat.t, pat.t) or not m.match(pat, l[0], env): continue
                if guard and not guard({c[1:]: m.val[v] for c, v in env.items() if c[0] == '#'}): n[k + ', constants do not fit'] += 1; break
                if not f.allows(k, env, {c[1:]: m.val[v] for c, v in env.items() if c[0] == '#'}): n[k + ', NOT ALLOWED at the site'] += 1; break
                if k == 'f2u': k += ', in range' if sitefacts.fits_u32(f.r.of(env['v'])) else ', range open'
                if k == 'f2s': k += ', in range' if sitefacts.fits_s32(f.r.of(env['v'])) else ', range open'
                if k == 'half to float': k += (', from a float' if f.from_float(env['n']) else ', from memory') + (', payload unseen' if f.payload_unseen(l[0]) else ', payload seen')
                if k == 'cube major': k += ', payload unseen' if f.payload_unseen(l[0]) else ', payload seen'
                n[k] += 1; break
        return h, dict(n)
    except Exception: return h, {'error ' + traceback.format_exc()[-160:]: 1}
if __name__ == '__main__':
    H = [h for h in list(W)[int(sys.argv[1]):int(sys.argv[2])] if os.path.exists(R + f'spv/{h}.spv')]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 1) as p: out = dict(p.imap_unordered(one, H, 2))
    json.dump(out, open(R + 'fires.json', 'w')); T = sum(W[h][1] for h in out); print(f'{len(out)} programs, {T:.2f} ms'); s, pr, ms = collections.Counter(), collections.Counter(), collections.Counter()
    for h, n in out.items():
        for r, c in n.items(): s[r] += c; pr[r] += 1; ms[r] += W[h][1]
    for r, c in sorted(ms.items()): print(f'{r:52s} sites {s[r]:6d}  programs {pr[r]:4d}  of {c:5.2f} ms')
