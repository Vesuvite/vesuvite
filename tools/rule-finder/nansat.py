"""nansat.py <threads>: sites where the driver's saturate changes a NaN: max(min(x,1),0) gives 1 for a NaN on the console and 0 here. Counted where x may be a NaN by ranges.py"""
import sys, json, os, collections; from multiprocessing import Pool; from rules import *
R = '/opt/vesuvite-lab/parity-4090/rule-finder/'; W = json.load(open(R + 'weights.json')); v = var('v', 'f'); P = {'max(min(x,1),0)': nmax(nmin(v, F1), F0), 'min(max(min(x,1),0),1)': nmin(nmax(nmin(v, F1), F0), F1)}
def one(h):
    import apply, sitefacts; m = apply.Mod(R + f'spv/{h}.spv'); f = sitefacts.Facts(m); c = collections.Counter()
    for l in m.lines:
        if l[1] != 'OpExtInst' or m.types.get(l[2][0]) != 'f': continue
        for k, p in P.items():
            e = {}
            if p.op == l[2][2] and m.match(p, l[0], e): r = f.r.of(e['v']); c[k + (', x may be NaN' if r[2] else ', x is never NaN')] += 1
    return h, c
if __name__ == '__main__':
    n, pr, ms = collections.Counter(), collections.Counter(), collections.Counter()
    with Pool(int(sys.argv[1])) as p:
        for h, c in p.imap_unordered(one, [h for h in W if os.path.exists(R + f'spv/{h}.spv')], 8):
            for k, q in c.items(): n[k] += q; pr[k] += 1; ms[k] += W[h][1]
    for k in sorted(n): print('%-44s sites %5d programs %4d of %.2f ms' % (k, n[k], pr[k], ms[k]))
