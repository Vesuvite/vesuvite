"""persite.py: instructions each rule saves a site in whole programs, by a least-squares fit over all programs with today / all rules / closed rules, never negative; then the ms each rule holds"""
import json, numpy as np
R = '/opt/vesuvite-lab/parity-4090/rule-finder/'; W = json.load(open(R + 'weights.json')); N = ['f2u', 'f2s', 'half to float', 'med3', 'cube', 'norm', 'quad lane', 'row mirror']; rows = []; F = json.load(open(R + 'fires.json'))
for f, k in (('whole.jsonl', 'all'), ('wholeclosed.jsonl', 'closed')):
    for l in open(R + 'out/' + f):
        r = json.loads(l)
        if k in r: n = r['n_' + k]; rows.append(([n.get('cube major', 0) if q == 'cube' else n.get(q, 0) for q in N], r['today'][0] - r[k][0], r['today'][0]))
A = np.array([r[0] for r in rows], float); y = np.array([r[1] for r in rows], float); w = 1 / np.sqrt(np.array([r[2] for r in rows], float)); A_, y_ = A * w[:, None], y * w
def nnls(A, y):
    on = list(range(A.shape[1]))
    while True:
        c, *_ = np.linalg.lstsq(A[:, on], y, rcond=None)
        if (c >= 0).all() or len(on) == 1: out = np.zeros(A.shape[1]); out[on] = np.maximum(c, 0); return out
        on.pop(int(np.argmin(c)))
c = nnls(A_, y_); rng = np.random.default_rng(1); B = np.array([nnls(A_[i], y_[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(300))]); print(len(rows), 'differences, explained', round(1 - ((A_ @ c - y_) ** 2).sum() / ((y_ - 0) ** 2).sum(), 3))
S = {json.loads(l)['h']: json.loads(l)['today'][0] for l in open(R + 'out/whole.jsonl')}; T = sum(W[h][1] for h in S)
for j, q in enumerate(N):
    def held(pick): return sum(W[h][1] * c[j] * sum(v for r, v in F[h].items() if r.startswith('cube major' if q == 'cube' else q) and 'payload seen' not in r and pick(r)) / S[h] for h in S if h in F) * 26.94 / T
    print('%-14s saves %5.1f a site (%.1f to %.1f)   held %.3f ms%s' % (q, c[j], *np.percentile(B[:, j], [5, 95]), held(lambda r: True), '   in range %.3f, open %.3f' % (held(lambda r: 'in range' in r), held(lambda r: 'open' in r)) if q in ('f2u', 'f2s') else ''))
