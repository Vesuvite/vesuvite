"""wholeclosed.py <first> <last>: as whole.py, with only the rules that need no driver check -> out/wholeclosed.jsonl. whole.py <first> <last>: instructions of whole programs with all proven rules against today's, by the driver, 12 modules a batch; the address rule counted apart -> out/whole.jsonl. Compile only"""
import sys, os, subprocess, json; from sassread import count; import variants
R = '/opt/vesuvite-lab/parity-4090/rule-finder/'; W = json.load(open(R + 'weights.json')); out = R + 'out/wholeclosed.jsonl'; os.makedirs(R + 'whole', exist_ok=True); os.makedirs(R + 'wholesass', exist_ok=True)
have = {json.loads(l)['h'] for l in open(out)} if os.path.exists(out) else set(); H = [h for h in list(W)[int(sys.argv[1]):int(sys.argv[2])] if h not in have and os.path.exists(R + f'spv/{h}.spv') and os.path.exists(R + f'sass/{h}.sass')]; every = sorted(set(variants.GROUP.values()))
for k in range(0, len(H), 6):
    batch = {}
    for h in H[k:k + 6]:
        for tag, only in (('closed', [g for g in every if g != 'addr']),):
            try:
                m, n, left = variants.make(R + f'spv/{h}.spv', only, True)
                if not n or False: continue  # the dumper cannot tell two equal modules apart
                m.write(R + f'whole/{h}.{tag}.spv'); batch[h, tag] = (n, left)
            except (Exception, SystemExit) as e: print(h, tag, repr(e)[:200], flush=True)
    files = [R + f'whole/{h}.{t}.spv' for h, t in batch]
    for t in ('closed',):
        f = [R + f'whole/{h}.{u}.spv' for h, u in batch if u == t]
        if f and subprocess.run([R + 'sass.sh', R + 'wholesass'] + f, capture_output=True, text=True).returncode:
            for x in f:
                p = subprocess.run([R + 'sass.sh', R + 'wholesass', x], capture_output=True, text=True)
                if p.returncode: print('no code', x, p.stdout[-300:], flush=True)
    with open(out, 'a') as o:
        for h in H[k:k + 6]:
            r = {'h': h, 'today': count(R + f'sass/{h}.sass')}
            for t in ('closed',):
                p = R + f'wholesass/{h}.{t}.sass'
                if (h, t) in batch and os.path.exists(p): r[t] = count(p); r['n_' + t] = batch[h, t][0]; r['left'] = batch[h, t][1]
            o.write(json.dumps(r) + '\n')
    for f in files: os.remove(f)
