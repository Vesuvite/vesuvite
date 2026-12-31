"""forms.py [rule...]: the driver's machine code for today's form and every candidate, sixteen instances in a loop: instructions per instance and their names"""
import sys, subprocess, os, re, glob, collections; from rules import *
O = '/opt/vesuvite-lab/parity-4090/rule-finder/'; d = O + 't/forms/'; os.makedirs(d, exist_ok=True); os.makedirs(O + 't/formsass', exist_ok=True)
for q in glob.glob(d + '*') + glob.glob(O + 't/formsass/*'): os.remove(q)
todo = []; file = lambda r: r.replace(' ', '_')
def put(n, e, inp):
    for k in (16, 32): cost(d + f'{n}.{k}.spv', e, inp, 64, k); todo.append(d + f'{n}.{k}.spv')
names = sys.argv[1:] or list(RULES)
for r in names:
    inp, today, cand, _ = RULES[r]; put(file(r) + '~today', today, inp)
    for i, e in enumerate(cand.values()): put(f'{file(r)}~{i}', e, inp)
    probe = [v for v in ('x', 'a', 'lo')]
p = subprocess.run([O + 'sass.sh', O + 't/formsass'] + todo, capture_output=True, text=True); print(p.stdout.strip()[-300:])
def count(q):
    c = collections.Counter()
    for l in open(q):
        m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\w+ )?([A-Z][A-Z0-9_.]*)', l)
        if m and m[2] not in ('NOP',): c[m[2].replace('.FTZ', '')] += 1
    return c
for r in names:
    for i, n in enumerate(['today'] + list(RULES[r][2])):
        try: a, b = (count(O + f't/formsass/{file(r)}~{"today" if i == 0 else i - 1}.{k}.sass') for k in (16, 32))
        except FileNotFoundError: print(r, n, 'no code'); continue
        x = b - a; print('%-14s %-26s %5.1f per instance | %s' % (r, n, (sum(b.values()) - sum(a.values())) / 16, ' '.join(f'{k}:{v / 16:g}' for k, v in x.most_common(12))))
