"""perrule.py: estimated ms each rule holds: sites of fires.json x instructions saved on isolated forms (forms.txt) / instructions of the program"""
import json, os, collections; from sassread import count
R = '/opt/vesuvite-lab/parity-4090/rule-finder/'; W = json.load(open(R + 'weights.json')); F = json.load(open(R + 'fires.json')); SAVE = {'f2u': 4, 'f2s': 6, 'med3': 2, 'half': 9, 'cube larger': 4, 'cube below': 4, 'cube major': 11, 'norm': 1, 'quad': 6.6, 'row': 2.5}
h_ = collections.Counter(); T = 0
for h, n in F.items():
    p = R + f'sass/{h}.sass'
    if not os.path.exists(p): continue
    k = count(p)[0]; T += W[h][1]
    for r, c in n.items():
        s = next((v for q, v in SAVE.items() if r.startswith(q)), 0)
        if 'seen' in r and 'unseen' not in r or 'do not fit' in r: s = 0
        h_[r] += W[h][1] * min(1, c * s / k)
print('%.2f ms of programs' % T)
for r, v in h_.most_common(): print('%-50s %.3f ms' % (r[:50], v * 26.94 / T))
