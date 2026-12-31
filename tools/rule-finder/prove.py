"""prove.py <tag> [rule...]: every candidate of every rule against today's form for all 2^32 inputs on the card, one module, one exclusive turn; results in out/prove-<tag>.txt.
Two rows for floats: bit for bit, and with any two NaNs taken as equal"""
import sys, subprocess, os; from rules import *
R = '/opt/vesuvite-lab/parity-4090/'; O = R + 'rule-finder/'; tag = sys.argv[1]; pairs = []; names = []
PICK = [n for n in RULES if not sys.argv[2:] or any(n == a or a.endswith('*') and n.startswith(a[:-1]) for a in sys.argv[2:])]
for name in PICK:
    inp, today, cand, _ = RULES[name]
    for c, form in cand.items():
        for loose in ((False, True) if today.t in 'fh' else (False,)): pairs.append((today, form, inp, loose)); names.append((name, c, "any NaN" if loose else 'bits', today.size(), form.size()))
p = O + f't/prove-{tag}.spv'; prove(p, pairs); print(len(pairs), 'comparisons', os.path.getsize(p), 'bytes')
if os.environ.get('DRY'): sys.exit()
guard = lambda: subprocess.run([R + 'slow/guard.sh']).returncode
while (g_ := guard()):
    if g_ != 5: sys.exit(f'the guard says stop: {g_}')
    __import__('time').sleep(5)  # 5: the game is running
env = dict(os.environ, VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json', __GL_SHADER_DISK_CACHE='0'); env.pop('DISPLAY', 0); env.pop('WAYLAND_DISPLAY', 0)
while (r := subprocess.run([R + 'gpu-turn.sh', 'time', 'timeout', '100', O + 'bin/cardrun', '32768', '128', '1', p], capture_output=True, text=True, env=env)).returncode == 75: __import__('time').sleep(5)
print(r.stderr.strip()[-400:])
if r.returncode or guard(): sys.exit(f'rc {r.returncode}, guard {guard()}')
a = r.stdout.split('\n')[0].split('\t'); w = [int(v, 16) for v in a[3:]] + [0] * (32 * len(pairs) + 32); out = [f'{sum(1 << 32 for _ in pairs):.3g} cases, card {float(a[1]):.0f} ms']
for j, n in enumerate(names):
    c = w[32 * j]; out.append(f'{n[0]:12s} {n[1]:28s} {n[2]:8s} {n[3]:3d} -> {n[4]:2d} operations  differs in {c:11d} of 2^32' + (''.join(' %08x:%08x/%08x' % tuple(w[32 * j + 1 + 3 * k:32 * j + 4 + 3 * k]) for k in range(min(c, 5))) if c else '   PROVEN'))
open(O + f'out/prove-{tag}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
