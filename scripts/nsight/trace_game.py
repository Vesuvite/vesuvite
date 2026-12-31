#!/usr/bin/env python3
"""trace_game.py --out DIR --log FILE [--frames N] [--delay S] [--keep] -- PROGRAM ARGS...: start PROGRAM with GPU Trace loaded, trace it when the owner
presses Enter (or after S seconds), twice per moment: stall reasons, then cache and register counters. Runs under trace-game.sh."""
import argparse, os, re, select, shlex, signal, subprocess, sys, threading, time
from mcp import Mcp

NGFX = '/opt/nsight-graphics/latest/host/linux-desktop-nomad-x64/ngfx'
SET = 'Top-Level Triage'
# without its crash reporter: the first switch is for ngfx, the second for the traced program
NO_REPORTER = {'NV_AGORA_FORCE_BREAKPAD': '-1', 'NVIDIA_PROCESS_INJECTION_CRASH_REPORTING': '0'}
PASSES = (('stalls', True), ('caches', False))

def config(a, sampler):
    return {'trigger': {'type': 'manual'}, **({'limit_submits': a.submits} if a.submits else {'limit_frames': a.frames}), 'duration_ms': 1000,
            'architectures': [{'architecture': 'Ada', 'metric_set': SET, 'real_time_shader_profiler': sampler}]}

def watch(path):
    seen = set(os.listdir(path)) if os.path.isdir(path) else set()
    while True:
        time.sleep(5); new = {n for n in (os.listdir(path) if os.path.isdir(path) else ()) if n not in seen and not n.endswith('.lock')}
        if new: print(f'NOTE: the driver uses a new pipeline key ({", ".join(sorted(new))}), so pipelines are being built again. Expect a long first start.', flush=True); return

def failed(r): return not isinstance(r, dict) or 'error' in r or 'error_code' in r

class Session:
    def __init__(s, a):
        s.a, s.m, s.pid = a, None, None
        start = f'{a.out}/start.sh'
        with open(start, 'w') as f: f.write('#!/bin/bash\n' + f'exec {shlex.join(a.cmd)} > {shlex.quote(a.log)} 2>&1\n')
        os.chmod(start, 0o755)
        cmd = [NGFX, '--activity', 'GPU Trace Profiler', '--platform=Linux (x86_64)', '--launch-detached', '--exe', start, '--dir', os.getcwd(), '--output-dir', a.out,
               '--start-after-hotkey', *(('--limit-to-submits', str(a.submits)) if a.submits else ('--limit-to-frames', str(a.frames))), '--max-duration-ms', '1000', '--architecture', 'Ada', '--metric-set-name', SET, '--real-time-shader-profiler', '--set-gpu-clocks', 'unaltered', '--collect-screenshot', '0', '--no-timeout']
        if not a.shaders: cmd += ['--disable-collect-shader-pipelines', '--disable-collect-external-shader-debug-info']
        with open(f'{a.out}/ngfx.log', 'w') as log: r = subprocess.run(cmd, stdout=log, stderr=log, env=dict(os.environ, QT_QPA_PLATFORM='offscreen', **NO_REPORTER), timeout=120)
        m = re.search(r'\(pid: (\d+)\)', open(f'{a.out}/ngfx.log').read())
        if not m: raise SystemExit(f'Nsight could not start the program (exit {r.returncode}); see {a.out}/ngfx.log')
        s.pid = int(m.group(1)); s.m = Mcp(); print(f'Nsight started process {s.pid}. Its output goes to {a.log}', flush=True)
    def alive(s):
        try: return open(f'/proc/{s.pid}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z'
        except OSError: return False
    def target(s):
        c = s.m.call('gpu_trace.list_attach_candidates', {}).get('candidates', [])
        c = [x for x in c if x['is_attachable'] and x['is_interesting']] or [x for x in c if x['is_attachable']]
        return next((x['process_id'] for x in c if x['process_id'] == s.pid), c[0]['process_id'] if len(c) == 1 else None)
    def moment(s, n):
        got = []
        for name, sampler in PASSES:
            pid = s.target()
            if pid is None: print('  Nsight sees no program to attach to (no Vulkan device yet?). Nothing was traced.', flush=True); return got
            r = s.m.call('gpu_trace.attach_session', {'process_id': pid, 'trace_configuration': config(s.a, sampler), 'output_dir': s.a.out})
            if failed(r): print(f'  {name}: attach failed: {r}', flush=True); return got
            for w in r.get('warnings', []): print(f'  WARNING {name}: {w}', flush=True)
            if r['trace_configuration'].get('real_time_shader_profiler') != sampler:
                print(f'  {name}: Nsight kept the other counter set, so this pass is skipped', flush=True); s.m.call('gpu_trace.detach_session', {}); continue
            t = time.time(); r = s.m.call('gpu_trace.collect_trace', {'output_dir': s.a.out, 'output_file': f'moment{n}-{name}', 'timeout_ms': 240000}, 300)
            d = s.m.call('gpu_trace.detach_session', {})
            if failed(r): print(f'  {name}: collection failed: {r}', flush=True); return got
            path = f'{s.a.out}/moment{n}-{name}.ngfx-gputrace'; got.append(path)
            print(f"  {name}: {os.path.getsize(path) / 1e6:.0f} MB in {time.time() - t:.0f} s{'' if not failed(d) else f'; detach failed: {d}'}", flush=True)
        return got

def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--log', required=True); p.add_argument('--frames', type=int, default=2)
    p.add_argument('--submits', type=int); p.add_argument('--delay', type=int); p.add_argument('--watch'); p.add_argument('--exempt', help='a word pause-for-game.py looks for, so that it does not stop this program'); p.add_argument('--keep', action='store_true'); p.add_argument('--shaders', action='store_true'); p.add_argument('cmd', nargs=argparse.REMAINDER)
    a = p.parse_args(); a.cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    if a.watch: threading.Thread(target=watch, args=(a.watch,), daemon=True).start()
    s = Session(a); n = 0; got = []
    try:
        if a.delay is not None:
            for left in range(a.delay, 0, -1):
                if not s.alive(): raise SystemExit('The program ended before the trace.')
                if left % 10 == 0 or left <= 5: print(f'Trace in {left} s', flush=True)
                time.sleep(1)
            n = 1; got += s.moment(1)
        else:
            print('\nPlay to the place you want to measure, stand still, then press Enter HERE to trace.\nWhen you are done, type q and Enter HERE. Do not quit from the game\'s own menu: Nsight crashes in a normal exit (finished traces are safe).', flush=True)
            while True:
                if not s.alive(): print('The game has ended.', flush=True); break
                if not select.select([sys.stdin], [], [], 1)[0]: continue
                line = sys.stdin.readline()
                if not line or line.strip() == 'q' or not s.alive(): break
                n += 1; print(f'Moment {n}: the picture freezes for some seconds, twice.', flush=True); got += s.moment(n)
                print('Enter = trace again, q and Enter = finish.', flush=True)
    except KeyboardInterrupt: print('Stopped with Ctrl-C.', flush=True)
    finally:
        if s.alive() and not a.keep:
            print('Closing the program.', flush=True); os.kill(s.pid, signal.SIGTERM)
            for _ in range(100):
                if not s.alive(): break
                time.sleep(.1)
            else: os.kill(s.pid, signal.SIGKILL)
        s.m.close()
    print(f'{len(got)} traces in {a.out}'); sys.exit(0 if got else 8)
if __name__ == '__main__': main()
