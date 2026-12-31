#!/usr/bin/env python3
"""frame.py <dir>/momentN [--json out.json] [--top 25]: what the card did over the traced frames, from momentN-stalls and momentN-caches.ngfx-gputrace."""
import argparse, bisect, collections, json, os, re
from mcp import Mcp

SLOTS = 48
UNITS = {'SM issue': 'SM Issue Stage Throughput', 'SM any pipe': 'SM Throughput', 'L1/TEX': 'L1TEX Throughput', 'L2': 'L2 Throughput', 'VRAM': 'VRAM Throughput', 'PCIe': 'PCIe Throughput', 'RT cores': 'RTCORE Throughput',
         'front end': 'Front End Throughput', 'geometry (PD)': 'PD Throughput', 'geometry (VAF)': 'VAF Throughput', 'geometry (PES)': 'PES+VPC Throughput', 'RASTER': 'RASTER Throughput',
         'PROP': 'PROP Throughput', 'ZROP': 'ZROP Throughput', 'CROP': 'CROP Throughput'}
STALLS = {'issuing': ('Selected',), 'ready but SM busy': ('Not Selected', 'Math Pipe Throttle', 'Dispatch Stall'), 'buffer or texture': ('Long Scoreboard', 'Tex Throttle', 'LG Throttle'),
          'constant cache miss': ('IMC Miss',), 'shared memory, slow math': ('Short Scoreboard', 'MIO Throttle'), 'barriers/other lanes': ('Barrier', 'Membar', 'Sleeping'),
          'earlier arithmetic': ('Wait',), 'instruction fetch': ('No Instructions',), 'ray tracing': ('Long Scoreboard (RTCore)', 'MIO Throttle (RTCore)'), 'other': ('Branch Resolving', 'Misc', 'Drain')}
WARPS = {'compute': 'CS SM Warp Occupancy', 'pixel': 'Pixel Warps', 'vertex/mesh': 'Vertex/Tess/Geometry Warps'}

READING = (('stalls', 15), ('caches', 50))  # counters read from each trace
SECONDS_PER_NS = 1.03e-4 / 6800  # for one counter, on the loaded machine

def seconds(m, base):
    """About how long the report of one moment takes."""
    total = 0.0
    for name, counters in READING:
        r = m.call('gpu_trace.open_trace', {'path': f'{base}-{name}.ngfx-gputrace'})
        if 'trace_id' not in r: raise SystemExit(f'cannot open {base}-{name}: {r}')
        total += counters * SECONDS_PER_NS * r['trace_info']['trace_time_range']['duration_ns'] + 5; m.call('gpu_trace.close_trace', {'trace_id': r['trace_id']})
    return total

class Trace:
    def __init__(s, m, path):
        s.m, s.path = m, path; r = m.call('gpu_trace.open_trace', {'path': path})
        if 'trace_id' not in r: raise SystemExit(f'cannot open {path}: {r}')
        s.id = r['trace_id']; s.ns = r['trace_info']['trace_time_range']['duration_ns']
        s.cat = {x['name']: x for x in s.all('get_metric_catalog', query='metrics')}; s.memo = {}
        t = s.all('get_metric_data', query='sample_timings'); s.start = [x['time_range']['start_ns'] for x in t]; s.end = [x['time_range']['end_ns'] for x in t]
        s.frames = [(x['time_range']['start_ns'], x['time_range']['end_ns']) for x in s.all('get_timeline_structure', query='frames')]
        s.notes = [r['text'] for q in ('notifications', 'warnings') for r in s.all('get_trace_info', query=q)]
        s.actions, s.queues, s.barriers = [], 0, 0
        for d in s.all('get_timeline_structure', query='devices'):
            for q in s.all('get_timeline_structure', query='queues', device_index=d['device_index']) if d['queue_count'] else ():
                s.queues += 1; k = dict(device_index=d['device_index'], queue_index=q['queue_index'], query='queue_ranges'); s.barriers += q['barrier_count']
                pipes = sorted((x['time_range']['start_ns'], x['time_range']['end_ns'], x['name'].split(' |')[0]) for x in s.all('get_timeline_events', kind='pipelines', **k)); starts = [p[0] for p in pipes]
                for a in s.all('get_timeline_events', kind='actions', **k):
                    t0, t1 = a['time_range']['start_ns'], a['time_range']['end_ns']; i = bisect.bisect_right(starts, t0) - 1
                    name = pipes[i][2] if a['type'] in ('draw', 'dispatch') and i >= 0 and pipes[i][1] > t0 else '-'
                    s.actions.append((t0, t1, a['type'], name, a['name'].split(' (')[0], a['batch_count']))
        s.actions.sort()
    def q(s, tool, **k):
        r = s.m.call('gpu_trace.' + tool, dict(k, trace_id=s.id))
        if 'error' in r or 'error_code' in r: raise SystemExit(f'{s.path}: {tool} {k}: {r}')
        return r
    def all(s, tool, **k):
        out = []
        while True:
            r = s.q(tool, limit=10000, offset=len(out), **k); out += r['records']
            if not r['records'] or len(out) >= r['total']: return out
    def series(s, name, sub):
        if name not in s.cat: return None
        if (name, sub) not in s.memo:
            i = next((x['sub_metric_index'] for x in s.cat[name]['sub_metrics'] if x['name'] == sub), None)
            v = None if i is None else [0.0] * len(s.start)
            for x in s.all('get_metric_data', query='samples', metric_index=s.cat[name]['metric_index'], sub_metric_index=i) if v is not None else ():
                v[x['sample_index']] = x['value'] or 0.0
            s.memo[name, sub] = v
        return s.memo[name, sub]
    def weights(s, spans):
        w = collections.Counter()
        for t0, t1 in spans:
            i = max(0, bisect.bisect_right(s.start, t0) - 1)
            while i < len(s.start) and s.start[i] < t1:
                w[i] += max(0, min(t1, s.end[i]) - max(t0, s.start[i])); i += 1
        return w
    def mean(s, name, sub, w):
        v = s.series(name, sub); n = sum(w.values()); return None if v is None or not n else sum(v[i] * x for i, x in w.items()) / n
    def ratio(s, name, traffic, w):
        t = s.series(traffic, 'Throughput %'); return None if t is None else s.mean(name, 'Ratio %', {i: x * t[i] for i, x in w.items() if t[i] > 0})
    def total(s, name, sub, w):
        v = s.series(name, sub); return None if v is None else sum(v[i] * x / max(1, s.end[i] - s.start[i]) for i, x in w.items())

def union(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out

def measure(st, ca, ws, wc):
    """Every counter over sample weights ws of the stalls trace and wc of the caches trace; None = the trace has no such counter."""
    r = {'warps': {k: ca.mean(n, 'Avg Warps', wc) for k, n in WARPS.items()}}; used = sum(v or 0 for v in r['warps'].values()); free = ca.mean('Unallocated Warps in Active SMs', 'Avg Warps', wc)
    r['slots_used_pct'] = 100 * used / SLOTS; r['sm_idle_pct'] = None if free is None else max(0.0, 100 - 100 * (used + free) / SLOTS)
    r['units_pct'] = {k: ca.mean(n, 'Throughput %', wc) for k, n in UNITS.items()}
    raw = {k: sum(st.mean('Stalled on ' + n, 'Avg Warps', ws) or 0 for n in names) for k, names in STALLS.items()}; t = sum(raw.values()); r['stalls_pct'] = {k: 100 * v / t if t else None for k, v in raw.items()}
    r['registers_pct'] = {k: ca.mean(f'{k} Register Allocation', 'Occupancy %', wc) for k in ('CS', '3D')}; r['launch_blocked_by_registers_pct'] = {k: st.mean(f"{k} Warp Can't Launch - Register Limited", 'Stalled %', ws) for k in ('CS', 'PS')}
    r['l1_hit_pct'] = ca.ratio('L1TEX Hit-Rate', 'L1TEX Throughput', wc); r['l2_hit_pct'] = ca.ratio('L2 Hit-Rate for L1TEX', 'L2 Total from L1TEX', wc); r['l2_hit_all_pct'] = ca.ratio('L2 Sector Hit-Rate', 'L2 Throughput', wc)
    r['vram_read_pct'] = ca.mean('VRAM Read Bandwidth', 'Throughput %', wc); r['vram_write_pct'] = ca.mean('VRAM Write Bandwidth', 'Throughput %', wc)
    r['pcie_rx_bytes'] = ca.total('PCIe RX Bandwidth', 'Bytes', wc); r['pcie_tx_bytes'] = ca.total('PCIe TX Bandwidth', 'Bytes', wc)
    z = [ca.total(n, 'Pixels', wc) for n in ('ZCULL Input Pixels', 'ZCULL Output Pixels')]; r['zcull_in_pixels'] = z[0]; r['zcull_culled_pct'] = 100 * (1 - z[1] / z[0]) if z[0] and z[1] is not None else None
    r['wait_for_idle_pct'] = ca.mean('Sync Wait For Idle', 'Stalled %', wc); r['go_idle'] = ca.total('Sync Go Idle', 'Commands', wc); r['pixel_to_compute_switches'] = ca.total('Sync Subchannel Switch', 'Commands', wc); r['gpc_mhz'] = ca.mean('GPC Frequency', 'MHz', wc)
    return r

def timeline(t, w):
    """Share of time by what the card was doing in each sample; the first matching line wins."""
    s = lambda n, sub='Throughput %': t.series(n, sub) or [0.0] * len(t.start); warps = [sum(x) for x in zip(*(s(n, 'Avg Warps') for n in WARPS.values()))]
    issue, gr = s(UNITS['SM issue']), s('GR Engine Active'); fixed = {k: s(UNITS[k]) for k in ('VRAM', 'L2', 'PCIe', 'RT cores', 'geometry (PD)', 'geometry (VAF)', 'geometry (PES)', 'RASTER', 'PROP', 'ZROP', 'CROP')}
    copy = [max(x) for x in zip(*(s(n) for n in t.cat if 'Copy Engine' in n and 'Active' in n))] or [0] * len(t.start); out = collections.Counter()
    for i, x in w.items():
        top = max(fixed, key=lambda k: fixed[k][i])
        if gr[i] < 10 and warps[i] < .1: c = 'copy only' if copy[i] > 10 else 'graphics engine idle'
        elif fixed[top][i] >= 80: c = f'limited by {top}'
        elif issue[i] >= 80: c = 'shader cores busy'
        elif warps[i] < .1: c = 'engine active, no shader resident'
        elif warps[i] < 4: c = 'under 4 warps per SM (starved)'
        elif warps[i] < 16: c = '4-16 warps per SM'
        else: c = 'over 16 warps per SM, waiting'
        out[c] += x
    n = sum(out.values()); return {k: 100 * v / n for k, v in out.most_common()} if n else {}

def groups(t):
    g = collections.defaultdict(list)
    for a in t.actions: g[(a[2], a[3] if a[3] != '-' else a[4])].append(a)
    return g

def analyse(st, ca):
    nf = len(ca.frames) or 1; whole = lambda t: t.weights([(t.frames[0][0], t.frames[-1][1])] if t.frames else [(0, t.ns)]); ws, wc = whole(st), whole(ca)
    busy = union((a[0], a[1]) for a in ca.actions); span = sum(wc.values()); gaps = sorted(((b[0] - a[1]) for a, b in zip(busy, busy[1:])), reverse=True)
    r = {'schema': 1, 'traces': [st.path, ca.path], 'notes': [st.notes, ca.notes], 'frames': nf, 'frame_ms': [(b - a) / 1e6 for a, b in ca.frames], 'frame_ms_stalls_trace': [(b - a) / 1e6 for a, b in st.frames], 'sample_us': span / max(1, len(wc)) / 1e3,
         'actions': dict(collections.Counter(a[2] for a in ca.actions)), 'barriers': ca.barriers, 'no_action_pct': 100 * (1 - sum(b - a for a, b in busy) / span) if span else None, 'longest_gaps_us': [x / 1e3 for x in gaps[:10]], 'frame': measure(st, ca, ws, wc), 'time_by_state_pct': timeline(ca, wc), 'groups': []}
    gs = groups(st)
    for (kind, name), acts in sorted(groups(ca).items(), key=lambda x: -sum(a[1] - a[0] for a in x[1])):
        spans = union((a[0], a[1]) for a in acts); ns = sum(b - a for a, b in spans); other = [(a[0], a[1]) for a in gs.get((kind, name), ())]
        r['groups'].append({'kind': kind, 'name': name, 'calls_per_frame': len(acts) / nf, 'ms_per_frame': ns / nf / 1e6, 'mean_us': ns / len(spans) / 1e3, 'shares_samples': ns / len(spans) < r['sample_us'] * 2e3, 'in_stalls_trace': bool(other), **measure(st, ca, ca_or_none(st, other), ca.weights(spans))})
    return r

def ca_or_none(t, spans): return t.weights(union(spans)) if spans else collections.Counter()

def title_names(path=os.environ.get('NS_NAMES', '/opt/vesuvite-lab/parity-4090/corpus/names.json')):
    if os.path.exists(path): return json.load(open(path))
    print(f'NOTE: no shader names, {path} is missing'); return {}

def show(r, top):
    known = title_names(); titled = lambda n: ' + '.join(known[h] for h in re.findall(r'\b[0-9a-f]{16}\b', n) if h in known)
    f = lambda v, d=0, u='': '-' if v is None else f'{v:.{d}f}{u}'; F = r['frame']; mb = lambda v: '-' if v is None else f'{v / 1e6 / r["frames"]:.1f} MB'
    print(f"{r['frames']} frame(s): {', '.join(f(x, 1) for x in r['frame_ms'])} ms in the caches trace, {', '.join(f(x, 1) for x in r['frame_ms_stalls_trace'])} ms in the stalls trace; {r['actions']}, {r['barriers']} barriers; one sample is {r['sample_us']:.1f} us; {f(F['gpc_mhz'])} MHz")
    for notes in r['notes']:
        for n in notes:
            if not n.startswith(('Sample duration', 'Starting GPU Trace')): print('  NOTE:', n)
    t = r['time_by_state_pct']; empty = sum(t.get(k, 0) for k in ('graphics engine idle', 'engine active, no shader resident', 'copy only')); w = F['stalls_pct']
    print('\nLOOK HERE FIRST')
    print(f"  1. No shader on the card:      {empty:5.1f}% of the time (idle, waiting between passes, or only copying)")
    print(f"  2. Card nearly empty:          {t.get('under 4 warps per SM (starved)', 0):5.1f}% of the time (under 4 of 48 warps per SM)")
    print(f"  3. A resident warp, on average: runs {f(w['issuing'])}%, waits for memory {f((w['buffer or texture'] or 0) + (w['constant cache miss'] or 0) if w['issuing'] is not None else None)}%, for earlier arithmetic {f(w['earlier arithmetic'])}%, for barriers {f(w['barriers/other lanes'])}%, for its turn {f(w['ready but SM busy'])}%")
    print('\nWhere the time goes (share of time, one state per sample)'); [print(f'  {v:5.1f}%  {k}') for k, v in r['time_by_state_pct'].items() if v >= .05]
    print(f"  no draw, dispatch or copy running: {f(r['no_action_pct'], 1, '%')}; longest gaps {', '.join(f(x) for x in r['longest_gaps_us'][:5]) or 'none'} us; waiting for idle {f(F['wait_for_idle_pct'], 1, '%')}, {f(F['go_idle'])} go-idles, {f(F['pixel_to_compute_switches'])} graphics/compute switches in all")
    print('\nWhole frame'); w = F['warps']
    print(f"  warp slots used {F['slots_used_pct']:.0f}% of 48 ({', '.join(f'{k} {f(v, 1)}' for k, v in w.items())}); SM idle {f(F['sm_idle_pct'], 0, '%')}; registers {', '.join(f'{k} {f(v, 0, chr(37))}' for k, v in F['registers_pct'].items())}; launch blocked by registers {', '.join(f'{k} {f(v, 0, chr(37))}' for k, v in F['launch_blocked_by_registers_pct'].items())}")
    print('  unit use, % of peak: ' + ', '.join(f'{k} {f(v)}' for k, v in F['units_pct'].items())); print('  warps are: ' + ', '.join(f'{k} {f(v)}%' for k, v in F['stalls_pct'].items()))
    print(f"  L1 hit {f(F['l1_hit_pct'])}%, L2 hit {f(F['l2_hit_pct'])}% for shaders, {f(F['l2_hit_all_pct'])}% for all; VRAM read {f(F['vram_read_pct'], 1)}% and write {f(F['vram_write_pct'], 1)}% of peak; PCIe in {mb(F['pcie_rx_bytes'])} and out {mb(F['pcie_tx_bytes'])} per frame (out includes the profiler's own data); zcull removes {f(F['zcull_culled_pct'])}%")
    print(f"\nBy pipeline, longest first (times overlap; ~ = shorter than two samples, so counters include neighbours)\n  {'ms/f':>6} {'calls':>6} {'us':>7} {'slots':>5} {'idle':>4} {'issue':>5} | {'run':>3} {'mem':>3} {'barr':>4} {'arith':>5} {'fetch':>5} | {'L1':>3} {'L2':>3} {'VRAM':>4} | top fixed unit | pipeline")
    for g in r['groups'][:top]:
        s, u = g['stalls_pct'], {k: v or 0 for k, v in g['units_pct'].items() if k in ('RASTER', 'PROP', 'ZROP', 'CROP', 'geometry (PD)', 'geometry (VAF)', 'geometry (PES)', 'RT cores')}; k = max(u, key=u.get)
        print(f"  {g['ms_per_frame']:6.3f} {g['calls_per_frame']:6.1f} {g['mean_us']:7.1f}{'~' if g['shares_samples'] else ' '}{f(g['slots_used_pct']):>4}% {f(g['sm_idle_pct']):>3}% {f(g['units_pct']['SM issue']):>4}% | {f(s['issuing']):>3} {f(s['buffer or texture']):>3} {f(s['barriers/other lanes']):>4} {f(s['earlier arithmetic']):>5} {f(s['instruction fetch']):>5} | {f(g['l1_hit_pct']):>3} {f(g['l2_hit_pct']):>3} {f(g['vram_read_pct']):>4} | {k + ' ' + f(u[k]) + '%' if u[k] >= 1 else '-':14} | {g['kind']} {g['name']} {titled(g['name'])}")
    game = [g for g in r['groups'] if g['kind'] in ('draw', 'dispatch')]; bare = sum(g['name'].startswith('0x') for g in game)
    if bare: print(f"\n{bare} of {len(game)} pipelines have no name and show their handle: the layer's own ones, or all of them if the build ignores VSV_NAMES.")

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('moment', nargs='+'); p.add_argument('--json'); p.add_argument('--estimate', action='store_true', help='only print how many seconds the reports will take'); p.add_argument('--top', type=int, default=25); a = p.parse_args(); m = Mcp()
    if a.estimate: print(round(sum(seconds(m, os.path.abspath(x)) for x in a.moment))); m.close(); raise SystemExit
    if len(a.moment) != 1: p.error('one moment at a time')
    base = os.path.abspath(a.moment[0])
    r = analyse(Trace(m, base + '-stalls.ngfx-gputrace'), Trace(m, base + '-caches.ngfx-gputrace')); m.close(); show(r, a.top)
    json.dump(r, open(a.json or base + '.json', 'w'), indent=1)
