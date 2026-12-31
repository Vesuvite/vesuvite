#!/usr/bin/env python3
"""breakdown.py <tag> ... [--json out.json]: the fixed per-shader breakdown of runs/<tag>-samples and runs/<tag>-counters."""
import json, os, sys

N = os.environ.get('NS_ROOT', '/opt/vesuvite-lab/parity-4090/nsight')
WARPS_PER_SM = 48
VRAM_PEAK_GBS = 1008.0
COLUMNS = ('issuing', 'buffer/table memory', 'texture', 'shared mem/atomics', 'barriers/other lanes', 'earlier arithmetic', 'instruction fetch', 'ready but SM busy', 'other')
DIRECT = {
    'Selected': 'issuing', 'Immediate Constant Cache Miss': 'buffer/table memory', 'LG Throttle': 'buffer/table memory', 'Texture Throttle': 'texture',
    'MIO Throttle': 'shared mem/atomics', 'Barrier': 'barriers/other lanes', 'Memory Barrier': 'barriers/other lanes', 'Sleeping': 'barriers/other lanes',
    'Wait': 'earlier arithmetic', 'No Instructions': 'instruction fetch', 'Not Selected': 'ready but SM busy', 'Math Pipe Throttle': 'ready but SM busy', 'Dispatch Stall': 'ready but SM busy',
    'Branch Resolving': 'other', 'Miscellaneous': 'other', 'Drain': 'other', 'Long Scoreboard (RTCore)': 'other', 'MIO Throttle (RTCore)': 'other',
}

def producer(key):
    """(scoreboard, column) of a pipe/family/operation triple; the ids were matched to SASS opcode counts, see README.md."""
    pipe, family, op = key.split('/')
    if pipe == '14': return 'Long Scoreboard', 'shared mem/atomics' if op == '2' else 'texture'
    if (pipe, family) == ('9', '19'): return 'Long Scoreboard', 'shared mem/atomics' if op == '2' else 'buffer/table memory'
    if (pipe, family) == ('9', '33'): return 'Short Scoreboard', 'shared mem/atomics'
    if (pipe, family) in (('9', '46'), ('9', '27')): return 'Short Scoreboard', 'barriers/other lanes'
    if (pipe, family) == ('1', '45'): return 'Short Scoreboard', 'buffer/table memory'
    if pipe in ('1', '20') or (pipe, family) == ('9', '35'): return 'Short Scoreboard', 'earlier arithmetic'
    return None, None

def shares(shader):
    out = dict.fromkeys(COLUMNS, 0.0); unknown = {}
    stalls = dict(shader['stalls']); by = {'Long Scoreboard': {}, 'Short Scoreboard': {}}
    for key, n in shader['producer_detail'].items():
        board, column = producer(key)
        if board is None: unknown[key] = n
        else: by[board][column] = by[board].get(column, 0) + n
    for board, split in by.items():
        pct, total = stalls.pop(board, 0.0), sum(split.values())
        if total: 
            for column, n in split.items(): out[column] += pct * n / total
        elif pct: out['other'] += pct; unknown[board] = pct
    long, both = shader['stalls'].get('Long Scoreboard', 0.0), by['Long Scoreboard']
    held = {c: 100 * n / shader['samples'] for c, n in both.items()}
    out_bounds = {c: [min(v, max(0.0, long - sum(w for k, w in held.items() if k != c))), min(long, v)] for c, v in held.items()}
    for name, pct in stalls.items():
        if name not in DIRECT: unknown[name] = pct
        out[DIRECT.get(name, 'other')] += pct
    return out, unknown, out_bounds

def row(tag):
    s, c = (json.load(open(f'{N}/runs/{tag}-{k}/profile.json')) for k in ('samples', 'counters'))
    get = lambda run, name: run['metrics'].get(name, {}).get('avg')
    warps = sum(get(c, f'{k} | Avg Warps') or 0 for k in ('CS SM Warp Occupancy', 'Pixel Warps', 'Vertex/Tess/Geometry Warps'))
    active = (warps + (get(c, 'Unallocated Warps in Active SMs | Avg Warps') or 0)) / WARPS_PER_SM
    series = [x.get('value') or 0 for x in s.get('occupancy_series') or []]
    r = {'tag': tag, 'ms': s['ms_median'], 'ms_counters_pass': c['ms_median'], 'actions': s['actions'], 'warps_resident_pct': 100 * warps / WARPS_PER_SM, 'warps_resident_avg': warps,
         'warps_when_filled': max(series, default=None), 'sm_idle_pct': max(0.0, 100 * (1 - active)), 'sm_issue_pct': get(c, 'SM Issue Stage Throughput | Throughput %'),
         'register_file_pct': (get(c, 'CS Register Allocation | Occupancy %') or 0) + (get(c, '3D Register Allocation | Occupancy %') or 0),
         'launch_blocked_by_registers_pct': max(get(s, f"{k} Warp Can't Launch - Register Limited | Stalled %") or 0 for k in ('CS', 'PS')),
         'l1_hit_pct': get(c, 'L1TEX Hit-Rate | Ratio %'), 'l2_hit_pct': get(c, 'L2 Hit-Rate for L1TEX | Ratio %'),
         'vram_read_gbs': (get(c, 'VRAM Read Bandwidth | Throughput %') or 0) / 100 * VRAM_PEAK_GBS, 'pcie_read_gbs': get(c, 'PCIe RX Bandwidth | GB/s') or 0,
         'warp_instructions': (s['metrics'].get('SM Issue Stage Throughput | Total') or {}).get('per_action'), 'shaders': []}
    for sh in s.get('shaders', []):
        split, unknown, bounds = shares(sh)
        r['shaders'].append({'type': sh['type'], 'module': sh['name'], 'share_of_samples_pct': sh['share'], 'samples': sh['samples'], 'instructions': sh['static_instructions'], 'breakdown_pct': split, 'long_scoreboard_bounds_pct': bounds, 'unmapped': unknown, 'raw_stalls_pct': sh['stalls']})
    return r

def table(rows):
    f = lambda v, d=1: '-' if v is None else f'{v:.{d}f}'
    out = '| shader | ms | ' + ' | '.join(COLUMNS) + ' | warps resident / 48 | SM idle | issue rate | registers | L1 hit | L2 hit | VRAM GB/s | PCIe GB/s |\n|' + '---|' * (len(COLUMNS) + 10) + '\n'
    for r in rows:
        for sh in r['shaders']:
            if sh['share_of_samples_pct'] < 5: continue
            name = r['tag'] if len(r['shaders']) == 1 else f"{r['tag']} {sh['type']} ({sh['share_of_samples_pct']:.0f}%)"
            out += f"| {name} | {r['ms']:.3f} | " + ' | '.join(f(sh['breakdown_pct'][c], 0) for c in COLUMNS)
            out += f" | {f(r['warps_resident_avg'])} ({f(r['warps_resident_pct'], 0)}%) | {f(r['sm_idle_pct'], 0)}% | {f(r['sm_issue_pct'], 1)}% | {f(r['register_file_pct'], 0)}% | {f(r['l1_hit_pct'], 0)}% | {f(r['l2_hit_pct'], 0)}% | {f(r['vram_read_gbs'], 0)} | {f(r['pcie_read_gbs'], 2)} |\n"
            if sh['unmapped']: print(f"WARNING {name}: not mapped, counted under other: {sh['unmapped']}", file=sys.stderr)
    return out

if __name__ == '__main__':
    args = sys.argv[1:]; dest = args[args.index('--json') + 1] if '--json' in args else None
    if dest: del args[args.index('--json'):][:2]; args = [a for a in args if a not in ('--json', dest)]
    rows = [row(t) for t in args]
    print(table(rows) + '\nShares of warp samples in percent; the columns overlap in time, so they are not milliseconds.')
    if dest: json.dump({'schema': 1, 'columns': COLUMNS, 'rows': rows}, open(dest, 'w'), indent=1)
