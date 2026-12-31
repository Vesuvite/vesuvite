#!/usr/bin/env python3
"""analyze.py <run> ... : per-dispatch counters, stall reasons and hot SPIR-V lines of each GPU Trace; writes runs/<run>/profile.json"""
import sys, os, glob, json, collections
N = os.environ.get('NS_ROOT', '/opt/vesuvite-lab/parity-4090/nsight')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp import Mcp
PRODUCER = {14: 'texture/image', 9: 'global memory (LSU)', 1: 'pipe 1 (uniform/constant loads?)', 20: 'RCP/SQRT/F2I/I2F'}
def pick(stats, name, sub=0): return stats.get((name, sub))
def analyze(m, run):
    path = sorted(glob.glob(f'{N}/runs/{run}/*.ngfx-gputrace'))[-1]
    o = m.call('gpu_trace.open_trace', {'path': path}); T = o['trace_id']
    def q(tool, **k): 
        r = m.call('gpu_trace.' + tool, dict(k, trace_id=T))
        if 'error' in r or 'error_code' in r: raise RuntimeError((tool, k, r))
        return r
    def every(tool, **k):
        out, off = [], 0
        while True:
            r = q(tool, limit=10000, offset=off, **k); out += r['records']; off += len(r['records'])
            if not r['records'] or off >= r['total']: return out
    def by_line(tool, **k):
        out, at = [], 1
        while True:
            r = q(tool, limit=5000, line_number=at, **k); out += r['records']; at += len(r['records'])
            if not r['records'] or not r['records_truncated']: return out
    dev = next(d for d in every('get_timeline_structure', query='devices') if d['queue_count'])
    di = dev['device_index']; queue = max(every('get_timeline_structure', query='queues', device_index=di), key=lambda x: x['action_count'])['queue_index']
    acts = [a for a in every('get_timeline_events', query='queue_ranges', kind='actions', device_index=di, queue_index=queue) if a['type'] not in ('copy', 'clear')]
    res = {'run': run, 'trace': path, 'notes': [r['text'] for r in every('get_trace_info', query='notifications') + every('get_trace_info', query='warnings')],
           'action_types': dict(collections.Counter(a['type'] for a in acts))}
    kinds = ('dispatch', 'draw')
    work = [a for a in acts if any(k in a['type'] for k in kinds)] or acts
    d = [a['time_range']['duration_ns'] for a in work]; res['actions'] = len(work); res['ms_mean'] = sum(d) / len(d) / 1e6; res['ms_median'] = sorted(d)[len(d)//2] / 1e6
    sel = lambda a: {'type': 'time_range', 'start_ns': a['time_range']['start_ns'], 'end_ns': a['time_range']['end_ns']}
    sample = work if len(work) <= 16 else work[::max(1, len(work)//16)][:16]
    vals = {}
    for x in every('get_metric_catalog', query='metrics'):
        for s in x['sub_metrics']:
            if x['name'].startswith('main_0x'): continue
            num = den = tot = 0
            for a in sample:
                r = q('get_metric_data', query='value', metric_index=x['metric_index'], sub_metric_index=s['sub_metric_index'], range_selector=sel(a))
                v = r.get('value'); v = v.get('value') if isinstance(v, dict) else v
                if v is None: continue
                w = a['time_range']['duration_ns']; num += v * w; den += w; tot += v
            if den: vals[f"{x['name']} | {s['name']}"] = {'avg': num / den, 'per_action': tot / len(sample)}
    res['metrics'] = vals
    cs = next((x for x in every('get_metric_catalog', query='metrics') if x['name'] == 'CS SM Warp Occupancy'), None)
    if cs:
        a = sorted(work, key=lambda a: a['time_range']['duration_ns'])[len(work)//2]
        res['occupancy_series'] = q('get_metric_data', query='samples', metric_index=cs['metric_index'], sub_metric_index=0, range_selector=sel(a), limit=2000).get('records')
    if dev['shader_profiler']['available'] and res['notes'] and 'Warp State Sampling' in ' '.join(res['notes']):
        names = {r['type_index']: r['name'] for r in every('get_shader_catalog', query='stall_reason_types', device_index=di)}
        res['shaders'] = []
        for sh in every('get_shader_catalog', query='shaders', device_index=di):
            si = sh['shader_index']; p = q('get_shader_profile', query='performance', kind='shader', shader_index=si, device_index=di)['performance']
            if not p['sample_count']: continue
            S = {'index': si, 'type': sh['type'], 'name': sh['main_filename'], 'samples': p['sample_count'], 'share': p['percent_of_total'], 'stalls': {names[s['type_index']]: s['percent_of_scope'] for s in p['stall_reasons']}}
            mix = every('get_shader_analysis', query='instruction_mix', kind='shader', shader_index=si, device_index=di)
            S['static_instructions'] = sum(x['count'] for x in mix); S['mix'] = {f"{x['pipe']}/{x['family']}/{x['operation']}": x['count'] for x in mix}
            prod = every('get_shader_profile', query='scoreboard_producer_summary', kind='shader', shader_index=si, device_index=di)
            by = collections.Counter()
            for x in prod: by[PRODUCER.get(x['pipe'], f"pipe {x['pipe']}")] += x['count']
            S['scoreboard_producers_pct_of_samples'] = {k: 100 * v / p['sample_count'] for k, v in by.most_common()}
            S['producer_detail'] = {f"{x['pipe']}/{x['family']}/{x['operation']}": x['count'] for x in prod}
            if sh['intermediate_file_count']:
                text = [r['text'] for r in by_line('get_shader_code', query='source', device_index=di, shader_index=si, file_index=0, file_type='intermediate')]
                open(f'{N}/runs/{run}/shader{si}.spvasm', 'w').write('\n'.join(text))
                lines = {}
                for r in by_line('get_shader_profile', query='line_performance', shader_index=si, code_index=0, device_index=di, source_type='intermediate'):
                    pf = (r['performance'] or {}).get('self')
                    if pf and pf['sample_count']: lines[r['line_number']] = {'n': pf['sample_count'], 'stalls': {names[s['type_index']]: s['sample_count'] for s in pf['stall_reasons']}, 'text': text[r['line_number'] - 1].strip()}
                S['lines'] = lines; S['line_attributed_pct'] = 100 * sum(l['n'] for l in lines.values()) / p['sample_count']
            res['shaders'].append(S)
    json.dump(res, open(f'{N}/runs/{run}/profile.json', 'w'), indent=1)
    try: m.call('gpu_trace.close_trace', {'trace_id': T})
    except Exception as e: print('close:', e, file=sys.stderr)
    return res
def show(r):
    print(f"\n##### {r['run']}: {r['actions']} actions, mean {r['ms_mean']:.4f} ms median {r['ms_median']:.4f} ms {r['action_types']}\n  {r['notes']}")
    for k, v in r['metrics'].items():
        if abs(v['avg']) > 0.05: print(f"  {k:60s} {v['avg']:12.2f}   /action {v['per_action']:14.1f}")
    s = r.get('occupancy_series')
    if s:
        o = [x.get('value', 0) or 0 for x in s]; print('  occupancy over one dispatch:', ' '.join(f'{sum(o[i*len(o)//24:(i+1)*len(o)//24])/max(1,(i+1)*len(o)//24-i*len(o)//24):.1f}' for i in range(24)))
    for S in r.get('shaders', []):
        print(f"  shader {S['name']} {S['type']} {S['share']:.1f}% of samples, {S['static_instructions']} instructions, lines cover {S.get('line_attributed_pct', 0):.0f}%")
        print('   stalls: ' + ', '.join(f'{k} {v:.1f}' for k, v in S['stalls'].items() if v > .3)); print('   scoreboard producers, % of all samples: ' + ', '.join(f'{k} {v:.1f}' for k, v in S['scoreboard_producers_pct_of_samples'].items() if v > .3))
        for n, l in sorted(S.get('lines', {}).items(), key=lambda x: -x[1]['n'])[:14]: print(f"   {100*l['n']/S['samples']:5.2f}% line {n} {max(l['stalls'], key=l['stalls'].get)}: {l['text'][:110]}")
if __name__ == '__main__':
    m = Mcp()
    for run in sys.argv[1:]: show(analyze(m, run))
    m.close()
