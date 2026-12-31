"""times.py <jsonl>...: each module against today's: median of the per-round ratios with its quartiles, cold and warm second-level cache, and the outputs that differ"""
import json,sys,statistics as st
def q(a): a=sorted(a); return a[len(a)//4],a[len(a)//2],a[-1-len(a)//4]
for p in sys.argv[1:]:
    for l in open(p):
        r=json.loads(l); D={m['name']:(m['differs'],m['loose']) for m in r['modules']}; print(r['case_id'].split('cs.')[1][:16],r['dimensions'],'today %.4f ms cold, %.4f warm; load %s'%(st.median(r['cold_ms']['today']),st.median(r['warm_ms']['today']),r['load'].split()[0]))
        for n in r['cold_ms']:
            if n=='today': continue
            c,w=(q([a/b for a,b in zip(r[k][n],r[k]['today'])]) for k in('cold_ms','warm_ms'))
            print('    %-8s cold %.4f (%.4f-%.4f)  warm %.4f (%.4f-%.4f)  %s'%(n,c[1],c[0],c[2],w[1],w[0],w[2],'' if n not in D else 'outputs equal' if not D[n][0] else 'DIFFERS '+str(D[n][0])[:200]) + ('  not settled: %d'%len(D[n][1]) if n in D and D[n][1] else ''))
