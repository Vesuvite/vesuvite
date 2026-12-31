"""weights.py: card ms a frame of every program, mean over scenes, into weights.json {hash: [stage, ms]}.
A draw's ms are split 60/40 pixel/mesh and 98/2 pixel/vertex, a guess (as in gpu7ms/idioms.py)."""
import json,re,collections,sys
R='/opt/vesuvite-lab/parity-4090/'; F=[R+'thread-form/street/empty-cand5-1.json',R+'rule-finder/noon-pkt-1.json',R+'rule-finder/noon-pool-1.json']
W=collections.defaultdict(float); S={}
for f in F:
    t=open(f).read(); d=json.loads(t[t.index('{'):]); c=dr=0
    for e in d['entries']:
        ms=e['ms_per_3d_frame']/len(F); s=re.findall(r'(compute|mesh|vertex|pixel) ([0-9a-f]{16})',e['shader'])
        if not s or ms<=0 or not e['shader'].startswith(('compute','draws')): continue
        for k,h in s:
            g=1 if len(s)==1 else (.6 if k=='pixel' else .4) if any(x=='mesh' for x,_ in s) else (.98 if k=='pixel' else .02)
            W[h]+=ms*g; S[h]={'compute':'cs','mesh':'ms','vertex':'vs','pixel':'ps'}[k]
        c+=ms*len(F)*(s[0][0]=='compute'); dr+=ms*len(F)*(s[0][0]!='compute')
    print(f.split('/')[-1],'frame %.2f compute %.2f draws %.2f'%(d['gpu_ms_per_3d_frame'],c,dr))
json.dump({h:[S[h],W[h]] for h in sorted(W,key=W.get,reverse=True)},open(R+'rule-finder/weights.json','w'))
t=collections.Counter(); n=collections.Counter()
for h in W: t[S[h]]+=W[h]; n[S[h]]+=1
print(dict(n),{k:round(v,2) for k,v in t.items()},'sum %.2f'%sum(W.values()))
