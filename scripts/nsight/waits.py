"""waits.py <tag>: walk each hot line's operands back to the load it waits for; long-scoreboard samples per load op"""
import json,re,sys,collections
for tag in sys.argv[1:]:
    P=json.load(open(f'/opt/vesuvite-lab/parity-4090/nsight/runs/{tag}-samples/profile.json')); S=P['shaders'][0]; T=open(f"/opt/vesuvite-lab/parity-4090/nsight/runs/{tag}-samples/shader{S['index']}.spvasm").read().split('\n')
    D={}
    for i,l in enumerate(T,1):
        m=re.match(r'\s*(%\S+) = (Op\w+)(.*)',l)
        if m: D[m.group(1)]=(i,m.group(2),re.findall(r'%[\w]+',m.group(3)))
    LOADS={'OpLoad','OpImageSampleExplicitLod','OpImageSampleImplicitLod','OpImageSampleDrefExplicitLod','OpImageFetch','OpImageGather','OpImageRead','OpImageQuerySizeLod','OpImageQueryLevels','OpImageDrefGather','OpImageSparseSampleExplicitLod'}
    def why(line):
        q=collections.deque(re.findall(r'%\w+',T[line-1].split('=')[-1])); seen=set(); best=None
        while q and len(seen)<400:
            x=q.popleft()
            if x in seen or x not in D: continue
            seen.add(x); i,op,a=D[x]
            if op in LOADS and i<line: return i,op
            if op.startswith(('OpConstant','OpType','OpVariable')): continue
            q.extend(a[1:])
        return None
    by=collections.Counter(); at=collections.Counter()
    for n,l in S['lines'].items():
        c=l['stalls'].get('Long Scoreboard',0)
        if not c: continue
        w=why(int(n)); by[w[1] if w else 'unknown']+=c; at[w]+=c
    print('##',tag,{k:round(100*v/S['samples'],1) for k,v in by.most_common()})
    for w,c in at.most_common(12): print(f"  {100*c/S['samples']:5.2f}%",w and (w[0],T[w[0]-1].strip()[:110]))
