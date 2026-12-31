"""isa.py <map id> <tag>: warp samples per RDNA2 instruction, through the compiler's SPIR-V map; modules are aligned by opcode and result-independent text"""
import sys,re,json,collections,difflib,subprocess
mid,tag=sys.argv[1:3]
G={}; I=[]
for l in open(f'/opt/vesuvite-lab/parity-4090/nsight/maps/{mid}.map'):
    p=l.split()
    if p and p[0]=='G': G[p[1]]=' '.join(p[2:])
    elif p and p[0]=='I': I.append((p[3],p[4],p[6],p[7]))
S=json.load(open(f'/opt/vesuvite-lab/parity-4090/nsight/runs/{tag}-samples/profile.json'))['shaders'][0]
T=open(f"/opt/vesuvite-lab/parity-4090/nsight/runs/{tag}-samples/shader{S['index']}.spvasm").read().split('\n')
op=lambda t:(re.search(r'\bOp[A-Z]\w+',t) or [None])[0]
lines=[(n,op(t)) for n,t in enumerate(T,1) if op(t)]
a=[x[0].split(':')[1] for x in I]; b=[o for _,o in lines]
m=difflib.SequenceMatcher(None,a,b,autojunk=False) if len(a)<14000 else difflib.SequenceMatcher(None,a,b,autojunk=False)
to={}
for x,y,n in m.get_matching_blocks():
    for k in range(n): to[lines[y+k][0]]=I[x+k]
hit=collections.Counter(); st=collections.defaultdict(collections.Counter); part=collections.Counter(); lost=0
for n,l in S['lines'].items():
    r=to.get(int(n))
    if not r: lost+=l['n']; continue
    ad=r[2].split(',')[0]; part[r[1]]+=l['n']
    if ad=='-': hit[('-',r[1])]+=l['n']; continue
    hit[ad]+=l['n']; st[ad].update(l['stalls'])
tot=S['samples']
print(f"## {tag}: {100*(1-lost/tot):.1f}% of samples aligned, opcode match {len(to)}/{len(lines)}; by part {({k:round(100*v/tot,1) for k,v in part.items()})}")
for k,v in hit.most_common(int(sys.argv[3]) if len(sys.argv)>3 else 12):
    if isinstance(k,tuple): print(f"  {100*v/tot:5.2f}%  (no guest address: {k[1]})"); continue
    print(f"  {100*v/tot:5.2f}%  {k} {G.get(k,'?')[:80]:80s} {[(n,round(100*c/v)) for n,c in st[k].most_common(2)]}")
cls=collections.Counter()
for k,v in hit.items():
    cls[re.sub(r'_.*','',G.get(k,'none')) if not isinstance(k,tuple) else 'no address']+=v
print('   by guest class',{k:round(100*v/tot,1) for k,v in cls.most_common(8)})
