"""sassmine.py <sass dir> <threads> [rows]: expression trees in the driver's machine code, inside basic blocks. Weight of a site = ms of the program x its instructions / all.
Leaves: x<n> registers by name, c constants from the bank, numbers as written. A predicate source is expanded like a register."""
import sys; from ir import *
from multiprocessing import Pool
L=re.compile(r'\s*/\*([0-9a-f]{4,})\*/\s+(?:@(!?U?P\w+) )?([A-Z][A-Z0-9_.]*)\s*(.*?)\s*;')
DROP={'FTZ','reuse','IS','E','AND'}
NODEF=('STG','STS','STL','BRA','EXIT','BSSY','BSYNC','SUST','BAR','MEMBAR','NOP','KIL','BREAK','WARPSYNC','CCTL','RET','OUT','AST','CALL','DEPBAR')
WIDE=('LDG.E.64','LDG.E.128','ULDC.64','LDC.64','CS2R','TEX','TLD','TLD4','SULD','S2UR','AL2P','ALD','IPA')
def split(x):
    o=[];d=0;c=''
    for ch in x:
        if ch in '[(': d+=1
        if ch in '])': d-=1
        if ch==',' and d==0: o.append(c.strip()); c=''
        else: c+=ch
    if c.strip(): o.append(c.strip())
    return o
def read(p):
    out=[]; seen=set()
    for l in open(p):
        m=L.match(l)
        if not m: continue
        a=int(m[1],16)
        if a in seen: break
        seen.add(a); out.append((a,m[2],m[3],split(m[4])))
    while out and out[-1][2] in('NOP','BRA'): out.pop()
    return out
REG=re.compile(r'^([!\-~|]*)(U?[RP]\d+|URZ|RZ|PT|UPT)(\.[A-Z0-9_.]+)?(\|)?$')
def simp(o): return '.'.join(p for p in o.split('.') if p not in DROP)
def mine(h,p):
    I=read(p); n=len(I) or 1; tgt=set()
    for a,g,o,x in I:
        if o.startswith(('BRA','BSSY','BRX')):
            for y in x:
                m=re.search(r'0x([0-9a-f]+)',y)
                if m: tgt.add(int(m[1],16))
    T={}; ops=collections.Counter(simp(o) for _,_,o,_ in I); E={}; k=0; regs=0
    for a,g,o,x in I:
        if a in tgt: E={}
        for y in x:
            for r in re.findall(r'\bR(\d+)\b',y): regs=max(regs,int(r)+1)
        if o.startswith(('BRA','BSYNC','BREAK','EXIT')): E={}; continue
        if o.startswith(NODEF) or not x: continue
        s=simp(o); nd=1
        if s.startswith(('ISETP','FSETP','UISETP','PLOP3','UPLOP3','HSETP2','PSETP','DSETP')): nd=2
        elif s.startswith(('IADD3','UIADD3','LOP3','ULOP3','LEA','IMAD','UIMAD','ULEA','VOTE','FLO','FCHK')):
            nd=1
            while nd<len(x) and re.match(r'^U?P(\d|T)',x[nd]) and nd<3: nd+=1
        dst=[y.split('.')[0] for y in x[:nd]]; src=x[nd:]
        ex=[]
        for y in src:
            m=REG.match(y)
            if not m:
                z=re.sub(r'c\[0x[0-9a-f]+\]\[[^\]]*\]','c',y); ex.append((None,z,None)); continue
            r=m[2]
            if r in('RZ','URZ'): ex.append((None,m[1]+'0'+(m[3] or '').replace('.reuse','')+(m[4] or ''),None)); continue
            if r in('PT','UPT'): ex.append((None,m[1]+'T',None)); continue
            ex.append((r,m[1]+'%s'+(m[3] or '').replace('.reuse','')+(m[4] or ''),E.get(r)))
        node=(s,ex,g and (g[0]=='!',g.lstrip('!'),E.get(g.lstrip('!'))),k)
        if g: # a predicated write keeps the old value
            old=[(d,'%s',E.get(d)) for d in dst if d not in('RZ','PT','URZ','UPT')]; node=(s,ex+old,node[2],k)
        for d in dst:
            if d not in('RZ','PT','URZ','UPT'): E[d]=node
        if s.startswith(WIDE):
            b=re.match(r'U?R(\d+)',dst[0])
            if b:
                q=dst[0].rstrip('0123456789')
                for j in range(1,4 if s.startswith(('LDG.128','TEX','TLD','SULD')) else 2): E.pop(q+str(int(b[1])+j),None)
        k+=1
        def text(nn,d,num,cnt):
            cnt[0]+=1; r=nn[0]
            if nn[2]: r+='@'+('!' if nn[2][0] else '')+(text(nn[2][2],d-1,num,cnt) if nn[2][2] and d>0 and leafy(nn[2][2]) else num.setdefault((nn[2][1],nn[2][2] and nn[2][2][3]),'p%d'%len(num)))
            o=[]
            for reg,f,e in nn[1]:
                if reg is None: o.append(f)
                elif e and d>0 and leafy(e): o.append(f%text(e,d-1,num,cnt))
                else: o.append(f%num.setdefault((reg,e and e[3]),'x%d'%len(num)))
            while o and o[-1] in('T','!T','0x0'): o.pop()
            return r+'('+','.join(o)+')'
        def leafy(nn): return not nn[0].startswith(('LDG','TEX','TLD','SULD','S2R','S2UR','SHFL','LDS','ATOM','LDC','ULDC','TXQ','CS2R','LDL','AL2P','ALD','IPA','R2UR'))
        if leafy(node):
            last=None
            for d in(0,1,2,3):
                c=[0]; t=text(node,d,{},c)
                if t==last or c[0]>12: break
                last=t; e=T.setdefault(t,[0,c[0],a]); e[0]+=1
    return n,regs,dict(ops),T
def one(a): return a[0],mine(*a)
if __name__=='__main__':
    d=sys.argv[1]; H=[f[:-5] for f in os.listdir(d) if re.match(r'^[0-9a-f]{16}\.sass$',f) and f[:-5] in W]; K=int(sys.argv[3]) if len(sys.argv)>3 else 60
    with Pool(int(sys.argv[2])) as p: C=dict(p.imap_unordered(one,[(h,d+'/'+h+'.sass') for h in H],4))
    T=sum(W[h][1] for h in C); print('programs %d, %.2f ms, instructions %d'%(len(C),T,sum(v[0] for v in C.values())))
    w=collections.Counter(); c=collections.Counter(); s=collections.defaultdict(float)
    for h,v in C.items():
        for k,n in v[2].items(): w[k]+=W[h][1]*n/v[0]; c[k]+=n; s[k]+=W[h][1]
    for k,v in w.most_common(70): print('%5.2f%% %7d in %5.1f ms | %s'%(100*v/T,c[k],s[k],k))
    w.clear(); c.clear(); s.clear(); N={}; sh=collections.Counter()
    for h,v in C.items():
        for k,(n,z,_) in v[3].items(): w[k]+=W[h][1]*n*z/v[0]; c[k]+=n; s[k]+=W[h][1]; N[k]=z; sh[k]+=1
    for lo,hi in((1,1),(2,2),(3,3),(4,5),(6,12)):
        print('\n== %d-%d instructions: share | sites | programs | ms of them'%(lo,hi))
        for k,v in [x for x in w.most_common() if lo<=N[x[0]]<=hi and sh[x[0]]>=min(5,len(C)//4)][:K]: print('%5.2f%% %6d %4d %5.1f | %s'%(100*v/T,c[k],sh[k],s[k],k[:240]))
