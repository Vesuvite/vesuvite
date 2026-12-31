"""shapes.py <threads>: shapes no expression tree shows, per module: repeated values and loads, selects whose other arm nobody reads, compares made twice, phis and blocks without work,
private stores nobody reads, operations known bits make useless. Counts are operations that could go. -> shapes.pkl"""
import sys; from ir import *
sys.path.insert(0,'/opt/vesuvite-lab/parity-4090/native-compute')
from multiprocessing import Pool
class Cfg:
    def __init__(s,m):
        s.m=m; f=[x for x in m.ins if x[7]==m.main]; s.blocks=collections.OrderedDict(); 
        for x in f:
            if x[1]=='OpLabel': s.blocks[x[0]]=[]
            if x[3] in s.blocks: s.blocks[x[3]].append(x)
        s.succ={}; s.merge={}
        for b,l in s.blocks.items():
            _,o,a=l[-1][:3]; s.succ[b]=[a[0]] if o=='OpBranch' else a[1:3] if o=='OpBranchConditional' else [a[1]]+a[3::2] if o=='OpSwitch' else []
            for x in l:
                if x[1]=='OpLoopMerge': s.merge[b]=x[2][0]
        s.pred=collections.defaultdict(list)
        for b,y in s.succ.items():
            for z in dict.fromkeys(y): s.pred[z].append(b)
        r=next(iter(s.blocks)); st=[(r,iter(s.succ[r]))]; seen={r}; po=[]
        while st:
            b,it=st[-1]
            for y in it:
                if y not in seen: seen.add(y); st.append((y,iter(s.succ[y]))); break
            else: po.append(b); st.pop()
        s.rpo=po[::-1]; n=s.n={b:i for i,b in enumerate(s.rpo)}; s.idom={r:r}; ch=True
        while ch:
            ch=False
            for b in s.rpo[1:]:
                p=[x for x in s.pred[b] if x in s.idom]; d=p[0]
                for x in p[1:]:
                    while d!=x:
                        while n[d]>n[x]: d=s.idom[d]
                        while n[x]>n[d]: x=s.idom[x]
                if s.idom.get(b)!=d: s.idom[b]=d; ch=True
        s.depth={r:0}
        for b in s.rpo[1:]: s.depth[b]=s.depth[s.idom[b]]+1
        s.header={}  # innermost loop of a block
        for b in s.rpo:
            if b in s.merge:
                for x in s.rpo:
                    if s.dom(b,x) and not s.dom(s.merge[b],x): s.header[x]=b
    def dom(s,a,b):
        while s.depth[b]>s.depth[a]: b=s.idom[b]
        return a==b
EFFECT=('OpStore','OpImageWrite','OpAtomic','OpControlBarrier','OpMemoryBarrier','OpFunctionCall','OpEmit','OpSetMesh','OpDemote','OpKill','OpTerminate')
def pure(m,x):
    o=x[1]
    return x[0] and not o.startswith(EFFECT+('OpLoad','OpPhi','OpGroupNon','OpImage','OpVariable','OpUndef','OpLabel','OpDPdx','OpDPdy','OpFwidth','OpIsHelper')) 
def rootvar(m,p):
    x=m.at.get(p)
    while x and x[1] in('OpAccessChain','OpInBoundsAccessChain','OpPtrAccessChain'): p=x[2][1]; x=m.at.get(p)
    return p,x
def never_written(m,p):
    v,x=rootvar(m,p)
    if x and x[1]=='OpConvertUToPtr': return 'address'
    if v in m.var:
        sc=m.var[v][1]
        if sc in('PushConstant','Input','UniformConstant'): return 'input'
        if sc=='StorageBuffer' and 'NonWritable' in m.dec[v]: return 'table'
    return None
def lits(m,c,pos,out,d=0):
    """what holds when boolean c has value pos"""
    out.add((c,pos)); x=m.at.get(c)
    if not x or d>12: return
    if x[1]=='OpLogicalAnd' and pos or x[1]=='OpLogicalOr' and not pos:
        for y in x[2][1:]: lits(m,y,pos,out,d+1)
    elif x[1]=='OpLogicalNot': lits(m,x[2][1],not pos,out,d+1)
def one(h):
    try: return h,run(load(h))
    except Exception as e:
        import traceback; return h,traceback.format_exc()
def run(m):
    R=collections.Counter(); c=Cfg(m); order=[x for b in c.rpo for x in c.blocks[b]]; body=[x for x in order if x[1] not in FREE]; R['ops']=len(body)
    # 1. value numbers over the dominator tree
    lead={}; key=collections.defaultdict(list); num=lambda y: lead.get(y,y)
    for b in c.rpo:
        for x in c.blocks[b]:
            o=x[1]
            if pure(m,x) or o=='OpLoad' and never_written(m,x[2][1]):
                a=[num(y) for y in x[2]]
                if o in('OpIAdd','OpFMul','OpFAdd','OpBitwiseAnd','OpBitwiseOr','OpBitwiseXor','OpIMul','OpLogicalAnd','OpLogicalOr','OpIEqual','OpFOrdEqual'): a=a[:1]+sorted(a[1:])
                k=(o,tuple(a)); hit=next((l for l,lb in key[k] if c.dom(lb,b)),None)
                if hit:
                    lead[x[0]]=hit
                    if o not in FREE: R['same value again: '+('load, '+never_written(m,x[2][1]) if o=='OpLoad' else 'arithmetic')]+=1; R['~again '+opname(m,x)+' '+str(x[5])]+=1
                else:
                    if key[k] and o not in FREE: R['same value in another branch: '+('load, '+never_written(m,x[2][1]) if o=='OpLoad' else 'arithmetic')]+=1
                    key[k].append((x[0],b))
    # 2. demand: facts that hold wherever a value is read
    uses=collections.defaultdict(list)
    for x in order:
        for i,y in enumerate(x[2]):
            if y[0]=='%' and y in m.at and y not in m.con: uses[y].append((x,i))
    facts={}
    for b in c.rpo:
        f=set(facts[c.idom[b]]) if b!=c.rpo[0] else set(); d=c.idom[b]; t=c.blocks[d][-1]
        if b!=c.rpo[0] and t[1]=='OpBranchConditional' and t[2][1]!=t[2][2]:
            for k,pos in((1,True),(2,False)):
                e=t[2][k]
                if e==b and c.pred[b]==[d]: lits(m,t[2][0],pos,f)
        facts[b]=frozenset(f)
    blk={x[0]:x[3] for x in order if x[0]}; ALL=None; D={}
    loopdef=lambda v,h: v in blk and c.header.get(blk[v]) is not None and c.dom(h,blk[v]) and not c.dom(c.merge[h],blk[v])
    def need(x,i):
        """facts under which operand i of x is read"""
        o,a,b=x[1],x[2],x[3]
        if o=='OpPhi':
            if i%2==0: return frozenset()
            p=a[i+1]; f=facts.get(p,frozenset()); t=c.blocks[p][-1] if p in c.blocks else None
            if t and t[1]=='OpBranchConditional' and t[2][1]!=t[2][2]:
                s=set(f); lits(m,t[2][0],t[2][1]==b,s); f=frozenset(s)
            up=D.get(x[0],ALL)
            if up is ALL: return ALL
            if p in c.n and c.n[p]>=c.n[b]: up=frozenset(z for z in up if not loopdef(z[0],b)) # the next time round
            else: up=frozenset(z for z in up if not(b in c.merge and loopdef(z[0],b)))
            return f|up
        if o=='OpSelect' and i>=2:
            up=D.get(x[0],ALL)
            if up is ALL: return ALL
            s=set(up); lits(m,a[1],i==2,s); return frozenset(s)
        if o=='OpSelectionMerge' or o=='OpLoopMerge': return ALL
        if pure(m,x):
            return D.get(x[0],ALL)
        if o=='OpBranchConditional' or o=='OpSwitch': return facts[b]
        if o.startswith(('OpGroupNon','OpImage','OpDPd','OpFwidth')) : return frozenset() if 'NonUniform' in o or 'Implicit' in o or 'Dref' in o or 'DPd' in o else (facts[b] if not x[0] else facts[b]|(D.get(x[0]) or frozenset()))
        if o=='OpLoad': return facts[b]|(D.get(x[0]) or frozenset())
        return facts[b]
    rev=[x for b in c.rpo[::-1] for x in reversed(c.blocks[b]) if x[0]]
    for it in range(12):
        ch=False
        for x in rev:
            v=x[0]; r=ALL
            for u,i in uses[v]:
                f=need(u,i)
                if f is ALL: continue
                r=f if r is ALL else r&f
                if not r: break
            if r is not ALL and c.header.get(blk[v]) is None: pass
            if r!=D.get(v,ALL): D[v]=r; ch=True
        if not ch: break
    R['~demand rounds']=it
    if ch: R['demand did not settle']=1
    for x in order:
        if x[1]=='OpSelect' and not ch:
            d=D.get(x[0],ALL)
            if d is ALL: continue
            c0=x[2][1]
            def decided(q,k=0):
                if (q,True) in d: return True
                if (q,False) in d: return False
                y=m.at.get(q)
                if not y or k>6: return None
                if y[1]=='OpLogicalNot': z=decided(y[2][1],k+1); return None if z is None else not z
                if y[1] in('OpLogicalAnd','OpLogicalOr'):
                    z=[decided(w,k+1) for w in y[2][1:]]; w=y[1]=='OpLogicalAnd'
                    if all(e is w for e in z): return w
                    if any(e is (not w) for e in z): return not w
                return None
            z=decided(c0)
            if z is not None: R['select whose other arm nobody reads']+=1; R['~unread arm '+str(x[5])]+=1
            elif x[2][2]==x[2][3]: R['select of equal arms']+=1
    # 3. opposite or repeated compares
    opp={'OpIEqual':'OpINotEqual','OpULessThan':'OpUGreaterThanEqual','OpUGreaterThan':'OpULessThanEqual','OpFOrdEqual':'OpFUnordNotEqual','OpFOrdLessThan':'OpFUnordGreaterThanEqual','OpFOrdGreaterThan':'OpFUnordLessThanEqual','OpFOrdGreaterThanEqual':'OpFUnordLessThan','OpFOrdLessThanEqual':'OpFUnordGreaterThan'}
    seen={}
    for x in order:
        if x[1] in opp or x[1] in opp.values():
            k=opp.get(x[1],x[1]); a=tuple(num(y) for y in x[2][1:]); q=(k,a)
            if q in seen and seen[q]!=x[1]: R['compare and its opposite both made']+=1
            seen.setdefault(q,x[1])
    # 4. phis, blocks
    for b in c.rpo:
        ph=[x for x in c.blocks[b] if x[1]=='OpPhi']; ps=c.pred[b]
        for x in ph:
            a=set(x[2][1::2])-{x[0]}
            if len(a)==1: R['phi with one value']+=1
            else: R['phi, loop' if b in c.merge else 'phi, join']+=1
        s=[tuple(x[2]) for x in ph]
        R['phi twice in one block']+=len(s)-len(set(s))
        w=[x for x in c.blocks[b] if x[1] not in FREE and x[1]!='OpBranchConditional']
        if not w and not ph and c.blocks[b][-1][1]=='OpBranch' and not any(x[1]=='OpLoopMerge' for x in c.blocks[b]): R['empty block']+=1
        t=c.blocks[b][-1]
        if t[1]=='OpBranchConditional':
            R['branch']+=1; y,n=t[2][1:3]
            mg=next((x[2][0] for x in c.blocks[b] if x[1]=='OpSelectionMerge'),None)
            if mg and b not in c.merge:
                arm=[z for z in(y,n) if z!=mg]
                cost=0; ok=True
                for z in arm:
                    l=c.blocks[z]
                    if c.succ[z]!=[mg] or c.pred[z]!=[b]: ok=False; break
                    k=[q for q in l if q[1] not in FREE]; cost+=len(k)
                    if any(not pure(m,q) for q in k): ok=False
                if ok:
                    R['branch over arithmetic only, %s operations'%('0-4' if cost<=4 else '5-16' if cost<=16 else 'over 16')]+=1
            f=set(facts[b]); 
            if (t[2][0],True) in f or (t[2][0],False) in f: R['branch on a condition already decided']+=1
    # 5. private and function memory
    st=collections.Counter(); ld=collections.Counter()
    for x in order:
        if x[1] in('OpStore','OpLoad'):
            v,_=rootvar(m,x[2][0] if x[1]=='OpStore' else x[2][1]); sc=m.var.get(v,[0,'?'])[1]
            y=m.at.get(v)
            if y and y[1]=='OpVariable': sc=y[2][1]
            if sc in('Private','Function','Workgroup'): (st if x[1]=='OpStore' else ld)[(sc,v)]+=1
    for k,n in st.items():
        R['store to '+k[0]]+=n
        if not ld[k] and k[0]!='Workgroup': R['store to '+k[0]+' nobody loads']+=n
    for k,n in ld.items(): R['load from '+k[0]]+=n
    # 6. known bits of 32-bit integers: (known zero, known one)
    F=0xffffffff; K={}
    def kb(v):
        if v in m.con:
            o,a=m.con[v]
            if o=='Constant' and kind(m,a[0])=='u32': n=int(a[1])&F; return(~n&F,n)
            if o=='ConstantNull': return(F,0)
            return(0,0)
        return K.get(v,(0,0))
    up=lambda z:(1<<(32-(len(bin(z^F))-2 if z!=F else 0)))-1 if 0 else 0
    def hi(z): # largest value
        return ~z&F
    for x in order:
        if not x[0] or x[1]=='OpPhi' or not x[2] or kind(m,x[2][0])!='u32': continue
        o,a=x[1],x[2]; r=(0,0); g=lambda i: kb(a[i])
        con=lambda i: kb(a[i])[1] if kb(a[i])[0]|kb(a[i])[1]==F else None
        if o=='OpBitwiseAnd':
            p,q=g(1),g(2); r=(p[0]|q[0],p[1]&q[1])
            for i,j in((1,2),(2,1)):
                n=con(i)
                if n is not None and (kb(a[j])[0]|n)==F: R['mask that changes nothing']+=1; r=kb(a[j]); break
        elif o=='OpBitwiseOr': p,q=g(1),g(2); r=(p[0]&q[0],p[1]|q[1])
        elif o=='OpBitwiseXor': p,q=g(1),g(2); r=((p[0]&q[0])|(p[1]&q[1]),(p[0]&q[1])|(p[1]&q[0]))
        elif o in('OpShiftLeftLogical','OpShiftRightLogical') and con(2) is not None and con(2)<32:
            n=con(2); p=g(1); r=(((p[0]<<n)|((1<<n)-1))&F,(p[1]<<n)&F) if 'Left' in o else ((p[0]>>n)|(F^(F>>n)),p[1]>>n)
        elif o in('OpIAdd','OpIMul'):
            p,q=g(1),g(2); n=hi(p[0])+hi(q[0]) if o=='OpIAdd' else hi(p[0])*hi(q[0]); z=F^((1<<min(32,n.bit_length()))-1) if n<=F else 0
            tz=lambda k: (k[0]&-(k[0]+1)&F and 0) or next((i for i in range(32) if not k[0]>>i&1),32)
            t=min(tz(p),tz(q)) if o=='OpIAdd' else min(32,tz(p)+tz(q)); r=(z|((1<<t)-1),0)
        elif o=='OpSelect': p,q=g(2),g(3); r=(p[0]&q[0],p[1]&q[1])
        elif o=='OpExtInst' and a[2] in('UMin','UMax'):
            p,q=kb(a[3]),kb(a[4]); n=min(hi(p[0]),hi(q[0])) if a[2]=='UMin' else max(hi(p[0]),hi(q[0])); r=(F^((1<<n.bit_length())-1),0)
            for i,j in((3,4),(4,3)):
                n=kb(a[i])[1] if kb(a[i])[0]|kb(a[i])[1]==F else None
                if n is not None and a[2]=='UMin' and hi(kb(a[j])[0])<=n: R['upper limit that is never met']+=1; r=kb(a[j]); break
        elif o=='OpUConvert': r=(0xffff0000 if kind(m,m.at[a[1]][2][0])=='u16' else 0xffffff00 if kind(m,m.at[a[1]][2][0])=='u8' else 0,0) if a[1] in m.at and a[1] not in m.con else (0,0)
        elif o in('OpBitCount',): r=(F^63,0)
        elif o=='OpBitFieldUExtract' and con(3) is not None and con(3)<32: r=(F^((1<<con(3))-1),0)
        elif o=='OpBitcast': 
            y=m.at.get(a[1]); r=(0,0)
        if r!=(0,0): K[x[0]]=r
    for x in order:
        if x[1] in('OpULessThan','OpUGreaterThanEqual','OpULessThanEqual','OpUGreaterThan') and kind(m,(m.at.get(x[2][1]) or [0,0,['?']])[2][0] if x[2][1] not in m.con else m.con[x[2][1]][1][0])=='u32':
            p,q=kb(x[2][1]),kb(x[2][2])
            if hi(p[0])<q[1] or p[1]>hi(q[0]): R['compare whose answer is known']+=1
        if x[1] in('OpIEqual','OpINotEqual'):
            p,q=kb(x[2][1]),kb(x[2][2])
            if p[0]&q[1] or p[1]&q[0]: R['compare whose answer is known']+=1
    return dict(R)
if __name__=='__main__':
    H=[h for h in list(W)[:int(sys.argv[2]) if len(sys.argv)>2 else None] if os.path.exists(D0+'spv/'+h+'.map')] if (D0:=D) else 0
    with Pool(int(sys.argv[1])) as p: res=dict(p.imap_unordered(one,H,2))
    bad=[h for h in res if isinstance(res[h],str)]; print('programs',len(H),'failed',len(bad)); [print(res[b][-500:]) for b in bad[:2]]
    G={h:v for h,v in res.items() if h not in bad}; pickle.dump(G,open(D0+'shapes.pkl','wb')); T=sum(W[h][1] for h in G)
    w=collections.Counter(); n=collections.Counter(); s=collections.defaultdict(float); k=collections.Counter()
    for h,v in G.items():
        for q,x in v.items():
            if x: w[q]+=W[h][1]*x/max(1,v['ops']); n[q]+=x; s[q]+=W[h][1]; k[q]+=1
    print('%.2f ms'%T)
    for q,v in w.most_common(90): print('%6.2f%% of operations  sites %7d  programs %4d  of %5.1f ms | %s'%(100*v/T,n[q],k[q],s[q],q))
