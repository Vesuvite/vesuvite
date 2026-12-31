"""census.py <threads>: per module (a) emitted work by creating pass and by console opcode, (b) operation mix, (c) expression trees of depth 1-4 with their shared leaves.
Weight of a site = ms of the program x its non-free operations / all non-free operations of the program (static: loops are not counted more often). Result in census.pkl"""
import sys; from ir import *
from multiprocessing import Pool
COM={'IAdd','IMul','FAdd','FMul','BitwiseAnd','BitwiseOr','BitwiseXor','LogicalAnd','LogicalOr','IEqual','INotEqual','FOrdEqual','FUnordNotEqual','NMax','NMin','FMax','FMin','UMax','UMin','SMax','SMin','LogicalNotEqual','LogicalEqual'}
STOP={'Load','Phi','Variable','AccessChain','FunctionCall','ConvertUToPtr'}
def leafkind(m,v):
    x=m.at.get(v)
    if not x: return 'x'
    o=x[1]
    if o=='OpPhi': return 'p'
    return 'x'
def tree(m,v,d,num,t):
    """canonical text of the value v expanded to depth d; bitcasts are looked through; num names shared leaves"""
    if v in m.con: return cval(m,v)
    if v in m.var: return 'var'
    x=m.at.get(v)
    if not x: return '?'
    if x[1]=='OpBitcast': return tree(m,x[2][1],d,num,t)
    n=opname(m,x)
    if d==0 or n in STOP or n.startswith(('Image','GroupNon','Atomic')) or n in('FunctionParameter','CompositeExtract'):
        return num.setdefault(v,'x%d'%len(num))
    a=args(m,x)
    t[0]+=1; t[1].append(v)
    if n in COM and len(a)==2:
        k=[shape(m,y,d-1) for y in a]
        if k[1]<k[0]: a=[a[1],a[0]]
    s=n
    if n in('UConvert','SConvert','FConvert','ConvertFToU','ConvertFToS','ConvertUToF','ConvertSToF'): s+=':'+kind(m,x[2][0])
    elif n in('FAdd','FMul','FSub','FDiv','Fma','IAdd','ISub','IMul','BitwiseAnd','BitwiseOr','BitwiseXor','ShiftLeftLogical','ShiftRightLogical'):
        q=kind(m,x[2][0]); s+='' if q in('f32','u32') else ':'+q
    if n in('GroupNonUniformBallot',): return s
    return s+'('+','.join(tree(m,y,d-1,num,t) if y[0]=='%' else y for y in a)+')'
def shape(m,v,d):
    if v in m.con: return '~'+cval(m,v)
    x=m.at.get(v)
    if not x or v in m.var: return 'x'
    if x[1]=='OpBitcast': return shape(m,x[2][1],d)
    n=opname(m,x)
    if d==0 or n in STOP or n.startswith(('Image','GroupNon','Atomic')) or n in('FunctionParameter','CompositeExtract'): return 'x'
    return n+'('+','.join(shape(m,y,d-1) if y[0]=='%' else y for y in args(m,x))+')'
def one(h):
    try: m=load(h)
    except Exception as e: return h,str(e)
    st,ms=W[h]; body=[x for x in m.ins if x[1] not in FREE]; n=len(body) or 1; w=ms/n
    bypass=collections.Counter(); byg=collections.Counter(); ops=collections.Counter(); T={}
    gs=collections.Counter(t.split(' ')[0] for t in m.G.values()); gn=sum(v for k,v in gs.items() if not k.startswith(('s_waitcnt','s_nop','v_nop','s_inst','s_clause','s_code')))
    for x in body:
        g=m.G.get(x[4],'-').split(' ')[0]; bypass[x[5]]+=1; byg[(g,x[5])]+=1; ops[opname(m,x)]+=1
    uses=collections.Counter(y for x in m.ins for y in x[2] if y[0]=='%')
    for x in body:
        if not x[0] or x[1] in('OpLoad','OpStore') or opname(m,x).startswith(('Image','GroupNon','Atomic')): continue
        for d in(1,2,3,4):
            t=[0,[]]; num={}; s=tree(m,x[0],d,num,t)
            if t[0]<1 or t[0]>14 or (d>1 and s==last): continue
            last=s; e=T.setdefault(s,[0,0,t[0]]); e[0]+=1; e[1]+=all(uses[v]==1 for v in t[1][1:])
    return h,(n,gn,dict(bypass),dict(byg),dict(ops),dict(gs),{k:v for k,v in T.items()})
if __name__=='__main__':
    H=[h for h in W if os.path.exists(D+'spv/'+h+'.map')]
    with Pool(int(sys.argv[1])) as p: res=dict(p.imap_unordered(one,H,4))
    bad=[h for h in res if isinstance(res[h],str)]; print('programs',len(H),'of',len(W),'ms %.2f of %.2f'%(sum(W[h][1] for h in H),sum(v[1] for v in W.values())),'failed',len(bad),[res[b] for b in bad[:3]])
    pickle.dump({h:v for h,v in res.items() if h not in bad},open(D+'census.pkl','wb'))
