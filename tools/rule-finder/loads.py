"""loads.py <programs> <threads>: loads from memory nobody writes: how many stand, how many repeat one in a dominating block, how many of the rest sit in a loop at an address made outside of it"""
import sys; from shapes import *
def L(h):
    m=load(h); c=Cfg(m); blk={}; num=lambda y: lead.get(y,y); lead={}; key=collections.defaultdict(list); n=[0,0,0,0]
    outer={}
    for b in c.rpo:
        for x in c.blocks[b]:
            if x[0]: blk[x[0]]=b
    loops={h_:{x for x in c.rpo if c.dom(h_,x) and not c.dom(c.merge[h_],x)} for h_ in c.merge}
    def inv(v,body,d=0):
        if v not in blk: return True
        if blk[v] not in body: return True
        x=m.at[v]
        if d>40 or not (pure(m,x) or x[1]=='OpLoad' and never_written(m,x[2][1])): return False
        return all(inv(y,body,d+1) for y in x[2] if y[0]=='%')
    for b in c.rpo:
        for x in c.blocks[b]:
            ro=x[1]=='OpLoad' and never_written(m,x[2][1]) in('table','address')
            if pure(m,x) or x[1]=='OpLoad' and never_written(m,x[2][1]):
                k=(x[1],tuple(num(y) for y in x[2])); hit=next((l for l,lb in key[k] if c.dom(lb,b)),None)
                if hit: lead[x[0]]=hit
                else: key[k].append((x[0],b))
                if ro:
                    n[0]+=1
                    if hit: n[1]+=1
                    else:
                        s=[q for q in loops.values() if b in q]
                        if s:
                            n[2]+=1
                            if any(all(inv(y,q) for y in x[2][1:2]) for q in s): n[3]+=1
    return h,n
if __name__=='__main__':
    H=[h for h in list(W)[:int(sys.argv[1])] if os.path.exists(D+'spv/'+h+'.spv')]
    with Pool(int(sys.argv[2])) as p: A=p.map(L,H,2)
    json.dump(dict(A),open(D+'loads.json','w')); T=sum(W[h][1] for h,_ in A); s=[sum(n[i] for _,n in A) for i in range(4)]
    print('%d programs, %.2f ms: loads %d, repeats %d, in loops %d, of them at a fixed address %d'%(len(A),T,*s))
    for name,i in(('repeats',1),('fixed address in a loop',3)):
        for lo in(1,10,30,100): q=[h for h,n in A if n[i]>=lo]; print('  %s >= %3d: %3d programs, %.2f ms'%(name,lo,len(q),sum(W[h][1] for h in q)))
    for h,n in A[:12]: print('  ',h,W[h][0],'%.3f ms'%W[h][1],n)
    for h,n in sorted(A,key=lambda a:-W[a[0]][1]*(a[1][1]+a[1][3])/max(1,a[1][0]))[:15]: print('  top',h,W[h][0],'%.3f ms'%W[h][1],n)
