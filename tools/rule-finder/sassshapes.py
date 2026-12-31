"""sassshapes.py <sass dir> <threads>: waste in the driver's machine code that no tree shows, inside basic blocks: predicates kept in words, the same instruction on the same registers twice, moves by kind, values written and never read before the next write, traffic between uniform and vector registers"""
import sys; from sassmine import *
def shapes(a):
    h,p=a; I=read(p); n=len(I) or 1; R=collections.Counter(); tgt=set()
    for ad,g,o,x in I:
        if o.startswith(('BRA','BSSY','BRX')):
            for y in x:
                m=re.search(r'0x([0-9a-f]+)',y)
                if m: tgt.add(int(m[1],16))
    ver=collections.Counter(); seen={}; blk=0
    for ad,g,o,x in I:
        s=simp(o)
        if ad in tgt: seen={}; blk+=1
        if s.startswith('LOP3') and any(re.fullmatch(r'0x[0-9a-f]+',y) and bin(int(y,16)).count('1') in(1,31) for y in x):
            k=next(int(y,16) for y in x if re.fullmatch(r'0x[0-9a-f]+',y) and bin(int(y,16)).count('1') in(1,31))
            if bin(k).count('1')==31: R['predicate kept in a word: bit cleared']+=1
            elif g and '0xfc' in x: R['predicate kept in a word: bit set']+=1
            elif re.match(r'P\d',x[0]) and x[1]=='RZ': R['predicate kept in a word: bit tested']+=1
        if s in('P2R','R2P') or s.startswith(('P2R','R2P')): R['predicates moved as a word']+=1
        if s in('IMAD.MOV.U32','MOV') or s=='IMAD.U32' and x[1:3]==['RZ','RZ']:
            q=x[-1]; R['move '+('under a predicate, ' if g else '')+('of a number' if re.match(r'^-?(0x|\d|c\[)',q) else 'of zero' if q in('RZ','URZ') else 'uniform to vector' if q.startswith('UR') else 'of a register')]+=1
        if s=='CS2R' : R['two registers set to zero']+=1
        if s.startswith('R2UR'): R['vector to uniform']+=1
        if s.startswith(('BSSY','BSYNC')): R['reconvergence pair']+=1
        if s.startswith('PLOP3') and x.count('PT')+x.count('!PT')>=4: R['predicate copied or set']+=1
        regs=[(y,re.findall(r'U?[RP]\d+',y)) for y in x]
        nd=1
        dst=re.findall(r'U?[RP]\d+',x[0]) if x and not s.startswith(NODEF) else []
        key=(s,g,tuple(re.sub(r'(U?[RP]\d+)',lambda m:m[1]+'v%d'%ver[m[1]],y) for y in x[1:]),ver[g.lstrip('!')] if g else 0)
        if dst and not g and not s.startswith(('LDG','LDS','TEX','TLD','SHFL','VOTE','S2R','SULD','ATOM','IMAD.MOV','MOV','CS2R','LDC','LDL','R2UR')):
            if key in seen: R['same instruction again: '+s.split('.')[0]]+=1; R['same instruction again']+=1
            seen[key]=1
        if s.startswith(('LDG','TLD','TEX')) and not g:
            if key in seen: R['same load again: '+s.split('.')[0]]+=1
            seen[key]=1
        if s.startswith(('STG','ATOM','SUST','BAR','MEMBAR')): seen={k:v for k,v in seen.items() if not k[0].startswith('LDG')}
        for d in ([] if s.startswith(NODEF) else re.findall(r'\bU?[RP]\d+',' '.join(x[:2] if len(x)>1 and re.match(r'^U?P\d',x[1]) else x[:1]))):
            ver[d]+=1; m=re.match(r'(U?R)(\d+)',d)
            if m and s.startswith(WIDE):
                for j in range(1,4): ver[m[1]+str(int(m[2])+j)]+=1
        if s.startswith('BRA'): seen={}
    return h,n,R
if __name__=='__main__':
    d=sys.argv[1]; H=[f[:-5] for f in os.listdir(d) if re.match(r'^[0-9a-f]{16}\.sass$',f) and f[:-5] in W]
    with Pool(int(sys.argv[2])) as p: A=p.map(shapes,[(h,d+'/'+h+'.sass') for h in H],4)
    T=sum(W[h][1] for h,_,_ in A); w=collections.Counter(); c=collections.Counter(); s=collections.defaultdict(float)
    for h,n,R in A:
        for k,v in R.items(): w[k]+=W[h][1]*v/n; c[k]+=v; s[k]+=W[h][1]
    print('programs %d, %.2f ms'%(len(A),T))
    for k,v in w.most_common(60): print('%5.2f%% %7d in %5.1f ms | %s'%(100*v/T,c[k],s[k],k))
