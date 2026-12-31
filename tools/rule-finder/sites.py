"""sites.py <tree regex> [examples]: where a tree of the census comes from: console opcodes and creating passes, with example operand chains"""
import sys; from census import *
rx=re.compile(sys.argv[1]); K=int(sys.argv[2]) if len(sys.argv)>2 else 1
C=pickle.load(open(D+'census.pkl','rb')); H=[h for h in C if any(rx.fullmatch(k) for k in C[h][6])]; H.sort(key=lambda h:-W[h][1]); c=collections.Counter(); T=0; seen=0
for h in H[:60]:
    m=load(h); n=C[h][0]
    for x in m.ins:
        if not x[0] or x[1] in FREE|{'OpLoad'}: continue
        for d in(1,2,3,4):
            t=[0,[]]; s=tree(m,x[0],d,{},t)
            if rx.fullmatch(s):
                c[(m.G.get(x[4],'-').split(' ')[0],' '.join(dict.fromkeys(str(m.at[v][5]).replace('post::','') for v in t[1])))]+=W[h][1]/n*100*t[0]; seen+=1
                if K>0:
                    K-=1; print(h,m.G.get(x[4])); [print('   ',v,m.at[v][1],[cval(m,y) if y in m.con else y for y in m.at[v][2]],m.at[v][5],m.G.get(m.at[v][4])) for v in t[1]]
                break
print(len(H),'programs,',seen,'sites in the first 60'); T=sum(W[h][1] for h in C)
for k,v in c.most_common(14): print('  %.3f%% %s'%(v/T,k))
