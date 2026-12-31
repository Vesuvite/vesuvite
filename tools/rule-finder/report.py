"""report.py [trees per depth]: tables from census.pkl"""
import sys; from ir import *
C=pickle.load(open(D+'census.pkl','rb')); K=int(sys.argv[1]) if len(sys.argv)>1 else 40
T=sum(W[h][1] for h in C); print('programs %d, %.2f ms'%(len(C),T)); st=collections.Counter(); a=collections.Counter()
for h in C: st[W[h][0]]+=W[h][1]; a[W[h][0]]+=W[h][1]*C[h][0]/max(1,C[h][1])
print('ms',{k:round(v,2) for k,v in st.items()},'emitted non-free operations per console instruction',{k:round(a[k]/st[k],2) for k in st})
def agg(i,key=lambda k:k):
    w=collections.Counter(); c=collections.Counter(); s=collections.defaultdict(float)
    for h,v in C.items():
        q=collections.Counter()
        for k,n in v[i].items(): q[key(k)]+=n
        for k,n in q.items(): w[k]+=W[h][1]*n/v[0]; c[k]+=n; s[k]+=W[h][1]
    return w,c,s
def show(t,i,n,key=lambda k:k):
    w,c,s=agg(i,key); print('\n== '+t)
    for k,v in w.most_common(n): print('%5.2f%% ms-weighted  sites %7d  in %.1f ms | %s'%(100*v/T,c[k],s[k],k))
show('by creating pass',2,30)
show('operation mix',4,60)
# expansion: work per console opcode
w,c,s=agg(3,lambda k:k[0]); g=collections.Counter()
for h,v in C.items():
    for k,n in v[5].items(): g[k]+=W[h][1]*n/v[0]
print('\n== console opcode: share of emitted work, share that is more than one operation per console instruction, operations per instruction')
ex=sorted(((w[k]-g.get(k,0),k) for k in w),reverse=True)
for e,k in ex[:60]:
    p=collections.Counter()
    for h,v in C.items():
        for (o,q),n in v[3].items():
            if o==k: p[q]+=W[h][1]*n/v[0]
    print('%5.2f%% excess %5.2f%% x%.1f | %-28s %s'%(100*w[k]/T,100*e/T,w[k]/g[k] if g.get(k) else 0,k,' '.join('%s:%.2f'%(q.replace('post::','').replace('opt::',''),100*n/T) for q,n in p.most_common(5))))
for d in(1,):
    w=collections.Counter(); c=collections.Counter(); u=collections.Counter(); s=collections.defaultdict(float); N={}; sh=collections.Counter()
    for h,v in C.items():
        for k,(n,one,z) in v[6].items():
            w[k]+=W[h][1]*n*z/v[0]; c[k]+=n; u[k]+=one; s[k]+=W[h][1]; N[k]=z; sh[k]+=1
    for lo,hi in((2,2),(3,4),(5,7),(8,14)):
        print('\n== trees of %d-%d operations: share if every site counted alone | sites, single-use inside | programs | ms of them'%(lo,hi))
        for k,v in [x for x in w.most_common() if lo<=N[x[0]]<=hi and sh[x[0]]>=5][:K]: print('%5.2f%% %6d %3d%% %4d %5.1f | %s'%(100*v/T,c[k],100*u[k]/c[k],sh[k],s[k],k[:260]))
