"""pairs.py <threads>: every pair of limits the median rule meets in our modules -> med3pairs.json"""
import sys, json, os, collections; from multiprocessing import Pool; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
R='/opt/vesuvite-lab/parity-4090/rule-finder/'; W=json.load(open(R+'weights.json'))
def one(h):
    import apply,ruleset; m=apply.Mod(R+f'spv/{h}.spv'); p,_,g,_=ruleset.S['med3']; c=collections.Counter()
    for l in m.lines:
        if l[1]=='OpExtInst' and l[2][2]=='NMax' and m.types.get(l[2][0])=='f':
            env={}
            if m.match(p,l[0],env): c[m.val[env['#lo']],m.val[env['#hi']]]+=1
    return h,c
if __name__=='__main__':
    c=collections.Counter(); ms=collections.Counter()
    with Pool(int(sys.argv[1])) as p:
        for h,q in p.imap_unordered(one,[h for h in W if os.path.exists(R+f'spv/{h}.spv')],8):
            for k,n in q.items(): c[k]+=n; ms[k]+=W[h][1]
    json.dump([[*k,n,ms[k]] for k,n in c.most_common()],open(R+'med3pairs.json','w')); import struct; f=lambda n: struct.unpack('<f',struct.pack('<I',n))[0]
    print(len(c),'pairs'); [print('  %g .. %g: %d sites, programs of %.2f ms'%(f(a),f(b),n,ms[a,b])) for (a,b),n in c.most_common(40)]
