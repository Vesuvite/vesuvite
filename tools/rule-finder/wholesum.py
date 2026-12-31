"""wholesum.py: what the rules change in whole programs in the shipped pipeline form: instructions and registers, by card time"""
import json; R='/opt/vesuvite-lab/parity-4090/rule-finder/'; W=json.load(open(R+'weights.json')); a=[json.loads(l) for l in open(R+'out/whole.jsonl')]; b=[r for r in a if 'all' in r]
warps=lambda r: 2048//max(8,(r+2+7)//8*8)  # register file of one part of the processor, in warps; the driver keeps two registers more than the listing shows
T=sum(W[r['h']][1] for r in b); print('%d programs, %.2f ms; %d with a rule'%(len(a),sum(W[r['h']][1] for r in a),len(b)))
f=[(r['all'][0]/r['today'][0]-1,W[r['h']][1],r) for r in b]; print('instructions, weighted by ms: %+.2f%%; ms held %.3f'%(100*sum(x*w for x,w,_ in f)/T,-sum(x*w for x,w,_ in f)))
f.sort(key=lambda q:q[0]*q[1]); print('most: '); [print('  %s %s %.3f ms %d -> %d instructions, %d -> %d registers %s'%(r['h'],W[r['h']][0],w,*[r[k][0] for k in('today','all')],*[r[k][1] for k in('today','all')],r['n_all'])) for x,w,r in f[:8]]
up=[(w,r) for _,w,r in f if r['all'][1]>r['today'][1]+2]; dn=[(w,r) for _,w,r in f if r['all'][1]<r['today'][1]-2]; print('registers up by more than 2: %d programs, %.2f ms; down: %d programs, %.2f ms'%(len(up),sum(w for w,_ in up),len(dn),sum(w for w,_ in dn)))
for w,r in sorted(up,key=lambda q:-q[0])[:12]: print('   up ',r['h'],'%.3f ms'%w,r['today'],r['all'],r['n_all'])
for w,r in sorted(dn,key=lambda q:-q[0])[:6]: print('   down ',r['h'],'%.3f ms'%w,r['today'],r['all'],r['n_all'])
