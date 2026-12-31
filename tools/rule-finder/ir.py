"""ir.py: a module as Python lists: ins = [result, op, operands, block, guest address, creating pass], entry function first; consts, types, decorations, console listing"""
import subprocess,json,re,os,pickle,collections
R='/opt/vesuvite-lab/parity-4090/'; D=R+'rule-finder/'; W=json.load(open(D+'weights.json'))
FREE={'OpBitcast','OpCompositeExtract','OpCompositeConstruct','OpSampledImage','OpLabel','OpBranch','OpSelectionMerge','OpLoopMerge','OpReturn','OpAccessChain','OpFNegate','OpVariable','OpUnreachable','OpCopyObject','OpUndef','OpImage','OpConvertUToPtr','OpPhi','OpVectorShuffle','OpFunctionParameter','OpFunction','OpFunctionEnd'}
def dis(path): return subprocess.run(['spirv-dis','--no-color','--raw-id',path],capture_output=True,text=True,check=True).stdout.split('\n')
class M: pass
def load(h,base=None):
    p=(base or D+'spv/')+h; m=M(); m.h=h; m.ty={}; m.con={}; m.dec=collections.defaultdict(set); m.var={}; m.ins=[]; m.at={}; m.ext={}; m.names={}; m.modes=[]
    rows=[]; body=False; fn=0
    for l in dis(p+'.spv'):
        l=l.strip()
        if not l or l[0]==';': continue
        t=l.split() if '"' not in l else re.findall(r'"[^"]*"|\S+',l)
        if len(t)>2 and t[1]=='=': r,o,a=t[0],t[2],t[3:]
        else: r,o,a=None,t[0],t[1:]
        rows.append((r,o,a))
    guest={}; G=[]
    if os.path.exists(p+'.map'):
        I=[]
        for l in open(p+'.map'):
            if l[0]=='G': _,a,t=l.rstrip('\n').split(' ',2); G.append((int(a,16),t))
            elif l[0]=='I':
                x=l.split(' '); I.append((x[3],x[4],x[6],x[7].strip()))
        if len(I)==len(rows): guest=dict(enumerate(I))
        else: print('map length differs',h,len(I),len(rows))
    m.G=dict(G); blk=None; m.blocks=collections.OrderedDict(); m.fn=[]; cur=None
    for i,(r,o,a) in enumerate(rows):
        if o=='OpFunction': cur=r; m.fn.append(r); body=True
        if not body:
            if o.startswith('OpType'): m.ty[r]=(o[6:],a)
            elif o.startswith(('OpConstant','OpSpecConstant')): m.con[r]=(o[2:],a)
            elif o=='OpVariable': m.var[r]=a
            elif o=='OpDecorate': m.dec[a[0]].add(' '.join(a[1:]))
            elif o=='OpExtInstImport': m.ext[r]=a[0]
            elif o in('OpExecutionMode','OpEntryPoint'): m.modes.append([o]+a[:4])
            m.at[r]=(r,o,a); continue
        if o=='OpLabel': blk=r; m.blocks[r]=[]
        g=guest.get(i); ad=None
        if g and g[2] not in('-',''):
            try: ad=int(g[2].split(',')[0],16)
            except ValueError: ad=None
        x=(r,o,a,blk,ad,g[3] if g else None,g[1] if g else None,cur); m.ins.append(x)
        if r: m.at[r]=x
        if blk and o not in('OpFunctionEnd','OpFunction'): m.blocks[blk].append(x)
    m.main=m.fn[0]; return m
def kind(m,t):
    x=m.ty.get(t)
    if not x: return '?'
    if x[0]=='Float': return 'f'+x[1][0]
    if x[0]=='Int': return 'u'+x[1][0]
    if x[0]=='Bool': return 'b'
    if x[0]=='Vector': return kind(m,x[1][0])+'x'+x[1][1]
    return x[0].lower()
def cval(m,c):
    o,a=m.con[c]; t=kind(m,a[0])
    if o=='ConstantTrue': return 'true'
    if o=='ConstantFalse': return 'false'
    if o=='Constant': return ('%#x'%(int(a[1])&0xffffffffffffffff) if t[0]=='u' and abs(int(a[1]))>255 else a[1])+('' if t[0]=='u' else 'f' if t=='f32' else 'h')
    if o=='ConstantNull': return '0'
    return o
def opname(m,x):
    o=x[1]
    if o=='OpExtInst': return x[2][2]
    return o[2:]
def args(m,x):
    o,a=x[1],x[2]
    if o=='OpExtInst': return a[3:]
    if o=='OpPhi': return a[1::2]
    if o in('OpStore',): return a[:2]
    return a[1:]
