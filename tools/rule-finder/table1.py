"""table1.py <threads> [cache]: the step 1 table. Named patterns are counted in the driver's machine code; 'goes' is how many instructions a site loses with the better form, counted on isolated forms (forms.py).
ms held = card ms of each program x instructions that would go / all its instructions, summed and scaled from the disassembled programs to all shader time."""
import sys; sys.path.insert(0,'/opt/vesuvite-lab/parity-4090/rule-finder'); from sassmine import *
F=r'1\.175494350822287508e-38'
# name, regexes on the tree of a root instruction, instructions today, that go, better form, who / how sure
P=[
('Console multiply where zero wins: compare and select',[r'FSEL\(.*,0,FSETP\.GEU\(\|.*\|,'+F+r'\)\)',r'FSEL\(.*,x\d+,FSETP\.GEU\(\|.*\|,'+F+r'\)\)'],2,2,'the card\'s own zero-wins multiply','known, tested apart'),
('Denormals flushed again: compare and x*0',[r'FMUL@!FSETP\.GEU\(\|.*\|,'+F+r'\)\(0,.*',r'FSEL\(.*,FMUL\(0,.*\),FSETP\.GEU\(\|.*'],3,3,'nothing: the card has flushed','tf-native-1'),
('Order of -0 and +0 in min and max',[r'FSEL\(FMNMX\(0,.*\),0,FSETP\.NEU\(.*,0\)\)',r'LOP3\.LUT@!FSETP\.NEU\(.*',r'FSEL\(.*,FMNMX\(0,.*\),!FSETP\.NEU\(.*,0\)\)'],2,2,'plain min and max','tf-native-1'),
('Float to unsigned, saturated by hand',[r'SEL\(F2I\.U32\.TRUNC\.NTZ\(.*\),0xffffffff,!?FSETP\.GE\(.*4\.294967296.*'],5,4,'one conversion','PROVEN 2^32'),
('Float to signed, saturated by hand',[r'SEL\(F2I\.TRUNC\.NTZ\(.*\),0x7fffffff,!?FSETP\.GE\(.*2\.147483648.*'],7,6,'one conversion','PROVEN 2^32'),
('Half to float with integers',[r'FMUL@!LOP3\.LUT\(0,.*,0x1f,0,0xc0\)\(I2FP\.F32\.U32\(.*5\.96046.*'],12,9,'unpack behind a zero the driver cannot see','PROVEN 2^32, NaN payload by site'),
('Normalized integer: division in three steps',[r'FFMA\(FFMA\(FMUL\(.*\),-(32767|255|65535|1023|511|127|63|31).*'],3,1,'fma(a, c1, a*c2)','PROVEN all formats'),
('Descriptor address: 32-bit slot, sign extended',[r'IADD3\.X\(SHF\.R\.S32\.HI\(0,0x1f,LEA\(.*0x1402000,0x4\)\),c,0,.*'],4,2,'records with an address, or a 64-bit index','record interface'),
('The same in uniform registers',[r'UIADD3\.X\(USHF\.R\.S32\.HI\(0,0x1f,ULEA\(.*0x1402000.*'],4,2,'as above','record interface'),
('Table entry checked: slot below 0x1fffff',[r'IMAD\.SHL\.U32\(IMNMX\.U32\(.*,0x1fffff\),0x4,0\)'],2,2,'table layout frozen, no limit needed','record interface'),
('Table bound: slot or 0x7ffff',[r'LEA\(SEL\(.*,0x7ffff,.*\),0x1402000,0x4\)'],2,1,'null entry in the table','record interface'),
('Root table header: tag 0xb7a00000 and length',[r'.*-0x48600000.*'],3,3,'proven once at bind time','record interface'),
('Table pointer, 64-bit add with a select',[r'IMAD\.X\(0,0,x\d+,IADD3\(x\d+,SEL\(.*\),0\)\)'],3,2,'wide unchecked load','record interface'),
('Buffer read word by word: offset +4, +8, +12 checked each',[r'ISETP\.GE\.U32\(IADD3\((IMAD\.SHL\.U32\(.*|x\d+),0x[48c],0\),x\d+\)'],2,2,'one wide load, one check','tf-native-1 (wide loads)'),
('Buffer offset: >>2, limit by select, <<2',[r'IMAD\.SHL\.U32\(SEL\(.*0x3ffffff8.*\),0x4,0\)'],2,1,'keep the byte offset','tf-native-1 (literal offsets)'),
('Buffer check: offset or 0xffffffe0',[r'ISETP\.GE\.U32\(SEL\(.*0xffffffe0.*'],2,1,'min(x, limit-s)+s','PROVEN Z3'),
('Load address: base + (index, or all ones when out of range)',[r'IMAD\.IADD\(x\d+,0x1,SEL\(IMAD\.X\(.*0xffffffff.*'],3,2,'checked wide load','record interface'),
('Lane bit out of a mask: ballot, shift, and',[r'LOP3\.LUT\(VOTE\.ANY\(.*\),.*0xc0\)'],2,2,'the boolean itself','thread form'),
('Moves under a vote of the warp',[r'IMAD\.MOV\.U32@!?VOTE\.ANY\(\)\(.*'],1,1,'plain branch','thread form'),
('Lane bit test 1<<lane',[r'SHF\.L\.W\.U32\.HI\(0,.*,0x1\)'],1,1,'the boolean itself','thread form'),
('Point sample: size of the level, at least 1',[r'USEL\(USHF\.R\.U32\.HI\(0,ULOP3\.LUT\(.*0xf.*,0x1,!UISETP\.LT\.U32\(.*'],5,2,'umax; the half texel step folded into the add','likely, exact (power of two)'),
('Point sample: null view test',[r'USEL\(.*,0x1,UISETP\.NE\.U32\(.*,-0x1\)\)'],2,1,'min over the level count','to check'),
('1/x corrected by one Newton step',[r'FFMA@!FSETP\.EQ\.OR\(\|.*\+INF.*'],4,0,'none found: the console\'s 1/x is matched this way','no rule'),
('Normalize: rsq of a dot product',[r'MUFU\.RSQ\(FFMA\(.*'],2,0,'already best','no rule'),
('Snorm: lower limit before the conversion',[r'I2FP\.F32\.S32\(IMNMX\(.*-0x7fff\)\)'],2,0,'limit after scaling costs the same','no rule'),
('Median with constant limits: four min and max',[r'FMNMX\(FMNMX\(x\d+,([^()]*)\),FMNMX\(FMNMX\(x\d+,\1\),.*\)\)',r'FMNMX\(FMNMX\(FMNMX\(x\d+,([^()]*)\),[^()]*\),FMNMX\(x\d+,\1\)\)'],4,2,'min(max(x, lo), hi)','PROVEN Z3'),
('sin and cos: polynomial',[r'FFMA\(FFMA\(.*(76\.70|42\.02|81\.60).*'],5,0,'the bits of the console need it','no rule'),
('Sign swapped by a select: vcc ? -a : a',[r'FSEL\(-(FADD\.SAT.*|x\d+),(\1)?.*,FSETP\.GT\(.*,-'+F+r'.*'],2,0,'a ^ (c<<31) is as long','no rule'),
]
def one(a): return a[0],mine(*a)
if __name__=='__main__':
    d='/opt/vesuvite-lab/parity-4090/rule-finder/'; c=d+'sassmine.pkl'
    if len(sys.argv)<3:
        H=[h for h in W if os.path.exists(d+'sass/'+h+'.sass')]
        with Pool(int(sys.argv[1])) as p: pickle.dump(dict(p.imap_unordered(one,[(h,d+'sass/'+h+'.sass') for h in H],2)),open(c,'wb'))
    C=pickle.load(open(c,'rb')); T=sum(W[h][1] for h in C); ALL=sum(v[1] for v in W.values()); out=[]
    heads=collections.defaultdict(list)
    for i,p in enumerate(P):
        for q in p[1]: heads[re.match(r'(?:[A-Z0-9_a-z]|\\\.)*',q)[0].replace('\\','')].append((i,re.compile(q)))
    memo={}
    def which(k):
        if k not in memo:
            r=re.split(r'[(@]',k,maxsplit=1)[0]; memo[k]=sorted({i for h in ('',r) for i,q in heads.get(h,()) if q.fullmatch(k)})
        return memo[k]
    hit=collections.defaultdict(lambda:collections.defaultdict(collections.Counter)); at={}
    for h,(n,regs,ops,t) in C.items():
        for k,(cnt,z,ad) in t.items():
            for i in which(k): hit[i][h][z]+=cnt; at.setdefault((i,h),ad)
    for i,p in enumerate(P):
        sites=pr=0; ms=held=share=0.0; ex=[]
        for h,best in hit[i].items():
            n=C[h][0]; s=max(best.values()); sites+=s; pr+=1; ms+=W[h][1]; share+=W[h][1]*s*p[2]/n; held+=W[h][1]*s*p[3]/n
            if len(ex)<2: ex.append('%s+%#x'%(h[:8],at[i,h]))
        out.append((held*ALL/T,share/T*100,sites,pr,ms*ALL/T,p,ex))
    out.sort(key=lambda x:-x[0]); print('programs disassembled %d of %d, %.2f of %.2f ms'%(len(C),len(W),T,ALL))
    for i,(held,share,sites,pr,ms,p,ex) in enumerate(out): print('| %d | %s | %d | %d | %.1f | %d -> %d | %.2f | %s | %s | %s |'%(i+1,p[0],sites,pr,ms,p[2],p[2]-p[3],held,p[4],p[5],', '.join(ex)))
