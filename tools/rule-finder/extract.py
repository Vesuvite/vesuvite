"""extract.py <threads>: our module, its source map and the console listing of every weighted program into spv/<hash>.{spv,map,isa}; errors into logs/extract.tsv"""
import json,os,re,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
R='/opt/vesuvite-lab/parity-4090/'; O=R+'rule-finder/spv/'; W=json.load(open(R+'rule-finder/weights.json'))
os.environ['RAYON_NUM_THREADS']='1'
def one(h):
    if os.path.exists(O+h+'.map'): return h,'have'
    why=''
    for c in ('base/created-shaders.bin','posfix/session.bin'):
        with tempfile.TemporaryDirectory(dir=O) as t:
            try: r=subprocess.run(['nice','-n','10',R+'rule-finder/bin/gate','inspect','--corpus',R+c,h,'--profile','0f','--float-contract','nv-observation','--robust-ssbo-loads','on','--export-spv',t,'--emit-map',t,'--disasm'],capture_output=True,text=True,timeout=400)
            except subprocess.TimeoutExpired: return h,'timeout'
            f=os.listdir(t); s=[x for x in f if x.endswith('.v2.spv')]; m=[x for x in f if x.endswith('.map')]
            if s and m:
                open(O+h+'.isa','w').write(r.stdout); os.replace(t+'/'+s[0],O+h+'.spv'); os.replace(t+'/'+m[0],O+h+'.map'); return h,'ok'
            why=(r.stdout+r.stderr).strip().split('\n')[-1][:200]
    return h,why
with ThreadPoolExecutor(int(sys.argv[1])) as p, open(R+'rule-finder/logs/extract.tsv','w') as o:
    for h,s in p.map(one,W): o.write(f'{h}\t{W[h][0]}\t{W[h][1]:.5f}\t{s}\n'); o.flush()
