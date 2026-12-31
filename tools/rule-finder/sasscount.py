import sys,re; from sassmine import read
for p in sys.argv[1:]:
    I=read(p); r=max([int(x) for _,_,_,a in I for y in a for x in re.findall(r'\bR(\d+)\b',y)] or [0])+1; print('%-46s %6d instructions %4d registers'%(p.split('/')[-1],len(I),r))
