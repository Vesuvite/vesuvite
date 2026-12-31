"""sassread.py: instructions and registers of a listing"""
import re
def count(p):
    seen = set(); n = r = 0
    for l in open(p):
        m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\w+ )?([A-Z][A-Z0-9_.]*)(.*?);', l)
        if not m: continue
        if m[1] in seen: break
        seen.add(m[1]); n += m[2] != 'NOP'; r = max([r] + [int(x) + 1 for x in re.findall(r'\bR(\d+)\b', m[3])])
    return [n, r]
