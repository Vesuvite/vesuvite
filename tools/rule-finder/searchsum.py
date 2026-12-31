"""searchsum.py: the trees with a shorter form, by share of the instructions"""
import json; a = sorted((json.loads(l) for l in open('/opt/vesuvite-lab/parity-4090/rule-finder/out/search.jsonl')), key=lambda r: -r['share']); i = [r for r in a if r['inside']]
print(f"{len(a)} trees tried, {len(i)} inside the operations of the search, {sum(bool(r['cut']) for r in i)} not searched to the end, {sum(bool(r['forms']) for r in i)} with a shorter form")
for r in i:
    if r['forms']: print('%.3f%% sites %5d | %d -> %d | %s  =>  %s' % (r['share'], r['sites'], r['size'], r['forms'][0][0], r['tree'], '   or   '.join(e for _, e in r['forms'][:3])))
