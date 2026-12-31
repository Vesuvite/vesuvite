#!/bin/bash
# next.sh <recording> <program>...: exports the programs, makes their variants, runs each all-rules module alone; then the single rules of each clean program in one turn. The address rule is never here.
T=$(cd "$(dirname "$0")" && pwd) || exit 1; cd /opt/vesuvite-lab/parity-4090/rule-finder; export REC=$1; shift
wait_ok() { until ../slow/guard.sh 2>/dev/null; do [ $? = 4 ] && { echo "XID"; exit 4; }; sleep 10; done; }
need=""; for h in "$@"; do [ -f mod/$h.today.spv ] || need="$need,$h"; done
[ -z "$need" ] || { wait_ok; TAG=exp-$REC LIMIT=900 ./run.sh export ${need#,}; }
for h in "$@"; do
  [ -f mod/$h.today.spv ] || { echo "$h not recorded complete"; continue; }
  (cd $T; nice -n 19 python3 variants.py /opt/vesuvite-lab/parity-4090/rule-finder/mod $h)
  [ -f mod/$h.all.spv ] && ! cmp -s mod/$h.all.spv mod/$h.today.spv || continue
  grep -q "alone-$h" done.list 2>/dev/null || { wait_ok; TAG=alone-$h ./run.sh run $h all 15; ../slow/guard.sh; [ $? = 4 ] && { echo "XID AFTER $h"; exit 4; }; [ -s out/alone-$h.jsonl ] && echo "alone-$h" >> done.list; }
  s=$(ls mod/$h.*.spv | grep -vE '\.(today|all|addr)\.spv' | sed -E "s/.*$h\.(.*)\.spv/\1/" | paste -sd,)
  if [ -n "$s" ] && grep -q "alone-$h" done.list && [ ! -s out/single-$h.jsonl ]; then wait_ok; TAG=single-$h ./run.sh run $h $s 15; ../slow/guard.sh; [ $? = 4 ] && { echo "XID AFTER singles of $h"; exit 4; }; fi
done
