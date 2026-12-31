#!/bin/bash
# sassall.sh <first> <last>: machine code of the weighted programs in order of ms, 10 at a time, resumable; two processes
cd /opt/vesuvite-lab/parity-4090/rule-finder
python3 -c "
import json,os,sys
W=list(json.load(open('weights.json')))[$1:$2]
for h in W:
    if os.path.exists(f'spv/{h}.spv') and not os.path.exists(f'sass/{h}.sass'): print(f'spv/{h}.spv')" | sed "s|^|$PWD/|" | xargs -r -n 10 -P ${P:-2} ./sass.sh $PWD/sass
