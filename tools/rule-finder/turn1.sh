#!/bin/bash
# turn1.sh <program>...: the all-rules module of each program alone in its own exclusive turn, kernel log read before and after; stops at the first fault
cd /opt/vesuvite-lab/parity-4090/rule-finder
for h in "$@"; do
  until ../slow/guard.sh 2>/dev/null; do [ $? = 4 ] && { echo "Xid before $h"; exit 4; }; sleep 10; done
  TAG=alone-$h ./run.sh run $h all 15; ../slow/guard.sh || { rc=$?; [ $rc = 4 ] && { echo "XID AFTER $h"; exit 4; }; }
done
