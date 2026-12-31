#!/usr/bin/env bash
# profile.sh <shader hash or full case id> [capture = head-inputs | capture-full-abc | capture-redesign] [tag]
set -u
HERE=$(dirname "$(realpath "$0")"); N=${NS_ROOT:-/opt/vesuvite-lab/parity-4090/nsight}; export NS_ROOT=$N
ID=$1; CAP=${2:-head-inputs}; TAG=${3:-$(printf %s "$ID" | tr -c 'a-zA-Z0-9.' _)}
for k in samples counters; do "$HERE/trace.sh" "$TAG-$k" "$CAP" "$ID" $k || exit $?; done
timeout 900 python3 "$HERE/analyze.py" "$TAG-samples" "$TAG-counters" > "$N/runs/$TAG.txt" || exit $?
python3 "$HERE/breakdown.py" "$TAG" --json "$N/runs/$TAG.json"; echo "details: $N/runs/$TAG.txt, JSON: $N/runs/$TAG.json"
