#!/usr/bin/env bash
# the traced program: the replay bench, or any other command after --
[ "${1:-}" = -- ] && { shift; exec "$@"; }
cd "$NS_CRATE" && exec "$NS_BIN" veprof_replay_bench --exact --ignored --nocapture --test-threads=1 > "$NS_OUT/target.log" 2>&1
