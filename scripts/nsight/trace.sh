#!/usr/bin/env bash
# trace.sh <run> <capture> <case or hash> <samples|counters>: one GPU Trace of the replay bench on the RTX 4090, alone on the card (gpu-turn.sh time)
# env: START (submits before the trace), SUBMITS (traced), MAXMS, ITERS, LIMIT (s), EXTRA (KEY=VAL lines for the target),
#      NS_CMD (trace this command instead of the bench), NS_AS_ROOT=1 (run as root instead of as the calling user with CAP_PERFMON)
set -u
# two Nsight sessions at once fill the kernel log with Xid 13, so a run is always exclusive
[ -n "${NS_TURN:-}" ] || NS_TURN=1 exec /opt/vesuvite-lab/parity-4090/gpu-turn.sh time "$(realpath "$0")" "$@"
HERE=$(dirname "$(realpath "$0")"); REPO=$(realpath "$HERE/../.."); P=/opt/vesuvite-lab/parity-4090
N=${NS_ROOT:-$P/nsight}; G=$P/slow/guard.sh; NGFX=/opt/nsight-graphics/latest/host/linux-desktop-nomad-x64/ngfx
RUN=$1 CAP=$2 ONLY=$3 KIND=$4; OUT=$N/runs/$RUN; BIN=${NS_BIN:-$N/bin/bench}
[ "$KIND" = samples ] || [ "$KIND" = counters ] || { echo "kind must be samples or counters, got $KIND" >&2; exit 2; }
[ -n "${NS_CMD:-}" ] || [ -x "$BIN" ] || { echo "no bench binary at $BIN; see README.md" >&2; exit 2; }
mkdir -p "$OUT" "$N/home/run" "$N/vkcache" "$N/glcache"; chmod 700 "$N/vkcache"; rm -f "$OUT"/target.log "$OUT"/*.ngfx-gputrace
E=(HOME="$N/home" XDG_RUNTIME_DIR="$N/home/run" TMPDIR="$N/home" PATH=/usr/bin:/bin LANG=C.UTF-8 QT_QPA_PLATFORM=offscreen NV_AGORA_FORCE_BREAKPAD=-1 NVIDIA_PROCESS_INJECTION_CRASH_REPORTING=0
 VK_LOADER_DRIVERS_SELECT='*nvidia*' NS_OUT="$OUT" NS_BIN="$BIN" NS_CRATE="$REPO/crates/vesuvite-gpu-vk"
 VSV_LOOP_REPORT=1 VSV_CORPUS_PATH=$P/base/created-shaders.bin VSV_VEPROF_UNPINNED_MAX_GIB=8 RAYON_NUM_THREADS=8
 VSV_ORACLE_VK_CACHE_DIR="$N/vkcache" __GL_SHADER_DISK_CACHE_PATH="$N/glcache"
 VSV_VEPROF_SWEEP=/opt/vesuvite-lab/target/logs/$CAP.veprof VSV_VEPROF_ONLY="$ONLY"
 VSV_VEPROF_BENCH=1 VSV_VEPROF_BENCH_ITERS="${ITERS:-1000}" VSV_VEPROF_BENCH_COLD_L2=0 VSV_VEPROF_BENCH_JSON="$OUT/bench.json")
[ -z "${EXTRA:-}" ] || { mapfile -t X <<< "$EXTRA"; E+=("${X[@]}"); }
A=(--activity "GPU Trace Profiler" "--platform=Linux (x86_64)" --exe "$HERE/target.sh" --dir "$OUT" --output-dir "$OUT"
 --start-after-submits "${START:-400}" --limit-to-submits "${SUBMITS:-60}" --max-duration-ms "${MAXMS:-400}"
 --architecture Ada --metric-set-name "Top-Level Triage" --set-gpu-clocks unaltered --collect-screenshot 0 --time-every-action
 --no-timeout --trace-timeout 120)
[ -z "${NS_CMD:-}" ] || A+=(--args "-- $NS_CMD")
[ "$KIND" = counters ] || A+=(--real-time-shader-profiler)
AS=(sudo -n); [ -n "${NS_AS_ROOT:-}" ] || AS+=(setpriv "--reuid=$(id -u)" "--regid=$(id -g)" --init-groups --inh-caps=+perfmon --ambient-caps=+perfmon)
$G || exit $?; T0=$(date +%s)
timeout -k 10 "${LIMIT:-150}" "${AS[@]}" env -i "${E[@]}" "$NGFX" "${A[@]}" > "$OUT/ngfx.log" 2>&1; rc=$?
for p in $(pgrep -f "^$BIN veprof_replay_bench"); do sudo -n kill "$p"; done
sudo -n chown -R "$(id -u):$(id -g)" "$OUT" "$N/home" "$N/vkcache" "$N/glcache"
$G; g=$?; t=$(find "$OUT" -name '*.ngfx-gputrace' | head -1); echo "$RUN rc=$rc held=$(( $(date +%s) - T0 ))s guard=$g ${t:-NO TRACE}"
[ -n "$t" ] || { tail -n 5 "$OUT/ngfx.log" >&2; exit 8; }
exit $(( rc ? rc : g ))
