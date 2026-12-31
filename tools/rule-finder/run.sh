#!/usr/bin/env bash
# run.sh export|run <program,...> [module names] [rounds]: other modules of recorded compute programs against today's, through the harness of commit 3e043c37f; rows go to out/<TAG>.jsonl
O=/opt/vesuvite-lab/parity-4090/rule-finder; S=/opt/vesuvite-lab/parity-4090; m=$1; tag=${TAG:-r}
cd "${VSV_REPLAY_TREE:?a checkout of commit 3e043c37f}/crates/vesuvite-gpu-vk" || exit 1
export VSV_LOOP_REPORT=1 VSV_CORPUS_PATH=$S/base/created-shaders.bin VSV_VEPROF_UNPINNED_MAX_GIB=4 RAYON_NUM_THREADS=2
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json VSV_ORACLE_VK_CACHE_DIR=$O/cache/vk __GL_SHADER_DISK_CACHE_PATH=$O/cache
export VSV_VEPROF_SWEEP=$(ls /opt/vesuvite-lab/target/logs/compute-capture${REC:-5}/*.veprof | head -1) VSV_VEPROF_ONLY=$2
export VSV_VEPROF_BLOB_DIR=$(dirname $VSV_VEPROF_SWEEP)/blobs
export VSV_VEPROF_MODULES=$O/${MODS:-mod} VSV_VEPROF_MODULES_OUT=$O/out/$tag.jsonl VSV_VEPROF_GPU_TURN=$S/gpu-turn.sh VSV_VEPROF_GPU_GUARD=$S/slow/guard.sh
[ -n "${3:-}" ] && export VSV_VEPROF_MODULES_NAMES=$3; [ -n "${4:-}" ] && export VSV_VEPROF_MODULES_ROUNDS=$4
[ $m = export ] && export VSV_VEPROF_MODULES_EXPORT=1; unset DISPLAY WAYLAND_DISPLAY
$S/slow/guard.sh || exit $?
nice -n 10 timeout -k 30 ${LIMIT:-3000} $O/bin/modules veprof_modules --exact --ignored --nocapture --test-threads=1 > $O/logs/$tag.log 2>&1; rc=$?
grep -E 'FAILED|NOT ADMITTED|panicked|differs|took' $O/logs/$tag.log | cut -c1-300; $S/slow/guard.sh; echo "$m $tag rc=$rc guard=$?"
