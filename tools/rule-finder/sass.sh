#!/bin/bash
# sass.sh <out dir> <spv>...: the driver's machine code of each module into <out dir>/<name>.sass. Compile only, nothing is submitted.
O=/opt/vesuvite-lab/parity-4090/rule-finder; out=$1; shift; d=$(mktemp -d $O/t/sass.XXXX); for f in "$@"; do cp $f $d/; done
cd "$(dirname "$0")/../../crates/vesuvite-gpu-vk" || exit 1; unset DISPLAY WAYLAND_DISPLAY
export VK_DRIVER_FILES=$(ls /usr/share/vulkan/icd.d/nvidia_icd*.json | head -1)
VSV_SASS_DIR=$d VSV_NVDISASM=/opt/vesuvite-lab/parity-4090/rule-finder/nvd/dl/cuda_nvdisasm-linux-x86_64-13.0.85-archive/bin/nvdisasm __GL_SHADER_DISK_CACHE=0 nice -n 10 timeout -k 20 ${LIMIT:-900} $O/bin/nv_sass_dump dump_sass --exact --ignored --nocapture > $d.log 2>&1; rc=$?
mv $d/*.sass $out/ 2>/dev/null; [ $rc = 0 ] || { grep SASS_START $d.log | tail -1; tail -3 $d.log | cut -c1-300; }; n=$(ls $out | wc -l); rm -rf $d $d.log; echo "rc=$rc have=$n"; exit $rc
