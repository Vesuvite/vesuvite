#!/usr/bin/env bash
# Builds vesuvite's 9 modules of AMD's FSR 3.1.4 upscaler: build.sh <folder>. The only list of passes and defines.
set -euo pipefail

die() { echo "fsr3/build.sh: $*" >&2; exit 1; }

[ $# -eq 1 ] || die "usage: build.sh <folder>"
[ -d "$1" ] || die "$1 is not a folder"
out=$(cd "$1" && pwd)
glslang=/usr/bin/glslangValidator
[ -x "$glslang" ] || die "shader compiler $glslang is not installed"

# Relative paths, so that no path of the building PC can reach a module.
cd "$(dirname "${BASH_SOURCE[0]}")"

option=-DFFX_FSR3UPSCALER_OPTION
common=(
  -V --target-env vulkan1.3 -S comp -Os
  -DFFX_GPU=1 -DFFX_GLSL=1 -DFFX_HALF=0
  -DFFX_SPD_NO_WAVE_OPERATIONS=1
  ${option}_UPSAMPLE_SAMPLERS_USE_DATA_HALF=0
  ${option}_ACCUMULATE_SAMPLERS_USE_DATA_HALF=0
  ${option}_REPROJECT_SAMPLERS_USE_DATA_HALF=1
  ${option}_POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0
  ${option}_UPSAMPLE_USE_LANCZOS_TYPE=2
  ${option}_REPROJECT_USE_LANCZOS_TYPE=0
  ${option}_HDR_COLOR_INPUT=1
  ${option}_LOW_RESOLUTION_MOTION_VECTORS=1
  ${option}_JITTERED_MOTION_VECTORS=0
  ${option}_INVERTED_DEPTH=1
  -Isdk/include/FidelityFX/gpu
  -Isdk/include/FidelityFX/gpu/fsr3upscaler
)

# glslang silently drops all but the first line of a "-P", so each line gets its own.
while IFS= read -r line || [ -n "$line" ]; do common+=("-P$line"); done < bounds.glsl
output=()
while IFS= read -r line || [ -n "$line" ]; do output+=("-P$line"); done < output.glsl
nan=()
while IFS= read -r line || [ -n "$line" ]; do nan+=("-P$line"); done < nan.glsl

module() {
  local name=$1 pass=$2 sharpening=$3
  shift 3
  "$glslang" "${common[@]}" "${option}_APPLY_SHARPENING=$sharpening" "$@" \
    -o "$out/$name.spv" "sdk/src/backends/vk/shaders/fsr3upscaler/ffx_fsr3upscaler_${pass}_pass.glsl" \
    || die "$name does not compile"
}

module prepare_inputs prepare_inputs 0 "${nan[@]}"
module luma_pyramid luma_pyramid 0
module shading_change_pyramid shading_change_pyramid 0 "${nan[@]}"
module shading_change shading_change 0
module prepare_reactivity prepare_reactivity 0 "${nan[@]}"
# AMD declares the luma history rgba8, but its image is RGBA16F.
module luma_instability luma_instability 0 -Drgba8=rgba16f "${nan[@]}"
module accumulate accumulate 0 "${output[@]}" "${nan[@]}"
module accumulate_sharp accumulate 1 "${nan[@]}"
module rcas rcas 0 "${output[@]}" "${nan[@]}"
