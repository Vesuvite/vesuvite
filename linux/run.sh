#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SCRIPT_PATH="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/common.sh"

REPO_ROOT="$(vesuvite_repo_root)"
vesuvite_load_config "$REPO_ROOT"

USE_WINE=0
DRY_RUN=0
RUN_SETUP=0
NO_TAIL=0
PRINT_ENV=0
PROFILE="release"
GAME_ARG=""
PASS_ARGS=()

usage() {
  cat <<'EOF'
Usage: linux/run.sh [options] [game_exe_or_dir] [-- extra vesuvite args...]

Launch an Xbox Series title via native Linux vesuvite (Vulkan 1.4, default) or Proton/Wine (--wine).

Options:
  --wine, --proton         Run Windows vesuvite.exe inside Proton (umu-run) instead of native Linux
  --dry-run                Prepare without passing --execute to vesuvite
  --setup                  Run linux/setup.sh before launching (--wine mode)
  --profile <name>         Binary profile: release (default), diag, or tracy
  --gpu <auto|nvidia|amd>  Override GPU vendor detection
  --scene <file>           Run a scene script (docs/scenes.md); your own save is only read
  --flight[=route]         Fly the camera along a route and write a page of times (docs/scenes.md)
  --headless               Run a scene or flight without a window, on a private copy of the shader cache
  --scene-save <which>     Save a scene or flight starts from: pinned (default) or fresh
  --no-tail                Do not stream play.log to stdout while running (--wine mode)
  --print-env              Print resolved environment and command, then exit
  -h, --help               Show this help message
EOF
}

ORIG_ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wine|--proton)
      USE_WINE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --setup)
      RUN_SETUP=1
      shift
      ;;
    --profile)
      if [[ $# -lt 2 ]]; then
        printf 'error: --profile requires an argument.\n' >&2
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    --gpu)
      if [[ $# -lt 2 ]]; then
        printf 'error: --gpu requires auto, nvidia, or amd.\n' >&2
        exit 1
      fi
      export VSV_LINUX_GPU="$2"
      shift 2
      ;;
    --scene|--scene-save)
      if [[ $# -lt 2 ]]; then
        printf 'error: %s requires an argument.\n' "$1" >&2
        exit 1
      fi
      PASS_ARGS+=("$1" "$2")
      shift 2
      ;;
    --no-tail)
      NO_TAIL=1
      shift
      ;;
    --print-env)
      PRINT_ENV=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASS_ARGS+=("$@")
      break
      ;;
    -*)
      PASS_ARGS+=("$1")
      shift
      ;;
    *)
      if [[ -z "$GAME_ARG" ]]; then
        GAME_ARG="$1"
      else
        PASS_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

case "$PROFILE" in
  release|diag|tracy) ;;
  *)
    printf 'error: invalid profile "%s" (expected release, diag, or tracy).\n' "$PROFILE" >&2
    exit 1
    ;;
esac

if [[ "$USE_WINE" -eq 1 ]]; then
  vesuvite_warn_old_env
  vesuvite_unset_old_env
fi

GAME_INPUT="${GAME_ARG:-${VSV_GAME_EXE:-}}"
if [[ -z "$GAME_INPUT" ]]; then
  printf 'error: no game executable specified.\n' >&2
  printf 'Pass /path/to/game_scarlett_master.exe or set VSV_GAME_EXE in ~/.config/vesuvite/linux.env.\n' >&2
  exit 1
fi

if [[ -d "$GAME_INPUT" ]]; then
  if [[ -f "$GAME_INPUT/game_scarlett_master.exe" ]]; then
    GAME_EXE="$GAME_INPUT/game_scarlett_master.exe"
  elif [[ -f "$GAME_INPUT/game/game_scarlett_master.exe" ]]; then
    GAME_EXE="$GAME_INPUT/game/game_scarlett_master.exe"
  else
    printf 'error: could not find game_scarlett_master.exe inside directory "%s".\n' "$GAME_INPUT" >&2
    exit 1
  fi
else
  GAME_EXE="$GAME_INPUT"
fi

if [[ ! -f "$GAME_EXE" ]]; then
  printf 'error: game executable not found: %s\n' "$GAME_EXE" >&2
  exit 1
fi
GAME_EXE="$(vesuvite_abspath "$GAME_EXE")"
GAME_DIR="$(dirname "$GAME_EXE")"

if [[ -n "${VSV_RESOLUTION:-}" ]]; then
  printf 'warning: VSV_RESOLUTION=%s is set; Xbox Series X builds allocate a fixed 64 MiB 4K backbuffer arena and can assert on lower resolutions.\n' "$VSV_RESOLUTION" >&2
fi

GPU_VENDOR="$(vesuvite_detect_gpu)"
CPUS="$(nproc 2>/dev/null || echo 8)"
PRELOAD_DEFAULT="$(( (CPUS * 3) / 4 ))"
[[ "$PRELOAD_DEFAULT" -lt 4 ]] && PRELOAD_DEFAULT=4
[[ "$PRELOAD_DEFAULT" -gt 18 ]] && PRELOAD_DEFAULT=18

DSTORAGE_DEFAULT="$(( (CPUS * 2) / 3 ))"
[[ "$DSTORAGE_DEFAULT" -lt 4 ]] && DSTORAGE_DEFAULT=4
[[ "$DSTORAGE_DEFAULT" -gt 16 ]] && DSTORAGE_DEFAULT=16

export VSV_FRAME_RATE="${VSV_FRAME_RATE:-60}"
export VSV_PRELOAD_THREADS="${VSV_PRELOAD_THREADS:-$PRELOAD_DEFAULT}"
export VSV_DSTORAGE_WORKERS="${VSV_DSTORAGE_WORKERS:-$DSTORAGE_DEFAULT}"
export VSV_DSTORAGE_STAGING_MB="${VSV_DSTORAGE_STAGING_MB:-128}"
export VSV_DSTORAGE_CACHE_GB="${VSV_DSTORAGE_CACHE_GB:-64}"

if [[ "$USE_WINE" -eq 0 ]]; then
  VSV_BIN="$REPO_ROOT/target/$PROFILE/vesuvite"
  if [[ "$PRINT_ENV" -eq 0 && ! -x "$VSV_BIN" ]]; then
    printf 'error: native vesuvite binary not found at %s\n' "$VSV_BIN" >&2
    printf 'Build it first with: %s/build.sh%s\n' "$SCRIPT_DIR" "$([[ "$PROFILE" == "release" ]] || printf ' --%s' "$PROFILE")" >&2
    exit 1
  fi

  export VSV_CACHE_DIR="${VSV_CACHE_DIR:-$VSV_LINUX_CACHE}"
  export VSV_DATA_DIR="${VSV_DATA_DIR:-$VSV_LINUX_DATA/data}"

  SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv"
  if [[ "$PROFILE" == "diag" && -d "$REPO_ROOT/target/shader-replace-spv-diag" ]]; then
    SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv-diag"
  fi
  if [[ -d "$SHADER_REPLACE_DIR" && -z "${VSV_SHADER_REPLACE:-}" ]]; then
    export VSV_SHADER_REPLACE="$SHADER_REPLACE_DIR"
  fi

  case "$GPU_VENDOR" in
    nvidia)
      export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
      export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-3758096384}"
      export __GL_SHADER_DISK_CACHE_PATH="${__GL_SHADER_DISK_CACHE_PATH:-$VSV_CACHE_DIR/gl-shader-cache}"
      ;;
    amd)
      export AMD_VULKAN_ICD="${AMD_VULKAN_ICD:-RADV}"
      ;;
  esac

  RUN_ARGS=("run")
  if [[ "$DRY_RUN" -eq 1 && " ${PASS_ARGS[*]} " =~ \ --(scene|flight)[\ =] ]]; then
    printf 'error: --scene and --flight start the title; leave out --dry-run.\n' >&2
    exit 1
  fi
  if [[ "$DRY_RUN" -eq 0 ]]; then
    RUN_ARGS+=("--execute")
  fi
  RUN_ARGS+=("$GAME_EXE" "${PASS_ARGS[@]}")

  if [[ "$PRINT_ENV" -eq 1 ]]; then
    cat <<EOF
Mode:                         native
GPU vendor:                   $GPU_VENDOR
VSV_BIN:                     $VSV_BIN
GAME_EXE:                     $GAME_EXE
VSV_CACHE_DIR:               $VSV_CACHE_DIR
VSV_DATA_DIR:                $VSV_DATA_DIR
VSV_SHADER_REPLACE:          ${VSV_SHADER_REPLACE:-}
VSV_PRELOAD_THREADS:         $VSV_PRELOAD_THREADS
VSV_DSTORAGE_WORKERS:        $VSV_DSTORAGE_WORKERS
Command:                      $VSV_BIN ${RUN_ARGS[*]}
EOF
    exit 0
  fi

  mkdir -p "$VSV_DATA_DIR" "$VSV_CACHE_DIR"
  if [[ -n "${__GL_SHADER_DISK_CACHE_PATH:-}" ]]; then
    mkdir -p "$__GL_SHADER_DISK_CACHE_PATH"
  fi

  # The log goes to the terminal and to play.log; the one of the start before stays as play.previous.log.
  if [[ "$DRY_RUN" -eq 0 ]]; then
    PREVIOUS_LOG="${VSV_LINUX_LOG%.log}.previous.log"
    # A plain file only: opening a pipe nobody reads would keep the game from starting.
    if { command -v tee && [[ ! -e "$VSV_LINUX_LOG" || -f "$VSV_LINUX_LOG" ]] && mkdir -p "$(dirname "$VSV_LINUX_LOG")" \
      && { [[ ! -f "$VSV_LINUX_LOG" ]] || mv -fT "$VSV_LINUX_LOG" "$PREVIOUS_LOG"; } \
      && : > "$VSV_LINUX_LOG"; } >/dev/null 2>&1; then
      # tee ends when the game has closed its output, not at Ctrl+C or with the terminal: the last lines count most.
      exec "$VSV_BIN" "${RUN_ARGS[@]}" > >(trap '' HUP INT TERM; exec tee -i "$VSV_LINUX_LOG") 2>&1
    fi
    printf 'warning: there is no log of this run: %s cannot be written.\n' "$VSV_LINUX_LOG" >&2 || true
  fi

  exec "$VSV_BIN" "${RUN_ARGS[@]}"
fi

if [[ "$RUN_SETUP" -eq 1 && "$PRINT_ENV" -eq 0 ]]; then
  "$SCRIPT_DIR/setup.sh"
fi

if [[ "$PRINT_ENV" -eq 0 ]] && ! command -v umu-run >/dev/null 2>&1; then
  vesuvite_reexec_in_nix "$REPO_ROOT" "$SCRIPT_PATH" "${ORIG_ARGS[@]}" || true
  printf 'error: umu-run is required to launch vesuvite under Proton.\n' >&2
  printf 'Install umu-launcher or run: nix develop "path:%s"\n' "$REPO_ROOT" >&2
  exit 1
fi

VSV_EXE="$REPO_ROOT/target/x86_64-pc-windows-msvc/$PROFILE/vesuvite.exe"
if [[ "$PRINT_ENV" -eq 0 && ! -f "$VSV_EXE" ]]; then
  printf 'error: vesuvite.exe not found at %s\n' "$VSV_EXE" >&2
  printf 'Build it first with: %s/build.sh --windows%s\n' "$SCRIPT_DIR" "$([[ "$PROFILE" == "release" ]] || printf ' --%s' "$PROFILE")" >&2
  exit 1
fi

PROTON_DIR="$(vesuvite_find_proton || true)"
if [[ "$PRINT_ENV" -eq 0 && -z "$PROTON_DIR" ]]; then
  printf 'error: no Steam Proton installation found. Set PROTONPATH=/path/to/proton.\n' >&2
  exit 1
fi

if [[ ! -f "$WINEPREFIX/pfx/system.reg" ]]; then
  printf 'warning: Proton prefix %s is not initialized yet; run %s/setup.sh first for best results.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
elif ! vesuvite_has_native_d3dcompiler; then
  printf 'warning: native d3dcompiler_47.dll is not installed in %s/pfx; host ray tracing will stay disabled until %s/setup.sh runs.\n' "$WINEPREFIX" "$SCRIPT_DIR" >&2
fi

export GAMEID="${GAMEID:-umu-default}"
export PROTONPATH="$PROTON_DIR"
export VKD3D_CONFIG="${VKD3D_CONFIG:-pipeline_library_app_cache}"

export VSV_CACHE_DIR="${VSV_CACHE_DIR:-$(vesuvite_to_wine_path "$VSV_LINUX_CACHE")}"
export VSV_DATA_DIR="${VSV_DATA_DIR:-$(vesuvite_to_wine_path "$VSV_LINUX_DATA/data")}"

SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv"
if [[ "$PROFILE" == "diag" && -d "$REPO_ROOT/target/shader-replace-spv-diag" ]]; then
  SHADER_REPLACE_DIR="$REPO_ROOT/target/shader-replace-spv-diag"
fi
if [[ -d "$SHADER_REPLACE_DIR" && -z "${VSV_SHADER_REPLACE:-}" ]]; then
  export VSV_SHADER_REPLACE
  VSV_SHADER_REPLACE="$(vesuvite_to_wine_path "$SHADER_REPLACE_DIR")"
fi

dlss_symlinks=()
case "$GPU_VENDOR" in
  nvidia)
    export PROTON_FORCE_NVAPI="${PROTON_FORCE_NVAPI:-1}"
    export VKD3D_FILTER_DEVICE_NAME="${VKD3D_FILTER_DEVICE_NAME:-NVIDIA}"
    export DXVK_FILTER_DEVICE_NAME="${DXVK_FILTER_DEVICE_NAME:-NVIDIA}"
    export __GL_SHADER_DISK_CACHE="${__GL_SHADER_DISK_CACHE:-1}"
    export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-3758096384}"
    export __GL_SHADER_DISK_CACHE_PATH="${__GL_SHADER_DISK_CACHE_PATH:-$VSV_LINUX_CACHE/gl-shader-cache}"

    if [[ -e "$VSV_LINUX_DLSS_DIR/nvngx_dlss.dll" ]]; then
      export VSV_DLSS_PATH="${VSV_DLSS_PATH:-$(vesuvite_to_wine_path "$VSV_LINUX_DLSS_DIR")}"
      export VSV_UPSCALER="${VSV_UPSCALER:-dlss}"
      export VSV_UPSCALER_SCALE="${VSV_UPSCALER_SCALE:-balanced}"
      export VSV_REFLEX="${VSV_REFLEX:-boost}"
      dlss_symlinks+=("$VSV_LINUX_DLSS_DIR/nvngx_dlss.dll")
      if [[ -e "$VSV_LINUX_DLSS_DIR/nvngx_dlssg.dll" ]]; then
        dlss_symlinks+=("$VSV_LINUX_DLSS_DIR/nvngx_dlssg.dll")
      fi
      if [[ -e "$VSV_LINUX_DLSS_DIR/nvngx_dlssd.dll" ]]; then
        dlss_symlinks+=("$VSV_LINUX_DLSS_DIR/nvngx_dlssd.dll")
      fi
    fi
    ;;
  amd)
    export AMD_VULKAN_ICD="${AMD_VULKAN_ICD:-RADV}"
    ;;
esac

PV_RW="$(vesuvite_collect_pv_paths \
  "$REPO_ROOT" \
  "$GAME_DIR" \
  "$VSV_LINUX_DATA" \
  "$VSV_LINUX_CACHE" \
  "$WINEPREFIX" \
  "$VSV_LINUX_DLSS_DIR" \
  "${dlss_symlinks[@]}")"
if [[ -n "$PV_RW" ]]; then
  export PRESSURE_VESSEL_FILESYSTEMS_RW="$PV_RW"
fi

VSV_EXE_WIN="$(vesuvite_to_wine_path "$VSV_EXE")"
GAME_EXE_WIN="$(vesuvite_to_wine_path "$GAME_EXE")"
LOG_WIN="$(vesuvite_to_wine_path "$VSV_LINUX_LOG")"

RUN_ARGS=("run" "$GAME_EXE_WIN")
if [[ "$DRY_RUN" -eq 0 ]]; then
  RUN_ARGS+=("--execute")
fi
RUN_ARGS+=("${PASS_ARGS[@]}")

if [[ "$PRINT_ENV" -eq 1 ]]; then
  cat <<EOF
GPU vendor:                   $GPU_VENDOR
PROTONPATH:                   $PROTONPATH
WINEPREFIX:                   $WINEPREFIX
VSV_LINUX_DATA:              $VSV_LINUX_DATA
VSV_LINUX_CACHE:             $VSV_LINUX_CACHE
PRESSURE_VESSEL_FILESYSTEMS_RW=${PRESSURE_VESSEL_FILESYSTEMS_RW:-}
VSV_CACHE_DIR:               $VSV_CACHE_DIR
VSV_DATA_DIR:                $VSV_DATA_DIR
VSV_SHADER_REPLACE:          ${VSV_SHADER_REPLACE:-}
VSV_DLSS_PATH:               ${VSV_DLSS_PATH:-}
VSV_UPSCALER:                ${VSV_UPSCALER:-}
VSV_UPSCALER_SCALE:          ${VSV_UPSCALER_SCALE:-}
VSV_FRAME_GENERATION:        ${VSV_FRAME_GENERATION:-}
VSV_FRAME_GENERATOR:         ${VSV_FRAME_GENERATOR:-}
VSV_REFLEX:                  ${VSV_REFLEX:-}
VSV_DISPLAY_MODE:            ${VSV_DISPLAY_MODE:-}
VSV_PRELOAD_THREADS:         $VSV_PRELOAD_THREADS
VSV_DSTORAGE_WORKERS:        $VSV_DSTORAGE_WORKERS
VSV_EXE_WIN:                 $VSV_EXE_WIN
GAME_EXE_WIN:                 $GAME_EXE_WIN
LOG_WIN:                      $LOG_WIN
EOF
  exit 0
fi

mkdir -p "$(dirname "$VSV_LINUX_LOG")" "$VSV_LINUX_DATA/data" "$VSV_LINUX_CACHE/gl-shader-cache"
: > "$VSV_LINUX_LOG"

BATCH_ARGS=()
for arg in "${RUN_ARGS[@]}"; do
  # Quote any argument that contains spaces for cmd.exe.
  if [[ "$arg" == *[[:space:]]* ]]; then
    BATCH_ARGS+=("\"$arg\"")
  else
    BATCH_ARGS+=("$arg")
  fi
done

BATCH_FILE="$(mktemp -p "$VSV_LINUX_CACHE" vesuvite-launch.XXXXXX.cmd)"
BATCH_WIN="$(vesuvite_to_wine_path "$BATCH_FILE")"

cat > "$BATCH_FILE" <<EOF
@echo off
"$VSV_EXE_WIN" ${BATCH_ARGS[*]} > "$LOG_WIN" 2>&1
set VSV_RC=%ERRORLEVEL%
echo [vesuvite exited with code %VSV_RC%] >> "$LOG_WIN"
exit /b %VSV_RC%
EOF

TAIL_PID=""
cleanup() {
  if [[ -n "$TAIL_PID" ]]; then
    kill "$TAIL_PID" 2>/dev/null || true
    wait "$TAIL_PID" 2>/dev/null || true
  fi
  rm -f "$BATCH_FILE"
}
trap cleanup EXIT

if [[ "$NO_TAIL" -eq 0 ]]; then
  tail -n +1 -f "$VSV_LINUX_LOG" &
  TAIL_PID=$!
fi

set +e
umu-run cmd /c "$BATCH_WIN"
UMU_RC=$?
set -e

sleep 0.2
VSV_RC="$(sed -n 's/^\[vesuvite exited with code \([0-9-]*\)\].*/\1/p' "$VSV_LINUX_LOG" | tail -n 1 | tr -d '\r')"

if [[ "$UMU_RC" -ne 0 ]]; then
  exit "$UMU_RC"
fi
if [[ -n "$VSV_RC" && "$VSV_RC" -ne 0 ]]; then
  exit "$VSV_RC"
fi
