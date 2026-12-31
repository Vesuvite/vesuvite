# Shared helpers for vesuvite Linux build, setup, and launch scripts.
# Sourced by linux/build.sh, linux/setup.sh, and linux/run.sh.

readonly VESUVITE_OLD_NAME="larp" # the old name
readonly VESUVITE_OLD_ENV_PREFIX="${VESUVITE_OLD_NAME^^}_"

vesuvite_xdg_dir() {
  local val="$1" fallback="$2"
  if [[ -n "$val" && "$val" == /* ]]; then
    printf '%s\n' "$val"
  else
    printf '%s\n' "$fallback"
  fi
}

vesuvite_migrate_linux_env() {
  [[ -z "${VSV_LINUX_CONFIG:-}" ]] || return 0
  local cfg_home old_cfg new_cfg new_dir tmp_cfg old_pfx
  cfg_home="$(vesuvite_xdg_dir "${XDG_CONFIG_HOME:-}" "$HOME/.config")"
  old_cfg="$cfg_home/$VESUVITE_OLD_NAME/linux.env"
  new_cfg="$cfg_home/vesuvite/linux.env"
  [[ ! -e "$new_cfg" && ! -L "$new_cfg" ]] || return 0
  [[ -f "$old_cfg" ]] || return 0

  new_dir="$(dirname "$new_cfg")"
  mkdir -p "$new_dir"
  tmp_cfg="$(mktemp "$new_dir/.linux.env.copying-XXXXXX")"
  old_pfx="$VESUVITE_OLD_ENV_PREFIX"
  if ! sed -E \
    -e "/^[[:space:]]*#/b" \
    -e "s/^([[:space:]]*(export[[:space:]]+)?)${old_pfx}([A-Za-z0-9_]+\+?=)/\1VSV_\3/" \
    -e "s/\\\$${old_pfx}([A-Za-z0-9_]+)/\$VSV_\1/g" \
    -e "s/\\\$\\{${old_pfx}([A-Za-z0-9_]+)/\${VSV_\1/g" \
    "$old_cfg" > "$tmp_cfg"; then
    rm -f "$tmp_cfg"
    printf 'error: failed to copy %s to %s; copy it by hand or set VSV_LINUX_CONFIG.\n' "$old_cfg" "$new_cfg" >&2
    return 1
  fi
  if mv -n "$tmp_cfg" "$new_cfg" 2>/dev/null; then
    if [[ -e "$tmp_cfg" ]]; then
      rm -f "$tmp_cfg"
    else
      printf 'settings: copied and updated %s to %s (old %s file is unchanged and no longer read).\n' \
        "$old_cfg" "$new_cfg" "$VESUVITE_OLD_NAME" >&2
    fi
  elif [[ -e "$new_cfg" || -L "$new_cfg" ]]; then
    rm -f "$tmp_cfg"
  else
    rm -f "$tmp_cfg"
    printf 'error: failed to move %s into place at %s; copy it by hand or set VSV_LINUX_CONFIG.\n' \
      "$old_cfg" "$new_cfg" >&2
    return 1
  fi
}

vesuvite_warn_old_env() {
  local var suffix new_var
  while IFS= read -r var; do
    [[ -n "$var" ]] || continue
    suffix="${var#"$VESUVITE_OLD_ENV_PREFIX"}"
    [[ -n "$suffix" ]] || continue
    new_var="VSV_${suffix}"
    printf 'WARNING: %s is set, but this version reads %s: %s does nothing. Set %s instead.\n' \
      "$var" "$new_var" "$var" "$new_var" >&2
  done < <({ compgen -e "$VESUVITE_OLD_ENV_PREFIX" || true; } | LC_ALL=C sort)
}

vesuvite_unset_old_env() {
  local var
  while IFS= read -r var; do
    [[ -n "$var" ]] && unset "$var"
  done < <(compgen -e "$VESUVITE_OLD_ENV_PREFIX" || true)
}

vesuvite_repo_root() {
  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
  (cd "$script_dir/.." && pwd -P)
}

vesuvite_abspath() {
  local p="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p"
  elif command -v readlink >/dev/null 2>&1; then
    readlink -f "$p" 2>/dev/null || printf '%s\n' "$p"
  else
    printf '%s\n' "$p"
  fi
}

vesuvite_is_inside_repo() {
  local candidate repo
  candidate="$(vesuvite_abspath "$1")"
  repo="$(vesuvite_abspath "$2")"
  [[ "$candidate" == "$repo" || "$candidate" == "$repo/"* ]]
}

vesuvite_toolchain_channel() {
  local repo_root="$1"
  local file="$repo_root/rust-toolchain.toml"
  local channel=""
  if [[ -f "$file" ]]; then
    channel="$(sed -n 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$file" | head -n 1)"
  fi
  printf '%s\n' "${channel:-1.99.1}"
}

vesuvite_to_wine_path() {
  local abs
  abs="$(vesuvite_abspath "$1")"
  printf 'Z:%s\n' "${abs//\//\\}"
}

vesuvite_load_config() {
  local repo_root="$1"
  vesuvite_migrate_linux_env
  local cfg_home data_home cache_home
  cfg_home="$(vesuvite_xdg_dir "${XDG_CONFIG_HOME:-}" "$HOME/.config")"
  data_home="$(vesuvite_xdg_dir "${XDG_DATA_HOME:-}" "$HOME/.local/share")"
  cache_home="$(vesuvite_xdg_dir "${XDG_CACHE_HOME:-}" "$HOME/.cache")"
  local cfg="${VSV_LINUX_CONFIG:-$cfg_home/vesuvite/linux.env}"
  local -a saved_names=()
  local -A saved_vals=()
  local var

  # Preserve caller-provided environment overrides when sourcing linux.env defaults.
  while IFS= read -r var; do
    [[ -n "$var" ]] || continue
    if [[ -n "${!var+x}" ]]; then
      saved_names+=("$var")
      saved_vals["$var"]="${!var}"
    fi
  done < <(compgen -e VSV_ || true; printf '%s\n' WINEPREFIX PROTONPATH GAMEID)

  if [[ -f "$cfg" && "$cfg" != "/dev/null" ]]; then
    local allexport_was=0
    [[ $- == *a* ]] && allexport_was=1
    set -a
    # shellcheck source=/dev/null
    source "$cfg"
    if [[ "$allexport_was" -eq 0 ]]; then
      set +a
    fi
  fi

  for var in "${saved_names[@]}"; do
    export "$var=${saved_vals[$var]}"
  done

  if [[ -n "${VSV_HOME:-}" ]]; then
    VSV_LINUX_DATA="${VSV_LINUX_DATA:-$VSV_HOME}"
    VSV_LINUX_CACHE="${VSV_LINUX_CACHE:-$VSV_HOME/cache}"
  else
    VSV_LINUX_DATA="${VSV_LINUX_DATA:-$data_home/vesuvite}"
    VSV_LINUX_CACHE="${VSV_LINUX_CACHE:-$cache_home/vesuvite}"
  fi

  if vesuvite_is_inside_repo "$VSV_LINUX_DATA" "$repo_root"; then
    printf 'error: VSV_LINUX_DATA (%s) must be outside the vesuvite repo (%s) because of .vesuvite-root.\n' "$VSV_LINUX_DATA" "$repo_root" >&2
    return 1
  fi
  if vesuvite_is_inside_repo "$VSV_LINUX_CACHE" "$repo_root"; then
    printf 'error: VSV_LINUX_CACHE (%s) must be outside the vesuvite repo (%s) because of .vesuvite-root.\n' "$VSV_LINUX_CACHE" "$repo_root" >&2
    return 1
  fi

  export WINEPREFIX="${WINEPREFIX:-$VSV_LINUX_DATA/pfx}"
  if vesuvite_is_inside_repo "$WINEPREFIX" "$repo_root"; then
    printf 'error: WINEPREFIX (%s) must be outside the vesuvite repo (%s) because of .vesuvite-root.\n' "$WINEPREFIX" "$repo_root" >&2
    return 1
  fi

  export VSV_LINUX_DATA
  export VSV_LINUX_CACHE
  export VSV_LINUX_DLSS_DIR="${VSV_LINUX_DLSS_DIR:-$VSV_LINUX_DATA/dlss}"
  export VSV_LINUX_LOG="${VSV_LINUX_LOG:-$VSV_LINUX_DATA/play.log}"
}

vesuvite_find_proton() {
  if [[ -n "${PROTONPATH:-}" ]]; then
    if [[ -f "$PROTONPATH/proton" ]]; then
      printf '%s\n' "$PROTONPATH"
      return 0
    fi
    return 1
  fi

  local steam_roots=(
    "$HOME/.local/share/Steam"
    "$HOME/.steam/root"
    "$HOME/.steam/steam"
    "$HOME/.var/app/com.valvesoftware.Steam/.local/share/Steam"
  )
  local root cand
  for root in "${steam_roots[@]}"; do
    [[ -d "$root" ]] || continue
    cand="$root/steamapps/common/Proton - Experimental"
    if [[ -f "$cand/proton" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done

  for root in "${steam_roots[@]}"; do
    [[ -d "$root" ]] || continue
    while IFS= read -r cand; do
      if [[ -f "$cand/proton" ]]; then
        printf '%s\n' "$cand"
        return 0
      fi
    done < <(compgen -G "$root/steamapps/common/Proton *" 2>/dev/null | sort -r)

    while IFS= read -r cand; do
      if [[ -f "$cand/proton" ]]; then
        printf '%s\n' "$cand"
        return 0
      fi
    done < <(compgen -G "$root/compatibilitytools.d/GE-Proton*" 2>/dev/null | sort -r)
  done

  return 1
}

vesuvite_detect_gpu() {
  local override="${VSV_LINUX_GPU:-auto}"
  override="${override,,}"
  case "$override" in
    nvidia|amd)
      printf '%s\n' "$override"
      return 0
      ;;
  esac

  local vendor_file vendor has_nvidia=0 has_amd=0
  for vendor_file in /sys/class/drm/card*/device/vendor; do
    [[ -r "$vendor_file" ]] || continue
    vendor="$(<"$vendor_file")"
    vendor="${vendor,,}"
    case "$vendor" in
      0x10de) has_nvidia=1 ;;
      0x1002) has_amd=1 ;;
    esac
  done

  if [[ "$has_nvidia" -eq 1 ]]; then
    printf 'nvidia\n'
  elif [[ "$has_amd" -eq 1 ]]; then
    printf 'amd\n'
  else
    printf 'unknown\n'
  fi
}

vesuvite_wine_system32_dir() {
  printf '%s/pfx/drive_c/windows/system32\n' "$WINEPREFIX"
}

vesuvite_has_native_d3dcompiler() {
  local dll size
  dll="$(vesuvite_wine_system32_dir)/d3dcompiler_47.dll"
  [[ -f "$dll" ]] || return 1
  if command -v stat >/dev/null 2>&1; then
    size="$(stat -c '%s' "$dll" 2>/dev/null || echo 0)"
  else
    size="$(wc -c < "$dll" 2>/dev/null || echo 0)"
  fi
  [[ "$size" -ge 1000000 ]]
}

vesuvite_find_nvidia_wine_dir() {
  local dirs=(
    "/run/opengl-driver/lib/nvidia/wine"
    "/usr/lib/nvidia/wine"
    "/usr/lib64/nvidia/wine"
    "/usr/lib/x86_64-linux-gnu/nvidia/wine"
    "/usr/lib/x86_64-linux-gnu/GL/default/lib/nvidia/wine"
  )
  local d
  for d in "${dirs[@]}"; do
    if [[ -d "$d" ]]; then
      printf '%s\n' "$d"
      return 0
    fi
  done
  return 1
}

vesuvite_collect_pv_paths() {
  local -a raw_paths=()
  local item existing target parent

  if [[ -n "${PRESSURE_VESSEL_FILESYSTEMS_RW:-}" ]]; then
    IFS=':' read -r -a existing <<< "$PRESSURE_VESSEL_FILESYSTEMS_RW"
    raw_paths+=("${existing[@]}")
  fi

  for item in "$@"; do
    [[ -n "$item" ]] || continue
    if [[ -e "$item" ]]; then
      if [[ -L "$item" ]]; then
        target="$(realpath -e "$item" 2>/dev/null || true)"
        if [[ -n "$target" ]]; then
          parent="$target"
          [[ -f "$parent" ]] && parent="$(dirname "$parent")"
          raw_paths+=("$parent")
        fi
      fi
      parent="$(vesuvite_abspath "$item")"
      [[ -f "$parent" ]] && parent="$(dirname "$parent")"
      raw_paths+=("$parent")
    else
      raw_paths+=("$(vesuvite_abspath "$item")")
    fi
  done

  local -A seen=()
  local -a filtered=()
  local p
  for p in "${raw_paths[@]}"; do
    [[ -n "$p" && "$p" != *:* ]] || continue
    case "$p" in
      /|/home|/home/*|/tmp|/tmp/*|/usr|/usr/*|/var|/var/*|/etc|/etc/*|/run|/run/*|/dev|/dev/*|/proc|/proc/*|/sys|/sys/*|/nix|/nix/*)
        continue
        ;;
    esac
    if [[ -z "${seen[$p]:-}" ]]; then
      seen["$p"]=1
      filtered+=("$p")
    fi
  done

  local IFS=':'
  printf '%s\n' "${filtered[*]:-}"
}

vesuvite_reexec_in_nix() {
  local repo_root="$1"
  local script_path="$2"
  shift 2
  if [[ "${VSV_NO_NIX_AUTO:-0}" == "1" || "${VSV_IN_NIX_SHELL:-0}" == "1" ]]; then
    return 1
  fi
  if ! command -v nix >/dev/null 2>&1; then
    return 1
  fi
  export VSV_IN_NIX_SHELL=1
  exec nix develop "path:$repo_root" -c "$script_path" "$@"
}
