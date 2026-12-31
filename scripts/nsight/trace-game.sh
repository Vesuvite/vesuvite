#!/usr/bin/env bash
# trace-game.sh [--after SECONDS] [--frames N] [--fresh] [--shaders] [--anyway]: trace the running game with Nsight and report what the card did
#   VESUVITE=<path to vesuvite>   the build to run
# SCENE=<file>: play that scene (docs/scenes.md); with VSV_HEADLESS=1 SDL_AUDIO_DRIVER=dummy and --after nobody has to be there
# --after: trace once by itself after that many seconds instead of on Enter     --fresh: copy the cache again
# --shaders: also collect shader code; the driver then rebuilds every pipeline on the first start (about 20 minutes, tens of GB)
# --anyway: start although the kernel log shows a card fault newer than the accepted one
set -eu
HERE=$(dirname "$(realpath "$0")"); P=/opt/vesuvite-lab/parity-4090
VESUVITE=${VESUVITE:-$P/build-cpu2/release/vesuvite}; GAME=${GAME:-$HOME/Downloads/torrents/GTA6.Xbox.v1.0.2.1-CYBERLEEK/game_scarlett_master.exe}
SRC=${SRC:-$HOME/.cache/vesuvite}; COPY=${COPY:-$HOME/.cache/vesuvite-trace}
# outside $P: pause-for-game.py stops programs that work there
OUT=${OUT:-/opt/vesuvite-lab/target/logs}/trace-$(date +%Y%m%d-%H%M%S)
NGFX=/opt/nsight-graphics/latest/host/linux-desktop-nomad-x64/ngfx; MARK=.made-by-trace-game
die() { echo "STOP: $*" >&2; exit 1; }
FRESH=; ARGS=(); FRAMES=2; NEED=20; ANYWAY=
while [ $# -gt 0 ]; do case $1 in
  --after) [[ ${2:-} =~ ^[0-9]+$ ]] || die "--after needs seconds"; ARGS+=(--delay "$2"); shift 2 ;;
  --frames) [[ ${2:-} =~ ^[1-5]$ ]] || die "--frames needs 1 to 5"; FRAMES=$2; shift 2 ;;
  --fresh) FRESH=1; shift ;; --shaders) NEED=60; ARGS+=(--shaders); shift ;; --anyway) ANYWAY=1; shift ;; *) die "unknown option $1" ;; esac; done
[ -z "${NS_SUBMITS:-}" ] || ARGS+=(--submits "$NS_SUBMITS") # for a test program that presents nothing
[ "$(id -u)" != 0 ] || die "start this as yourself, not with sudo"
[ -n "${DISPLAY:-}" ] || die "DISPLAY is not set: start this from a terminal on the desktop (without it the driver would treat the whole cache as cold)"
for f in "$VESUVITE" "$GAME" "$NGFX" "$P/pause-for-game.py" "$P/xid-baseline"; do [ -f "$f" ] || die "$f is missing"; done
for d in cache data; do [ -d "$SRC/$d" ] || die "$SRC/$d is missing"; done
! pgrep -x vesuvite > /dev/null || die "the game is already running"
faults() { journalctl -k -b --since "$1" --no-pager | grep -iE 'NVRM: Xid|amdgpu.*(timeout|reset|fault|wedged|device lost|hang)' || true; }
OLD=$(faults "$(cat "$P/xid-baseline")")
if [ -n "$OLD" ]; then echo "$OLD" | tail -3; [ -n "$ANYWAY" ] || die "the kernel log shows a new card fault. Tell the lead first, or add --anyway"; fi
gib() { df --output=avail -BG "$1" | tail -1 | tr -dc 0-9; }
fs() { findmnt -no UUID -T "$1"; }
HAVE=$(gib "$SRC"); [ "$HAVE" -ge "$NEED" ] || die "$HAVE GB free next to the cache, $NEED needed"
mkdir -p "$OUT"; [ "$(gib "$OUT")" -ge 10 ] || die "less than 10 GB free for the traces"
if [ -e "$COPY" ]; then
  [ -f "$COPY/$MARK" ] || [ -f "$COPY/$MARK-unfinished" ] || die "$COPY exists and was not made by this script"
  if [ -n "$FRESH" ] || [ ! -f "$COPY/$MARK" ]; then echo "Deleting the old copy $COPY"; rm -rf -- "${COPY:?}"; else echo "Using the cache copy made $(date -r "$COPY/$MARK" '+%d.%m. %H:%M') (--fresh makes a new one)"; fi
fi
if [ ! -e "$COPY" ]; then
  mkdir -p "$COPY"; touch "$COPY/$MARK-unfinished"
  [ "$(fs "$SRC")" = "$(fs "$COPY")" ] || die "$SRC and $COPY are on different filesystems, so a copy would take its full size"
  echo "Copying the cache ($(find "$SRC/cache" "$SRC/data" -type f | wc -l) files, sharing the disk space). Your real cache and saves are only read."
  t=$(date +%s); cp -a --reflink=always "$SRC/cache" "$SRC/data" "$COPY/" || die "the copy failed; nothing was started"
  mv "$COPY/$MARK-unfinished" "$COPY/$MARK"; echo "Copied in $(( $(date +%s) - t )) s"
fi
echo; echo "The game CLOSES when you finish. Saves from this session stay in the copy, not in your real save."
echo "Nsight needs one privilege for the card's counters, so sudo may ask for your password. The game itself runs as you."
sudo -n true 2> /dev/null || sudo -v
PAUSE=; trap '[ -z "$PAUSE" ] || { kill "$PAUSE" 2> /dev/null; wait "$PAUSE" 2> /dev/null; } || true' EXIT
trap : INT # Ctrl-C ends the game; the report is still made
exec 8>> "$P/gpu.turnstile" 9>> "$P/gpu.lock" # the same queue as gpu-turn.sh: holding the turnstile keeps new jobs from slipping past
if ! { flock -n -x 8 && flock -n -x 9; }; then
  echo "Waiting for a job on the card to end (5 minutes at most per job)."
  flock -w 2400 -x 8 && flock -w 1200 -x 9 || die "the card did not get free in time"
fi
flock -u 8; exec 8>&-
! pgrep -x vesuvite > /dev/null || die "the game was started elsewhere in the meantime"
python3 -u "$P/pause-for-game.py" 720 >> "$P/pause.log" 2>&1 9>&- & PAUSE=$!
mapfile -d '' -t ENVS < <(env -0 | grep -zvE '^(_|VSV_CACHE_DIR|VSV_DATA_DIR|VSV_PIPELINE_CACHE_DIR|VSV_NAMES|MCP_ERR|SUDO_[A-Z]*)=')
ENVS+=(VSV_CACHE_DIR="$COPY/cache" VSV_DATA_DIR="$COPY/data" VSV_NO_HOLD=1 VSV_NAMES=1 MCP_ERR="$OUT/mcp.err")
BEGAN=$(date '+%F %T'); cd "$OUT"; rc=0
sudo setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups --inh-caps=+perfmon --ambient-caps=+perfmon env -i "${ENVS[@]}" python3 -B "$HERE/trace_game.py" \
  --exempt pause-for-game --out "$OUT" --log "$OUT/game.log" --frames "$FRAMES" --watch "$COPY/cache/pipelines/pipeline-binaries" ${ARGS[@]+"${ARGS[@]}"} \
  -- "$VESUVITE" run --execute ${SCENE:+--scene "$SCENE"} "$GAME" 9>&- || rc=$?
flock -u 9; exec 9>&-; kill "$PAUSE" 2> /dev/null || true; wait "$PAUSE" 2> /dev/null || true; PAUSE=
NEW=$(faults "$BEGAN"); [ -z "$NEW" ] || { echo "WARNING: the kernel log shows card faults from this session ($(echo "$NEW" | wc -l) lines); tell the lead:"; echo "$NEW" | tail -3; }
MOMENTS=(); for s in "$OUT"/moment*-stalls.ngfx-gputrace; do m=${s%-stalls.ngfx-gputrace}; [ ! -f "$m-caches.ngfx-gputrace" ] || MOMENTS+=("$m"); done
[ ${#MOMENTS[@]} -gt 0 ] || die "no complete pair of traces, so there is no report (exit $rc); see $OUT"
cat > "$OUT/read.sh" <<R
#!/usr/bin/env bash
for m in $(printf '%q ' "${MOMENTS[@]}"); do echo "##### \${m##*/}"; python3 -B $(printf %q "$HERE/frame.py") "\$m" || echo "FAILED: \$m could not be read"; echo; done > $(printf %q "$OUT/report.part") 2>&1
mv $(printf %q "$OUT/report.part") $(printf %q "$OUT/report.txt")
R
S=$(python3 -B "$HERE/frame.py" --estimate "${MOMENTS[@]}") || die "the traces in $OUT cannot be read"
chmod +x "$OUT/read.sh"; setsid nohup "$OUT/read.sh" > /dev/null 2>&1 < /dev/null &
echo; echo "The game is closed. The report is being made in the background: about $(( S / 60 + 1 )) minute(s); you can close this terminal and use the card."
echo "It will be here: $OUT/report.txt"; echo "When you need no more traces, the cache copy can go: rm -rf $COPY"; exit $rc
