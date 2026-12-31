# card_step.sh   To be sourced, first of all (also from a function), by a script that runs a test program on a real card. It starts nothing by itself. Tests: scripts/test_card_step.sh (stubs only).
#
#   . scripts/card_step.sh; card_nvidia 0000:01:00.0        parameters may be set BEHIND this line only
#   card_device && card_program <program> <commit> <sha256> || exit 64        outside and inside the turn
#   card_turn "$0" --inside <args>                          waits for the turn of gpu-turn.sh and calls this script again inside it
#   --inside)  card_supervised <new out folder> <function> <args>; exit
# and in <function>:  card_env <out>; card_start test <log> NAME=value <args> && card_wait test 90 30; card_watched "after the test"; [ "${CARD_RC[test]}" = 0 ]
#
# Exit codes: 0 all in order; 64 refused, nothing started; 75 nothing started, ask for the turn again; 99 STOPPED was written or is there; else red.
# THE END. No signal is ever sent to a test. The frame makes the file named in CARD_STOP_FILE; the program looks for it before each submission, submits nothing more, finishes its waits and ends with 86.
# It declares that by the text "card_step channel 1" in it; without that card_program refuses. A program that does not end is not killed: the lock and gpu.held stay, and that is said loudly.
# THE LOCK. The supervisor lives in a process group of its own, so the time limit of gpu-turn.sh ends the front script and not it. It takes gpu.turnstile inside the turn, without waiting, or gives the turn
# back (75). All takers of gpu-turn.sh pass the turnstile first, so none can stand between the turn's end and the supervisor's own gpu.lock; and the turn never waits for the supervisor, so there is no circle.
# The programs started here have both files open: the locks live as long as the last of them, even if the supervisor is killed; and gpu.held, written before the first start, is then left behind.
#
# LIMITS, written down and not built:
# - A program that ends by itself with work under way: only the program can prevent that (card_test.rs waits for the card first). A reaped process is no proof that the card is idle.
# - A descendant that leaves its group AND closes the lock's files is not seen. The kill of a whole control group and the out-of-memory killer end everything at once; gpu.held is left.
# - The recovery action is asked before and after a step, not in it; in it there is the kernel log alone. What journald never received nobody here can see.
# - Which card Vulkan takes is not asked: there is one driver file, and one card at that driver. The program's file could be exchanged between its digest and its start, some milliseconds.
# - Whatever stops jobs on this PC while the game runs (SIGSTOP) stops the supervisor's looks and its time limits too; the locks and gpu.held stay as they are.
# - A game that looks at gpu.held once can start just before a step does. Waiting in the line of gpu-turn.sh has no limit; it holds nothing.

while read -r _ _ _card_name; do unset -f "$_card_name"; done < <(declare -Fx)   # an exported function could stand in for any command below
unalias -a; unset LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT BASH_ENV ENV PYTHONPATH PYTHONSTARTUP; export PATH=/usr/bin
for _card_name in $(compgen -v CARD_); do
  echo "!!! IGNORED: $_card_name='${!_card_name}' was in the environment. Nothing inherited changes a card step." >&2; unset "$_card_name"
done
unset _card_name
: "${BASH_MONOSECONDS:?card_step.sh needs bash 5.3}"

CARD_VESUVITE=/opt/vesuvite-lab
CARD_STOPPED=$CARD_VESUVITE/records/framegen-swapchain/STOPPED   # one for all scripts
CARD_TURNS=$CARD_VESUVITE                                       # gpu-turn.sh, gpu.lock, gpu.turnstile and gpu.held
CARD_JOURNAL=(journalctl --no-pager)
CARD_SYSFS=/sys
CARD_MOST=170                                               # seconds for a whole step, below the 180 of the turn
CARD_WATCH=10 CARD_HEALTH_LIMIT=20 CARD_BACK=-10min CARD_ALSO=   # CARD_ALSO: a function asked at every look; not 0 is a stop
CARD_SIGNS_NVIDIA='^MESSAGE=.*(NVRM: Xid|NVRM: .*(fallen off the bus|GPU recovery action))'
CARD_SIGNS_AMD='^MESSAGE=.*amdgpu.*(ring .* timeout|GPU reset|GPU recovery|page fault|VM_L2_PROTECTION_FAULT|\*ERROR\*|device lost|wedged)'   # from the driver's texts, not seen here
CARD_GAPS='^MESSAGE=.*(Missed [0-9]+ kernel messages|Suppressed [0-9]+ messages from kernel)'
CARD_CHANNEL='card_step channel 1'
CARD_BOOT=$(cat /proc/sys/kernel/random/boot_id)
CARD_WHY='' CARD_OUT='' CARD_STREAM='' CARD_TURN_PID='' CARD_SUP='' CARD_SINCE='' CARD_END='' CARD_FILE='' CARD_COMMIT='' CARD_DIGEST='' CARD_LEFT='' CARD_ENV=()
declare -gA CARD_PID=() CARD_RC=() CARD_WHAT=()

# The parameters of an NVIDIA card. Another maker's script sets the same names.
card_nvidia() { # <PCI address>
  CARD_PCI=$1 CARD_KMOD=nvidia CARD_ICD=/usr/share/vulkan/icd.d/nvidia_icd.json CARD_SIGNS=$CARD_SIGNS_NVIDIA
  CARD_HEALTH=(nvidia-smi -q -i "$1")
  CARD_HEALTH_NAMES="^GPU 0000$1\$" CARD_HEALTH_LINE='^ *GPU Recovery Action *:' CARD_HEALTHY='^ *GPU Recovery Action *: None *$'
}

card_says() { # one line with the wall clock and the monotonic clock of the kernel log, read together, here and in the file steps
  python3 -SIc 'import sys, time
line = "STEP %.6f mono %.6f %s" % (time.time(), time.monotonic(), sys.argv[1]); open(sys.argv[2], "a").write(line + "\n"); print(line, flush=True)' "$*" "$CARD_OUT/steps" || echo "STEP WITHOUT A CLOCK $*"; }
card_refuse() { echo "REFUSED: $*" >&2; return 64; }

card_stop() { # writes STOPPED and looks whether it is there; nothing starts any more
  CARD_WHY=${CARD_WHY:-$1}; card_says "STOP: $1"; echo "STOP: $1" >&2
  [ -e "$CARD_STOPPED" ] || echo "$(date '+%d %b %T') $1" > "$CARD_STOPPED"
  [ -s "$CARD_STOPPED" ] || echo "!!! STOPPED COULD NOT BE WRITTEN: $CARD_STOPPED. gpu.held stays instead. Tell the lead, let nobody have the card." >&2
  return 1; }

card_device() { # the only card of its driver, at its address; asks the PCI bus of the kernel, not the card
  local d at=() driver
  for d in "$CARD_SYSFS"/bus/pci/devices/*; do
    [[ $(cat "$d/class" 2>/dev/null) == 0x03* ]] || continue
    driver=$(readlink -f "$d/driver"); [ "${driver##*/}" = "$CARD_KMOD" ] && at+=("${d##*/}")
  done
  [ ${#at[@]} = 1 ] && [ "${at[0]}" = "$CARD_PCI" ] || { card_refuse "wanted $CARD_PCI alone at the driver $CARD_KMOD, there is: ${at[*]:-none}"; return; }
  [[ $CARD_ICD != *:* && -f $CARD_ICD ]] || { card_refuse "not one driver file: $CARD_ICD"; return; }
  echo "device $CARD_PCI, driver $CARD_KMOD $(cat "$CARD_SYSFS/module/$CARD_KMOD/version" 2>/dev/null || echo 'of unknown version'), $CARD_ICD"; }

card_program() { # <program> <commit> <sha256>, both as a reader passed them; the file COMMIT lies beside the program. card_start starts this file and no other.
  CARD_FILE=''
  [[ $2 =~ ^[0-9a-f]{40}$ && $3 =~ ^[0-9a-f]{64}$ ]] || { card_refuse "no program has been read for this script (commit or digest empty)"; return; }
  [[ $(readlink -f "$1") != */DO-NOT-RUN* ]] || { card_refuse "a planted fault never runs on the card"; return; }
  [ "$(cat "${1%/*}/COMMIT" 2>/dev/null)" = "$2" ] || { card_refuse "$1 is not of commit $2"; return; }
  [ "$(timeout -k 2 60 sha256sum < "$1")" = "$3  -" ] || { card_refuse "not the program that was read: $1"; return; }
  grep -qaF "$CARD_CHANNEL" "$1" || { card_refuse "$1 does not know how it is asked to end ($CARD_CHANNEL)"; return; }
  CARD_FILE=$1 CARD_COMMIT=$2 CARD_DIGEST=$3; }

card_env() { # <out folder>: CARD_ENV starts a program with nothing inherited, folders of its own, one driver file and no implicit layer. A script that needs a layer or a display adds it here: CARD_ENV+=(..)
  mkdir -p "$1"/{home,tmp,run} && chmod 700 "$1/run" || return 64
  CARD_ENV=(env -i PATH=/usr/bin LANG=C.UTF-8 USER=tester USERNAME=tester HOME="$1/home" TMPDIR="$1/tmp" XDG_RUNTIME_DIR="$1/run" XDG_CACHE_HOME="$1/home/.cache" XDG_DATA_HOME="$1/home/.local/share"
    XDG_CONFIG_HOME="$1/home/.config" VK_DRIVER_FILES="$CARD_ICD" VK_ICD_FILENAMES="$CARD_ICD" VK_LOADER_LAYERS_DISABLE='~implicit~'); }

card_alive() { [[ $'\n'$(jobs -rp; jobs -sp)$'\n' == *$'\n'"$1"$'\n'* ]]; }   # a child of this shell that has not been reaped
card_locked() { [ "/proc/$1/fd/9" -ef "$CARD_TURNS/gpu.lock" ] && grep -q 'FLOCK.*WRITE' "/proc/$1/fdinfo/9" 2>/dev/null; }

card_holds() { # nobody else can have the card: the turnstile is ours, and the lock is the turn's or already ours
  local me=$BASHPID
  [ "/proc/$me/fd/8" -ef "$CARD_TURNS/gpu.turnstile" ] && grep -q 'FLOCK.*WRITE' "/proc/$me/fdinfo/8" && { card_locked "$CARD_TURN_PID" || card_locked "$me"; }; }

card_scan() { # <when> <file>: no sign and no gap in it; what cannot be read is a stop
  local line rc; line=$(grep -aE -m1 "$CARD_SIGNS" "$2"); rc=$?
  [ $rc != 0 ] || { card_stop "$1: $line"; return 1; }
  [ $rc = 1 ] && { line=$(grep -aE -m1 "$CARD_GAPS" "$2"); rc=$?; [ $rc != 0 ] || { card_stop "$1: the kernel log has a gap: $line"; return 1; }; }
  [ $rc = 1 ] || { card_stop "$1: the kernel log cannot be read"; return 1; }; }

card_look() { # <when>: every guard once. 0 = go on.
  [ -z "$CARD_WHY" ] || return 1
  card_scan "$1" "$CARD_OUT/kernel.log" || return 1
  card_alive "$CARD_STREAM" || { card_stop "$1: the stream of the kernel log has ended"; return 1; }
  [ ! -e "$CARD_STOPPED" ] || { card_stop "$1: STOPPED is there: $(head -1 "$CARD_STOPPED")"; return 1; }
  [ ! -e "$CARD_OUT/over" ] && [ -d "/proc/$$" ] || { card_stop "$1: the turn's time was over"; return 1; }
  [ "$BASH_MONOSECONDS" -lt "$CARD_END" ] || { card_stop "$1: the whole step is not through after $CARD_MOST s"; return 1; }
  card_holds || { sleep 0.5; card_holds; } || { card_stop "$1: the lock is lost"; return 1; }   # half a second: the turn's lock goes over to ours
  [ -z "$CARD_ALSO" ] || "$CARD_ALSO" || { card_stop "$1: $CARD_ALSO says no"; return 1; }; }

card_log_begins() { # the stream runs, and its first record is the place asked for, before anything is started
  local i o=$CARD_OUT fields=(-o export --output-fields=MESSAGE,_TRANSPORT,_SOURCE_MONOTONIC_TIMESTAMP _TRANSPORT=kernel + SYSLOG_IDENTIFIER=systemd-journald)
  timeout -k 2 10 "${CARD_JOURNAL[@]}" -b -n 1 --show-cursor -o cat _TRANSPORT=kernel > "$o/place" 2>&1 || { card_stop "the place in the kernel log cannot be read"; return 1; }
  CARD_PLACE=$(sed -n 's/^-- cursor: //p' "$o/place"); [ -n "$CARD_PLACE" ] || { card_stop "no place in the kernel log"; return 1; }
  CARD_LOG=("${CARD_JOURNAL[@]}" --cursor="$CARD_PLACE" "${fields[@]}")
  setpriv --pdeathsig TERM "${CARD_LOG[@]}" -f --no-tail > "$o/kernel.log" 2> "$o/kernel.err" 8>&- 9>&- & CARD_STREAM=$!
  for ((i = 0; i < 50; i++)); do [ -s "$o/kernel.log" ] && break; sleep 0.1; done
  [ "$(head -1 "$o/kernel.log" | tr -d '\0')" = "__CURSOR=$CARD_PLACE" ] || { card_stop "the place in the kernel log is gone"; return 1; }
  timeout -k 2 10 "${CARD_JOURNAL[@]}" --since "$CARD_BACK" "${fields[@]}" > "$o/before.log" 2>&1 || { card_stop "the time before cannot be read in the kernel log"; return 1; }
  card_scan "in the time before the start ($CARD_BACK)" "$o/before.log"; }

card_current() { # <when>: the journal read directly has no sign, and the stream has every record of it: it does not only live, it is up to date
  local i now=$CARD_OUT/now; [ -z "$CARD_WHY" ] || return 1
  for ((i = 0; i < 10; i++)); do
    timeout -k 2 10 "${CARD_LOG[@]}" > "$now" 2>/dev/null && [ "$(head -1 "$now" | tr -d '\0')" = "__CURSOR=$CARD_PLACE" ] || { card_stop "$1: the kernel log cannot be read a second time"; return 1; }
    card_scan "$1" "$now" || return 1
    grep -a '^__CURSOR=' "$now" > "$now.all" && grep -a '^__CURSOR=' "$CARD_OUT/kernel.log" > "$now.told" || { card_stop "$1: no records in the kernel log"; return 1; }
    grep -aFxvq -f "$now.told" "$now.all"; case $? in 1) return 0;; 0) sleep 0.2;; *) card_stop "$1: the two readings cannot be compared"; return 1;; esac
  done
  card_stop "$1: the stream of the kernel log is behind"; }

card_nobody_held() { # outside | inside the turn. Outside only a test that does not end is a refusal: one that runs is waited for. Inside, any file of this boot is one, and one from before a restart is removed.
  local f=$CARD_TURNS/gpu.held first second boot pgid id='[0-9a-f]\{8\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{12\}'
  grep -qx "$id" <<< "$CARD_BOOT" || { card_refuse "the id of this boot cannot be read"; return; }
  [ -e "$f" ] || return 0
  { read -r first; read -r second; } < "$f"
  boot=$(sed -n "s/.* boot=\\($id\\)\\( .*\\)\\?\$/\\1/p" <<< "$second") pgid=$(sed -n 's/.* pgid=\([0-9]\+\) .*/\1/p' <<< "$second")
  [ -n "$boot" ] && [ -n "$pgid" ] || { card_refuse "$f is there and cannot be read"; return; }
  if [ "$boot" != "$CARD_BOOT" ]; then
    [ "$1" = inside ] || return 0
    echo "OLD: $f is from before a restart of the PC and is removed: $first"; rm -f -- "$f"; return
  fi
  [ "$1" = inside ] || [[ $first == *'does not end'* ]] || return 0
  if kill -0 -- "-$pgid" 2>/dev/null; then card_refuse "$first"
  else card_refuse "$f names process group $pgid, which has ended without its supervisor. Nobody has looked at the card since; the lead removes the file"; fi; }

card_note() { # <process> <program> [held]: gpu.held, whole or not at all. sup= is the supervisor, which leads a group of its own beside the program's. card_dog keeps the promise of the minutes.
  local f=$CARD_TURNS/gpu.held who="process $1, $2, since $CARD_SINCE." said
  said="A card test is running: $who It ends by itself in at most $(((CARD_MOST + 149) / 60)) minutes; then start the game again."
  [ -z "${3:-}" ] || said="A card test does not end: $who Do not start the game. Do nothing and wait for the lead; or restart the PC."
  printf '%s\ncard=%s pid=%s pgid=%s boot=%s sup=%s\n' "$said" "$CARD_PCI" "$1" "$1" "$CARD_BOOT" "$CARD_SUP" > "$f.$BASHPID" && mv -fT -- "$f.$BASHPID" "$f" || { echo "!!! $f COULD NOT BE WRITTEN: nothing keeps the game from starting" >&2; return 1; }
  [ -z "${3:-}" ] || { echo "$said" > "$CARD_OUT/held"; card_says "!!! HELD: $said IT IS NOT KILLED: its work may be on the card. The lock stays held until it has ended. Reset nothing."; }; }

card_dog() { # <supervisor>: whatever hangs, a program, a last look or a reader: when the minutes said are over, that is said
  while [ "$BASH_MONOSECONDS" -lt $((CARD_END + ${CARD_SLACK:-90})) ]; do sleep 0.5; done
  [ -e "$CARD_OUT/held" ] || ! grep -qF "since $CARD_SINCE" "$CARD_TURNS/gpu.held" || card_note "$1" "the supervisor of ${0##*/}" held; }

card_child() { # <name> <log> <command..>: in a group of its own, with both locks open, to be reaped. For card_start, the health, and helpers that put nothing on the card.
  [ -z "${CARD_PID[$1]:-}" ] || { card_stop "the name $1 is used"; return 1; }
  CARD_WHAT[$1]=${CARD_WHAT[$1]:-$3}
  set -m; "${@:3}" > "$2" 2>&1 < /dev/null & CARD_PID[$1]=$!; set +m
  card_says "started $1, process ${CARD_PID[$1]}"; }

card_start() { # <name> <log> [NAME=value..] <args..>: the file card_program checked, with CARD_ENV, after every guard has been asked once more
  local own=() name=$1 log=$2; shift 2
  while [[ ${1:-} =~ ^[A-Za-z_][A-Za-z_0-9]*= ]]; do
    case ${1%%=*} in LD_* | PATH | HOME | TMPDIR | XDG_* | VK_* | *LAYER* | *ICD* | DISPLAY | *WAYLAND* | XAUTHORITY | DRI_PRIME | MESA_VK_* | __NV_* | __GL* | CARD_*)
      card_stop "$name: ${1%%=*} would undo the pinning or the cleaning"; return 1;; esac
    own+=("$1"); shift
  done
  [ ${#CARD_ENV[@]} -gt 0 ] && card_device > "$CARD_OUT/device" && card_program "$CARD_FILE" "$CARD_COMMIT" "$CARD_DIGEST" || { card_stop "$name: the card, the program or the environment is not what was checked"; return 1; }
  card_current "before $name" && card_look "before $name" || return 1
  CARD_WHAT[$name]=$(tr '\n' ' ' <<< "$CARD_FILE $*" | cut -c1-150 | sed 's/ *$//')
  echo "$name gets: ${CARD_ENV[*]:2} ${own[*]}"
  card_child "$name" "$log" "${CARD_ENV[@]}" "${own[@]}" CARD_STOP_FILE="$CARD_OUT/please-end" "$CARD_FILE" "$@" || return 1
  card_note "${CARD_PID[$name]}" "${CARD_WHAT[$name]}" || card_stop "gpu.held cannot be written"; }

card_wait() { # <name> <limit s> <grace s>: until the program and all it left in its group have ended. Never kills; behind limit and grace it says so and waits on.
  local p=${CARD_PID[$1]} end=$((BASH_MONOSECONDS + $2)) asked='' rc
  while card_alive "$p" || kill -0 -- "-$p" 2>/dev/null; do
    if [ -z "$asked" ]; then
      card_look "while $1 ran" && { [ "$BASH_MONOSECONDS" -lt $end ] || card_stop "$1 is not through after $2 s"; } || { asked=1 end=$((BASH_MONOSECONDS + $3)); : > "$CARD_OUT/please-end"; card_says "asked $1, process $p, to end"; }
    elif [ "$BASH_MONOSECONDS" -ge $end ] && [ ! -e "$CARD_OUT/held" ]; then card_note "$p" "${CARD_WHAT[$1]}" held
    fi
    sleep 0.2
  done
  wait "$p"; rc=$?; CARD_RC[$1]=$rc; card_says "reaped $1, process $p, status $rc"
  [ -z "$CARD_WHY" ]; }

card_healthy() { # <when>: the health command ended by itself with 0, named this card alone and gave the one good answer
  local n=health-$((${#CARD_PID[@]} + 1)) f end=$((BASH_MONOSECONDS + CARD_HEALTH_LIMIT + 10)); f=$CARD_OUT/$n
  card_child "$n" "$f" timeout -k 5 "$CARD_HEALTH_LIMIT" "${CARD_HEALTH[@]}" || return 1
  while card_alive "${CARD_PID[$n]}"; do [ "$BASH_MONOSECONDS" -lt $end ] || { card_stop "$1: the health command does not end"; return 1; }; sleep 0.1; done   # card_sweep waits for it
  wait "${CARD_PID[$n]}"; CARD_RC[$n]=$?; [ "${CARD_RC[$n]}" = 0 ] || { card_stop "$1: the health command failed, status ${CARD_RC[$n]}"; return 1; }
  [ "$(grep -cE "$CARD_HEALTH_NAMES" "$f")" = 1 ] || { card_stop "$1: the health command does not name this card alone"; return 1; }
  [ "$(grep -cE "$CARD_HEALTH_LINE" "$f")" = 1 ] && grep -qE "$CARD_HEALTHY" "$f" || { card_stop "$1: health: $(grep -E "$CARD_HEALTH_LINE" "$f" || echo 'not readable')"; return 1; }; }

card_watched() { # <when>: CARD_WATCH seconds of looking, then the health
  local end=$((BASH_MONOSECONDS + CARD_WATCH + 1))
  while [ "$BASH_MONOSECONDS" -lt $end ]; do card_look "$1" || return 1; sleep 0.2; done
  card_healthy "$1" && card_look "$1" && card_says "watched $CARD_WATCH s $1"; }

card_left() { # CARD_LEFT: processes that left their group and still have our turnstile open
  local f p; CARD_LEFT=''
  for f in $(grep -ls 'FLOCK.*WRITE' /proc/[0-9]*/fdinfo/8 2>/dev/null); do
    p=${f#/proc/} p=${p%%/*}; [ "$p" != "$BASHPID" ] && [ "/proc/$p/fd/8" -ef "$CARD_TURNS/gpu.turnstile" ] && CARD_LEFT+="$p "
  done; [ -n "$CARD_LEFT" ]; }

card_sweep() { # nothing goes on before every process has ended
  local n end=$((BASH_MONOSECONDS + 30))
  for n in "${!CARD_PID[@]}"; do [ -n "${CARD_RC[$n]:-}" ] || { card_stop "$n was still there behind the last step"; card_wait "$n" 0 "${CARD_SLACK:-30}"; }; done
  while card_left; do
    [ -n "$CARD_WHY" ] || card_stop "processes outside their group are still there: $CARD_LEFT"
    [ "$BASH_MONOSECONDS" -lt $end ] || [ -e "$CARD_OUT/held" ] || card_note "${CARD_LEFT%% *}" "left behind by ${0##*/}" held
    sleep 0.2
  done; }

card_supervisor() { # <function> <args>: runs in a group of its own until the last program has been reaped
  local rc=1 n keeper dog=''
  set +eum +o pipefail; trap - ERR EXIT DEBUG; trap : TERM INT HUP PIPE   # handlers, not ignored: a program started here gets the usual ones back
  flock -x 9 8>&- & keeper=$!   # gets the lock when the turn lets go of it
  CARD_SUP=$BASHPID CARD_SINCE=$(date '+%d %b %T') CARD_END=$((BASH_MONOSECONDS + CARD_MOST)); echo "boot $CARD_BOOT"
  { card_note "$BASHPID" "the supervisor of ${0##*/}" || card_stop "gpu.held cannot be written"; } && { card_dog "$BASHPID" 8>&- 9>&- & dog=$!; card_log_begins; } &&
    card_look "before the start" && card_healthy "before the start" && { "$@"; rc=$?; }
  card_sweep
  for n in "${CARD_RC[@]}"; do [ "$n" = 0 ] || [ $rc != 0 ] || rc=1; done
  [ -n "$CARD_WHY" ] || { card_look "at the end" && card_healthy "at the end" && card_current "at the end" && card_look "at the very end"; }
  card_sweep
  case $rc in 64 | 75 | 99) rc=1;; esac
  [ -z "$CARD_WHY" ] || { rc=99; grep -aE -B9 "$CARD_SIGNS" "$CARD_OUT/kernel.log" | grep -aE '^(MESSAGE|__REALTIME|__MONOTONIC|_SOURCE)' | head -20; }
  if [ -z "$CARD_WHY" ] || [ -s "$CARD_STOPPED" ]; then rm -f -- "$CARD_TURNS/gpu.held"; else echo "!!! gpu.held stays: STOPPED could not be written" >&2; fi
  for n in "$CARD_STREAM" "$keeper" "$dog"; do [ -z "$n" ] || { kill "$n"; wait "$n"; }; done 2>/dev/null
  card_says "the supervisor ends, $rc"; exit $rc; }

card_supervised() { # <new out folder> <function> <args>, inside a turn of gpu-turn.sh time
  local - p=$$ sup old asked='' rc; set +eu +o pipefail
  CARD_OUT=$1; shift; mkdir -p "$CARD_OUT" || return 64
  while [ "$p" -gt 1 ] && ! card_locked "$p"; do p=$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$p/status" 2>/dev/null); p=${p:-0}; done
  [ "$p" -gt 1 ] || { card_refuse "not inside a turn of gpu-turn.sh time: nobody above holds gpu.lock alone"; return; }
  card_nobody_held inside || return
  [ ! -e "$CARD_OUT/steps" ] || { card_refuse "$CARD_OUT was used by another step"; return; }
  CARD_TURN_PID=$p
  exec 8>> "$CARD_TURNS/gpu.turnstile" 9>> "$CARD_TURNS/gpu.lock" || { card_refuse "the lock cannot be opened"; return; }
  flock -n -x 8 || { exec 8>&- 9>&-; echo "the next one stands in the turnstile already: this turn is given back, nothing was started"; return 75; }
  old=$(trap -p TERM INT HUP); trap 'asked=1' TERM INT HUP
  set -m; ( card_supervisor "$@" ) & sup=$!; set +m
  exec 8>&- 9>&-
  while card_alive $sup && [ ! -e "$CARD_OUT/held" ]; do
    [ -z "$asked" ] || [ -e "$CARD_OUT/over" ] || { : > "$CARD_OUT/over"; echo "!!! the turn ends before the step: the supervisor, process $sup, keeps the lock until its programs have ended" >&2; }
    sleep 0.2
  done
  if [ -e "$CARD_OUT/held" ]; then echo "!!! HELD by the supervisor, process $sup: the lock is NOT free. $(cat "$CARD_OUT/held")" >&2; rc=99; else wait $sup; rc=$?; fi
  trap - TERM INT HUP; eval "$old"; return $rc; }

card_turn() { # <script> <args>: that script inside the turn. Asked again for 40 minutes, only while nothing was started.
  local - end=$((BASH_MONOSECONDS + 2400)) rc; set +eu +o pipefail
  while :; do
    [ ! -e "$CARD_STOPPED" ] || { card_refuse "STOPPED is there: $(head -1 "$CARD_STOPPED")"; return; }
    card_nobody_held outside || return
    "$CARD_TURNS/gpu-turn.sh" time "$@"; rc=$?
    [ $rc = 75 ] && [ "$BASH_MONOSECONDS" -lt $end ] || return $rc
    sleep "${CARD_AGAIN:-20}"
  done; }
