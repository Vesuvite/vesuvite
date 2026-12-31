#!/usr/bin/env bash
# Tests of card_step.sh with stubs only: no card, no journal, no nvidia-smi, no X. The turns are those of a COPY of gpu-turn.sh in a folder of its own.
#   scripts/test_card_step.sh            every case
#   scripts/test_card_step.sh --faults [case..]   every guard broken once, in a copy of card_step.sh: the named case has to turn red
#   scripts/test_card_step.sh <case>..   these cases
# NO STUB SHOWS: how long NVIDIA's driver takes to report an Xid behind the last submission (we look for 10 s), whether nvidia-smi answers while the card is broken, a journald that never got the kernel's line,
# a process in the kernel that no signal reaches, the kill of a whole control group, and what the driver does with work whose process is gone.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); LIB=${CARD_LIB_UNDER_TEST:-$HERE/card_step.sh}; unset CARD_LIB_UNDER_TEST
TURN=/opt/vesuvite-lab/gpu-turn.sh
[ -f "$TURN" ] || { echo "no $TURN: nothing tested"; exit 1; }

want() { local what=$1; shift; "$@" || { echo "    not so: $what"; BAD=1; }; }
has() { grep -qE -- "$2" "$1" 2>/dev/null; }
hasnt() { ! has "$@"; }
until_() { local i; for ((i = 0; i < ${WITHIN:-150}; i++)); do "$@" && return 0; sleep 0.1; done; return 1; }
is() { [ "$1" = "$2" ] || { echo "    is '$1', wanted '$2'"; return 1; }; }
kernel() { printf '__CURSOR=c%s\n__MONOTONIC_TIMESTAMP=%s\n_TRANSPORT=kernel\nMESSAGE=%s\n\n' "$(date +%s%N)" "$RANDOM" "$1" >> "$B/kernel"; }
free() { flock -n -x "$B/turns/gpu.turnstile" flock -n -x "$B/turns/gpu.lock" true; }
turn() { timeout 60 "$B/turns/gpu-turn.sh" "$@"; }

stage() { # the folder of one case
  mkdir -p "$B"/{turns,bin,bundle,sys/bus/pci/drivers/stubdrv,sys/bus/pci/devices/0000:01:00.0}
  sed "s#D=/opt/vesuvite-lab;#D=$B/turns;#; s/t=180/t=${OUTER:-180}/; s/timeout -k 15/timeout -k 2/; s/pgrep -x vesuvite/true/" "$TURN" > "$B/turns/gpu-turn.sh"
  grep -q "D=$B/turns;" "$B/turns/gpu-turn.sh" || { echo "gpu-turn.sh has changed: the copy would use the real lock"; exit 1; }
  echo 0x030000 > "$B/sys/bus/pci/devices/0000:01:00.0/class"; ln -s "$B/sys/bus/pci/drivers/stubdrv" "$B/sys/bus/pci/devices/0000:01:00.0/driver"; echo {} > "$B/icd.json"
  echo "GPU 00000000:01:00.0" > "$B/healthy"; echo "    GPU Recovery Action          : None" >> "$B/healthy"
  printf '#!/bin/bash\ncat %q; . %q 2>/dev/null; exit 0\n' "$B/healthy" "$B/health.more" > "$B/bin/health"; sed -i "2i ls $B/turns >> $B/at-health" "$B/bin/health"
  cat > "$B/bin/journal" <<J
#!/bin/bash
B=$B
case "\$*" in
*--show-cursor*) echo text; grep '^__CURSOR=' \$B/kernel | tail -1 | sed 's/__CURSOR=/-- cursor: /';;
*--since*) cat \$B/old 2>/dev/null; [ ! -e \$B/unreadable ];;
*) for a in "\$@"; do case \$a in --cursor=*) c=\${a#*=};; esac; done
  case "\$*" in *" -f "*) ;; *) [ ! -e \$B/unreadable2 ] || exit 1;; esac
  n=\$(grep -nx "__CURSOR=\$c" \$B/kernel | cut -d: -f1); [ -e \$B/lost ] && n=\$((n + 5))
  case "\$*" in *" -f "*) echo \$\$ > \$B/stream; [ -e \$B/stall ] && { tail -n +\$n \$B/kernel; exec sleep 100; }; exec tail -s 0.1 -n +\$n -f \$B/kernel;; *) tail -n +\$n \$B/kernel;; esac;;
esac
J
  cat > "$B/bundle/prog" <<J
#!/bin/bash
# card_step channel 1
B=$B; echo \$\$ > \$B/pid.\$1; env > \$B/env.\$1; echo "start \$1" >> \$B/ran
case \$1 in
ok*) sleep 0.8;;
polite*) until [ -e \$B/go ]; do [ -e "\$CARD_STOP_FILE" ] && { sleep 0.5; echo "its waits are over"; echo "end \$1" >> \$B/ran; exit 86; }; sleep 0.1; done;;
strays) setsid bash -c 'until [ -e \$0/go ]; do sleep 0.1; done; echo "end stray" >> \$0/ran' \$B & ;;
deaf) until [ -e \$B/go ]; do sleep 0.1; done;;
leaves) (until [ -e \$B/go ]; do sleep 0.1; done; echo "end child" >> \$B/ran) & ;;
red) exit 5;;
esac
echo "end \$1" >> \$B/ran
J
  cat > "$B/runner" <<J
#!/bin/bash
. $LIB
CARD_STOPPED=$B/STOPPED CARD_TURNS=$B/turns CARD_JOURNAL=($B/bin/journal) CARD_SYSFS=$B/sys CARD_WATCH=1 CARD_AGAIN=1 CARD_HEALTH_LIMIT=2
CARD_PCI=0000:01:00.0 CARD_KMOD=stubdrv CARD_ICD=$B/icd.json CARD_SIGNS=\$CARD_SIGNS_NVIDIA CARD_HEALTH=($B/bin/health)
CARD_HEALTH_NAMES='^GPU 00000000:01:00.0\$' CARD_HEALTH_LINE='^ *GPU Recovery Action *:' CARD_HEALTHY='^ *GPU Recovery Action *: None *\$'
LIMIT=20 GRACE=2 PROGS=ok OWN=OURS=1 CARELESS=; . $B/more 2>/dev/null
steps() {
  local p; card_env $B/box || return
  for p in \$PROGS; do card_start \$p $B/log.\$p VSV_TEST_FRAME=1 "\$OWN" \$p && card_wait \$p \$LIMIT \$GRACE; done
  card_watched "after the test"; [ -n "\$CARELESS" ] || [ "\${CARD_RC[\${PROGS%% *}]:-none}" = 0 ]; }
card_device && card_program $B/bundle/prog "\$COMMIT" "\$DIGEST" || exit
if [ "\${1:-}" = --inside ]; then card_supervised $B/out steps; exit; fi
card_turn "\$0" --inside
J
  chmod +x "$B"/bin/* "$B/bundle/prog" "$B/runner" "$B/turns/gpu-turn.sh"
  printf 'c%.0s' {1..40} > "$B/bundle/COMMIT"; export COMMIT DIGEST; COMMIT=$(cat "$B/bundle/COMMIT") DIGEST=$(sha256sum < "$B/bundle/prog" | cut -c1-64)
  kernel "usb 1-1: new device"
}
run() { timeout 70 "$B/runner" "$@" > "$B/said" 2>&1; RC=$?; }
begin() { timeout 70 "$B/runner" > "$B/said" 2>&1 & RUN=$!; }
ended() { wait "$RUN"; RC=$?; }
stopped() { want "status 99" is "$RC" 99; want "STOPPED says $1" has "$B/STOPPED" "$1"; }

case_good() {
  cat() { echo 'a foreign cat'; }; export -f cat
  export LD_PRELOAD_X=1 DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 VK_INSTANCE_LAYERS=x VK_ADD_DRIVER_FILES=x VSV_VK_DEVICE=x MESA_VK_DEVICE_SELECT=x
  run; unset -f cat; want "green" is "$RC" 0; want "no STOPPED" [ ! -e "$B/STOPPED" ]; want "it ran once" is "$(grep -c start "$B/ran")" 1; want "the lock is free" free
  want "nothing inherited" hasnt "$B/env.ok" '^(LD_|DISPLAY|WAYLAND|VK_INSTANCE|VK_ADD|VSV_VK|MESA_)'; want "ours is there" has "$B/env.ok" '^OURS=1'; want "and said" has "$B/said" '^ok gets: .*VSV_TEST_FRAME=1 OURS=1'
  want "one driver file" has "$B/env.ok" "^VK_DRIVER_FILES=$B/icd.json$"; want "no implicit layer" has "$B/env.ok" '^VK_LOADER_LAYERS_DISABLE=~implicit~$'
  want "both clocks, in order" python3 -Ic 'import re,sys
t=[tuple(map(float,m.groups())) for m in re.finditer(r"STEP (\S+) mono (\S+)",open(sys.argv[1]).read())]
sys.exit(not(len(t)>=4 and t==sorted(t) and all(abs((b[0]-a[0])-(b[1]-a[1]))<.05 for a,b in zip(t,t[1:]))))' "$B/said"
  want "the status of the process" has "$B/said" 'reaped ok, process [0-9]+, status 0'; want "nothing of ours is left" sh -c '! kill -0 $(cat "$1") 2>/dev/null' sh "$B/stream"
  want "gpu.held is there at every look at the health" is "$(grep -c '^gpu.held$' "$B/at-health")" "$(grep -c 'started health' "$B/said")"; want "health before, after the test and at the end" is "$(grep -c 'started health' "$B/said")" 3; }
case_strict_caller() { echo 'PROGS=red; set -euo pipefail' > "$B/more"; run; want "red" is "$RC" 1; want "to the end" has "$B/said" 'the supervisor ends, 1'; want "gpu.held is gone" [ ! -e "$B/turns/gpu.held" ]; want "free" free; }
case_careless_caller() { echo 'PROGS=red CARELESS=1' > "$B/more"; run; want "red all the same" is "$RC" 1; }
case_own_names() { local n; for n in LD_PRELOAD=x VK_DRIVER_FILES=x VK_INSTANCE_LAYERS=x DISPLAY=:0 CARD_STOP_FILE=x PATH=/x; do rm -rf "$B/out" "$B/STOPPED"; echo "OWN=$n" > "$B/more"; run; want "refused: $n" has "$B/STOPPED" "${n%%=*} would undo"; done; want "nothing ran" [ ! -e "$B/ran" ]; }
case_name_twice() { echo 'PROGS="ok ok"' > "$B/more"; run; stopped 'the name ok is used'; want "once" is "$(grep -c 'start ok' "$B/ran")" 1; }
case_exchanged() { echo 'PROGS="polite ok"' > "$B/more"; begin; until_ [ -e "$B/ran" ]; { cat "$B/bundle/prog"; echo '# other'; } > "$B/x"; chmod +x "$B/x"; mv "$B/x" "$B/bundle/prog"; : > "$B/go"; ended; stopped 'ok: the card, the program'; want "it did not start" hasnt "$B/ran" 'start ok'; }
case_another_card() { echo 'PROGS="polite ok"' > "$B/more"; begin; until_ [ -e "$B/ran" ]; cp -a "$B/sys/bus/pci/devices/0000:01:00.0" "$B/sys/bus/pci/devices/0000:07:00.0"; : > "$B/go"; ended; stopped 'ok: the card, the program'; want "it did not start" hasnt "$B/ran" 'start ok'; }
case_strays() { echo PROGS=strays > "$B/more"; begin; until_ has "$B/said" 'outside their group'; sleep 0.5; want "it waits for the stray" kill -0 "$RUN"; want "not free" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.turnstile"; : > "$B/go"; ended; stopped 'outside their group'; want "free" free; }
case_hangs_anywhere() { printf 'CARD_MOST=4 CARD_SLACK=1 CARD_ALSO=also\nalso() { until [ -e %q ]; do sleep 0.1; done; }\n' "$B/go" > "$B/more"; run; want "99" is "$RC" 99; want "loud" has "$B/said" '!!! HELD.*the supervisor of runner.*Do not start the game'
  want "not free" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.turnstile"; : > "$B/go"; want "free in the end" until_ free; }
case_health_stuck() { echo 'CARD_MOST=14 CARD_SLACK=1' > "$B/more"; printf 'echo $PPID > %q; kill -STOP $PPID; until [ -e %q ]; do sleep 0.1; done; kill -CONT $PPID; exit 0\n' "$B/pid.health" "$B/go" > "$B/health.more"; run; stopped 'health command does not end'; want "held as any other" has "$B/said" 'HELD by the supervisor'
  want "not free" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.turnstile"; : > "$B/go"; want "free behind its end" until_ free; want "nothing ran" [ ! -e "$B/ran" ]; }
case_front_killed() { echo PROGS=polite > "$B/more"; begin; until_ [ -e "$B/ran" ]; local s; s=$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$(cat "$B/pid.polite")/status"); kill -9 "$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$s/status")"; ended; want "red" [ "$RC" != 0 ]
  want "it was asked and reaped" until_ has "$B/out/steps" 'reaped polite, .* status 86'; want "free" until_ free; want "STOPPED" has "$B/STOPPED" "turn's time was over"; }
case_no_channel() { sed -i '/channel 1/d' "$B/bundle/prog"; DIGEST=$(sha256sum < "$B/bundle/prog" | cut -c1-64); run; want "refused" is "$RC" 64; want "said" has "$B/said" 'does not know how it is asked'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_stream_behind() { : > "$B/stall"; echo 'PROGS="polite ok"' > "$B/more"; begin; until_ [ -e "$B/ran" ]; kernel 'usb 1-2: harmless'; : > "$B/go"; ended; stopped 'before ok: the stream .* is behind'; want "it did not start" hasnt "$B/ran" 'start ok'; }
case_second_reading_fails() { echo 'PROGS="polite ok"' > "$B/more"; begin; until_ [ -e "$B/ran" ]; : > "$B/unreadable2"; : > "$B/go"; ended; stopped 'cannot be read a second time'; want "it did not start" hasnt "$B/ran" 'start ok'; }
case_gap_before() { printf 'MESSAGE=Missed 3 kernel messages\n' > "$B/old"; run; stopped 'gap.*Missed 3'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_red_test() { echo PROGS=red > "$B/more"; run; want "red" is "$RC" 1; want "its status" has "$B/said" 'reaped red, .* status 5'; }
case_inherited() { echo x > "$B/STOPPED"; export CARD_STOPPED=$B/elsewhere; run; want "refused" is "$RC" 64; want "said" has "$B/said" "IGNORED: CARD_STOPPED='$B/elsewhere'"; want "nothing ran" [ ! -e "$B/ran" ]
  want "the usual file and no foreign parameter" is "$(CARD_STOPPED=/x CARD_PCI=y CARD_ALSO=z bash -c '. "$1" 2>/dev/null; echo "$CARD_STOPPED ${CARD_PCI-none} ${CARD_ALSO:-none}"' sh "$LIB")" "/opt/vesuvite-lab/records/framegen-swapchain/STOPPED none none"; }
case_sourced_in_a_function() { want "the caller's own names stay, the tables are for all" is "$(bash -c 'f() { . "$1"; }; card_name=mine; f "$1"; CARD_RC[a]=1 CARD_RC[b]=2; echo "$card_name ${#CARD_RC[@]} ${CARD_RC[a]}"' sh "$LIB")" "mine 2 1"; }
case_stopped_before() { echo x > "$B/STOPPED"; turn time "$B/runner" --inside > "$B/said" 2>&1; want "99" is $? 99; want "nothing ran" [ ! -e "$B/ran" ]; }
case_stopped_during() { echo PROGS=polite > "$B/more"; begin; until_ [ -e "$B/ran" ]; echo planted > "$B/STOPPED"; ended; stopped planted; want "seen while it ran" has "$B/said" 'while polite ran: STOPPED is there'; want "asked and ended by itself" has "$B/said" 'reaped polite, .* status 86'; }
case_stopped_after() { echo CARD_WATCH=4 > "$B/more"; begin; until_ has "$B/said" 'reaped ok'; echo planted > "$B/STOPPED"; ended; stopped planted; }
case_xid_during() { echo 'PROGS="polite ok"' > "$B/more"; begin; until_ [ -e "$B/ran" ]; kernel 'NVRM: Xid (PCI:0000:01:00): 109, pid=1'; ended; stopped 'Xid .*109'
  want "nothing more was started" hasnt "$B/ran" 'start ok'; want "the raw record with both clocks" has "$B/said" '^__MONOTONIC_TIMESTAMP='; want "no health question behind it" is "$(grep -c 'started health' "$B/said")" 1; }
case_xid_after() { echo CARD_WATCH=4 > "$B/more"; begin; until_ has "$B/said" 'reaped ok'; kernel 'NVRM: Xid (PCI:0000:01:00): 51'; ended; stopped 'after the test.*51'; }
case_xid_before() { printf 'MESSAGE=NVRM: Xid (PCI:0000:01:00): 31\n' > "$B/old"; run; stopped 'before the start'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_log_unreadable() { : > "$B/unreadable"; run; stopped 'cannot be read'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_gap() { echo PROGS=polite > "$B/more"; begin; until_ [ -e "$B/ran" ]; kernel 'Missed 7 kernel messages'; ended; stopped 'gap.*Missed 7'; }
case_stream_dies() { echo PROGS=polite > "$B/more"; begin; until_ [ -e "$B/ran" ]; kill "$(cat "$B/stream")"; ended; stopped 'stream .* has ended'; }
case_stream_stalls() { : > "$B/stall"; begin; until_ [ -e "$B/ran" ]; kernel 'NVRM: Xid (PCI:0000:01:00): 79'; ended; stopped 'Xid .*79'; }
case_place_gone() { : > "$B/lost"; kernel a; kernel b; run; stopped 'place .* is gone'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_health_status() { echo 'exit 3' > "$B/health.more"; run; stopped 'health command failed, status 3'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_health_hangs() { echo 'exec sleep 60' > "$B/health.more"; run; stopped 'health command failed, status 124'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_health_other() { sed -i 's/None/Reset/' "$B/healthy"; run; stopped 'Reset'; want "nothing ran" [ ! -e "$B/ran" ]; }
case_health_two() { echo '  GPU Recovery Action : Drain' >> "$B/healthy"; run; stopped 'Drain'; }
case_health_card() { sed -i 's/:01:00/:02:00/' "$B/healthy"; run; stopped 'name this card'; }
case_health_after() { begin; until_ [ -e "$B/ran" ]; sed -i 's/None/Reboot/' "$B/healthy"; ended; stopped 'after the test: health.*Reboot'; }
case_limit_polite() { echo 'PROGS=polite LIMIT=1' > "$B/more"; run; stopped 'not through after 1 s'; want "it finished its waits" has "$B/log.polite" 'its waits are over'; want "its own status" has "$B/said" 'status 86'; want "free again" free; }
case_limit_deaf() { echo 'PROGS=deaf LIMIT=1' > "$B/more"; run; stopped 'not through after 1 s'; want "it lives" kill -0 "$(cat "$B/pid.deaf")"; want "loud" has "$B/said" '!!! HELD.*NOT free'
  local p h=$B/turns/gpu.held; p=$(cat "$B/pid.deaf"); want "gpu.held for people" has "$h" "^A card test does not end: process $p, .*prog deaf, since .*Do not start the game\. Do nothing and wait for the lead; or restart the PC\.$"
  want "gpu.held for scripts" is "$(sed -n '2,$p' "$h")" "card=0000:01:00.0 pid=$p pgid=$p boot=$(cat /proc/sys/kernel/random/boot_id) sup=$(ps -o ppid= -p "$p" | tr -d " ")"; want "the spoken line names them too" has "$B/out/steps" "HELD: .*process $p, .*prog deaf, since "
  want "no half file" is "$(ls "$B/turns" | grep -c 'gpu.held')" 1
  turn time sh -c "echo entered >> $B/ran" & local other=$!; sleep 2.5; want "nobody else gets in" hasnt "$B/ran" entered; want "our lock, not the turn's" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.lock"
  : > "$B/go"; wait $other; want "the other one behind its end" is "$(tr '\n' ' ' < "$B/ran")" "start deaf end deaf entered "; want "reaped in the end" has "$B/out/steps" 'reaped deaf, .* status 0'; want "gpu.held is gone" until_ [ ! -e "$h" ]; }
held() { printf 'A card test does not end: process %s, x.\ncard=0000:01:00.0 pid=%s pgid=%s boot=%s sup=1\n' "$1" "$1" "$1" "$2" > "$B/turns/gpu.held"; }
case_running_note() { local h=$B/turns/gpu.held p; echo 'PROGS=polite LIMIT=10' > "$B/more"
  sed -i "2i [ -e $B/first ] || cp $h $B/first" "$B/bin/health"; begin; until_ has "$h" 'prog polite'; p=$(cat "$B/pid.polite")
  want "there before the start" has "$B/first" "^A card test is running: process [0-9]+, the supervisor of runner, since .*\. It ends by itself in at most 5 minutes; then start the game again\.$"
  want "the program" has "$h" "^A card test is running: process $p, .*prog polite, since "; want "the supervisor leads a group" kill -0 -- "-$(ps -o ppid= -p "$p" | tr -d " ")"; want "the second line" is "$(sed -n '2,$p' "$h")" "card=0000:01:00.0 pid=$p pgid=$p boot=$(cat /proc/sys/kernel/random/boot_id) sup=$(ps -o ppid= -p "$p" | tr -d " ")"
  turn time true & : > "$B/go"; ended; wait; want "green" is "$RC" 0; want "gone" [ ! -e "$h" ]; }
case_note_left() { local h=$B/turns/gpu.held p; echo 'PROGS=deaf LIMIT=30' > "$B/more"; begin; until_ [ -e "$B/pid.deaf" ]; until_ has "$h" 'prog deaf'; p=$(cat "$B/pid.deaf"); kill -9 "$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$p/status")"; ended
  want "left behind" has "$h" "is running: process $p, "; : > "$B/go"; until_ free; rm -r "$B/out"; turn time "$B/runner" --inside > "$B/said" 2>&1; want "the next one is refused" is $? 64; want "it stays" [ -e "$h" ]; want "one start" is "$(grep -c start "$B/ran")" 1; }
case_waits_for_running() { local p; set -m; sleep 30 & p=$!; set +m; held $p "$(cat /proc/sys/kernel/random/boot_id)"; sed -i '1s/does not end/is running/' "$B/turns/gpu.held"; flock -x "$B/turns/gpu.lock" sleep 3 &
  begin; sleep 1; want "it stands in the line" kill -0 "$RUN"; rm "$B/turns/gpu.held"; ended; want "and then runs" is "$RC" 0; kill $p; }
case_whole_step() { echo 'PROGS="polite polite2" CARD_MOST=2' > "$B/more"; run; stopped 'whole step is not through after 2 s'; want "nothing more" is "$(grep -c start "$B/ran")" 1; }
case_note_unwritable() { mkdir -p "$B/turns/gpu.held"; chmod 755 "$B/turns/gpu.held"; run; want "red" [ "$RC" != 0 ]; want "nothing ran" [ ! -e "$B/ran" ]; }
case_held_lives() { local p; set -m; sleep 30 & p=$!; set +m; held $p "$(cat /proc/sys/kernel/random/boot_id)"; run; want "refused" is "$RC" 64; want "its words" has "$B/said" "REFUSED: A card test does not end: process $p"
  turn time "$B/runner" --inside > "$B/said" 2>&1; want "inside the turn too" is $? 64; want "nothing ran" [ ! -e "$B/ran" ]; want "the file stays" [ -e "$B/turns/gpu.held" ]; kill $p; }
case_held_dead() { local p; true & p=$!; wait $p; held $p "$(cat /proc/sys/kernel/random/boot_id)"; run; want "refused" is "$RC" 64; want "said" has "$B/said" 'ended without its supervisor'; want "the file stays" [ -e "$B/turns/gpu.held" ]; }
case_held_old() { held $$ 00000000-0000-0000-0000-000000000000; run; want "green" is "$RC" 0; want "said" has "$B/said" '^OLD: .*process '"$$"; want "removed" [ ! -e "$B/turns/gpu.held" ]; }
case_held_unreadable() { echo x > "$B/turns/gpu.held"; run; want "refused" is "$RC" 64; want "nothing ran" [ ! -e "$B/ran" ]; }
case_outer_limit() { echo 'PROGS=deaf LIMIT=30' > "$B/more"; begin; until_ [ -e "$B/ran" ]; turn time sh -c "echo entered >> $B/ran" & local other=$!
  ended; want "the turn was ended" [ "$RC" != 0 ]; want "it lives" kill -0 "$(cat "$B/pid.deaf")"; sleep 1.5; want "nobody else gets in" hasnt "$B/ran" entered; want "STOPPED" has "$B/STOPPED" "turn's time was over"
  want "gpu.lock is the supervisor's now" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.lock"; : > "$B/go"; wait $other; want "the other one behind its end" is "$(tr '\n' ' ' < "$B/ran")" "start deaf end deaf entered "; }
case_supervisor_killed() { echo 'PROGS=deaf LIMIT=30' > "$B/more"; begin; until_ [ -e "$B/ran" ]; kill -9 "$(sed -n 's/^PPid:[[:space:]]*//p' "/proc/$(cat "$B/pid.deaf")/status")"; ended; want "red" [ "$RC" != 0 ]; sleep 1   # the supervisor's own last sleep is over
  want "the program holds the turnstile" sh -c '! flock -n -x "$1" true' sh "$B/turns/gpu.turnstile"; : > "$B/go"; want "free behind its end" until_ free; }
case_child_left() { echo 'PROGS=leaves LIMIT=2' > "$B/more"; begin; until_ has "$B/ran" 'end leaves'; sleep 1; want "it still waits" hasnt "$B/said" 'reaped leaves'; : > "$B/go"; ended; want "reaped behind the child" has "$B/said" 'reaped leaves'; want "green" is "$RC" 0; }
case_turnstile_taken() { printf '#!/bin/bash\nexec 9>>%q; flock -x 9; %q --inside 9>&-\n' "$B/turns/gpu.lock" "$B/runner" > "$B/pass"; chmod +x "$B/pass"
  flock -x "$B/turns/gpu.turnstile" "$B/pass" > "$B/said" 2>&1; want "given back" is $? 75; want "nothing ran" [ ! -e "$B/ran" ]; }
case_no_turn() { flock -x "$B/turns/gpu.lock" sleep 3 & sleep 0.5; "$B/runner" --inside > "$B/said" 2>&1; want "another one's turn is not ours" is $? 64; wait
  turn check "$B/runner" --inside > "$B/said" 2>&1; want "a shared turn is not enough" is $? 64; want "nothing ran" [ ! -e "$B/ran" ]; }
case_lock_lost() { echo PROGS=polite > "$B/more"; begin; until_ [ -e "$B/ran" ]; rm "$B/turns/gpu.lock"; : > "$B/turns/gpu.lock"; ended; stopped 'lock is lost'; }
case_also() { printf 'PROGS=polite CARD_ALSO=also\nalso() { [ ! -e %q ]; }\n' "$B/bad" > "$B/more"; begin; until_ [ -e "$B/ran" ]; : > "$B/bad"; ended; stopped 'also says no'; }
case_stopped_unwritable() { echo "CARD_STOPPED=$B/none/STOPPED" > "$B/more"; sed -i 's/None/Reset/' "$B/healthy"; run; want 99 is "$RC" 99; want "loud" has "$B/said" 'STOPPED COULD NOT BE WRITTEN'; want "gpu.held stays instead" [ -e "$B/turns/gpu.held" ]; }
case_device() { local d=$B/sys/bus/pci/devices; cp -a "$d/0000:01:00.0" "$d/0000:07:00.0"; run; want "two cards" is "$RC" 64; rm "$d"/0000:01:00.0/*; run; want "another address" is "$RC" 64
  rm "$d"/0000:07:00.0/*; run; want "no card" is "$RC" 64; want "nothing ran" [ ! -e "$B/ran" ]; }
case_program() { local c=$COMMIT d=$DIGEST; COMMIT=''; run; want "no commit" is "$RC" 64; COMMIT=$c DIGEST=''; run; want "no digest" is "$RC" 64; DIGEST=${d/[0-9]/a}; [ "$DIGEST" != "$d" ]; run; want "another digest" is "$RC" 64
  DIGEST=$d; tr c d < "$B/bundle/COMMIT" > "$B/x"; mv "$B/x" "$B/bundle/COMMIT"; run; want "another commit" is "$RC" 64; want "nothing ran" [ ! -e "$B/ran" ]; }

# case ¦ the assertion that has to be the first red one ¦ what is broken ¦ text in card_step.sh ¦ what stands there instead
faults() { cat <<'F'
running_note ¦ there before the start ¦ gpu.held is written only behind the start ¦ { card_note "$BASHPID" "the supervisor of ${0##*/}" || card_stop "gpu.held cannot be written"; } && { ¦ {
running_note ¦ the second line ¦ the supervisor is not named ¦ "$CARD_BOOT" "$CARD_SUP" > ¦ "$CARD_BOOT" "$1" >
running_note ¦ gone ¦ gpu.held stays behind a clean end ¦ then rm -f -- "$CARD_TURNS/gpu.held"; ¦ then :;
running_note ¦ there before the start ¦ the minutes leave the slack out ¦ CARD_MOST + 149 ¦ CARD_MOST + 59
good ¦ gpu.held is there at every look at the health ¦ gpu.held goes before the last health ¦   card_sweep¶  for n in ¦   card_sweep; rm -f -- "$CARD_TURNS/gpu.held"¶  for n in
note_left ¦ the next one is refused ¦ what a killed supervisor leaves is passed over ¦ [ "$1" = inside ] || [[ $first ¦ [[ $first
waits_for_running ¦ it stands in the line ¦ a test that runs is a refusal ¦ [ "$1" = inside ] || [[ $first == *'does not end'* ]] || return 0 ¦ :
whole_step ¦ STOPPED says whole step is not through after 2 s ¦ the whole step has no limit ¦ [ "$BASH_MONOSECONDS" -lt "$CARD_END" ] ¦ true
limit_deaf ¦ gpu.held for people ¦ gpu.held does not change to HELD ¦ [ -z "${3:-}" ] || said= ¦ true || said=
limit_deaf ¦ gpu.held is gone ¦ gpu.held stays behind ¦ then rm -f -- "$CARD_TURNS/gpu.held"; ¦ then :;
held_lives ¦ inside the turn too ¦ gpu.held is only looked at outside the turn ¦ card_nobody_held inside || return ¦ :
held_lives ¦ refused ¦ gpu.held is not looked at ¦ then card_refuse "$first" ¦ then return 0
held_dead ¦ refused ¦ a dead process is enough ¦ else card_refuse "$f names ¦ else return 0; card_refuse "$f names
held_old ¦ green ¦ an old file holds for ever ¦ [ "$boot" != "$CARD_BOOT" ] ¦ false
held_unreadable ¦ refused ¦ a file nobody can read is no file ¦ || { card_refuse "$f is there and cannot be read"; return; } ¦ || return 0
inherited ¦ the usual file and no foreign parameter ¦ an inherited variable counts ¦ unset "$_card_name"¶ ¦ :¶
good ¦ green ¦ an exported function counts ¦ unset -f "$_card_name" ¦ :
sourced_in_a_function ¦ the caller's own names stay, the tables are for all ¦ the tables are the function's ¦ declare -gA CARD_PID ¦ declare -A CARD_PID
sourced_in_a_function ¦ the caller's own names stay, the tables are for all ¦ a name of the caller is used ¦ unset _card_name¶ ¦ unset _card_name card_name¶
stopped_before ¦ 99 ¦ STOPPED is not looked at ¦ [ ! -e "$CARD_STOPPED" ] || { card_stop ¦ true || { card_stop
stopped_during ¦ seen while it ran ¦ STOPPED is not looked at ¦ [ ! -e "$CARD_STOPPED" ] || { card_stop ¦ true || { card_stop
xid_during ¦ nothing more was started ¦ a second start is let through ¦ card_current "before $name" && card_look "before $name" || return 1 ¦ :
xid_after ¦ STOPPED says after the test.*51 ¦ nobody watches behind the end ¦ do card_look "$1" || return 1; sleep 0.2; done ¦ do sleep 0.2; done; return
xid_before ¦ status 99 ¦ the time before is not read ¦ card_scan "in the time before the start ($CARD_BACK)" "$o/before.log" ¦ :
gap_before ¦ status 99 ¦ the time before is not read for gaps ¦ card_scan "in the time before the start ($CARD_BACK)" "$o/before.log" ¦ CARD_GAPS=nothing card_scan before "$o/before.log"
log_unreadable ¦ status 99 ¦ a failed read counts as empty ¦ || { card_stop "the time before cannot be read in the kernel log"; return 1; } ¦ || true
gap ¦ STOPPED says gap.*Missed 7 ¦ a gap is passed over ¦ line=$(grep -aE -m1 "$CARD_GAPS" "$2") ¦ false
stream_dies ¦ STOPPED says stream .* has ended ¦ a dead stream is passed over ¦ card_alive "$CARD_STREAM" || ¦ true ||
stream_stalls ¦ STOPPED says Xid .*79 ¦ no second reading ¦ card_scan "$1" "$now" || return 1 ¦ :
stream_behind ¦ status 99 ¦ the stream need not be up to date ¦ grep -aFxvq -f "$now.told" "$now.all"; case $? in 1) ¦ case 1 in 1)
second_reading_fails ¦ status 99 ¦ a failed second reading is clean ¦ || { card_stop "$1: the kernel log cannot be read a second time"; return 1; } ¦ || return 0
place_gone ¦ STOPPED says place .* is gone ¦ the first record is not compared ¦ [ "$(head -1 "$o/kernel.log" | tr -d '\0')" = "__CURSOR=$CARD_PLACE" ] ¦ true
health_status ¦ status 99 ¦ the status is not looked at ¦ [ "${CARD_RC[$n]}" = 0 ] || { card_stop ¦ CARD_RC[$n]=0; true || { card_stop
health_two ¦ status 99 ¦ one good line is enough ¦ [ "$(grep -cE "$CARD_HEALTH_LINE" "$f")" = 1 ] ¦ true
health_other ¦ status 99 ¦ the answer is not read ¦ grep -qE "$CARD_HEALTHY" "$f" ¦ true
health_card ¦ status 99 ¦ the card is not compared ¦ [ "$(grep -cE "$CARD_HEALTH_NAMES" "$f")" = 1 ] ¦ true
health_after ¦ STOPPED says after the test: health.*Reboot ¦ no health behind the test ¦ card_healthy "$1" && card_look ¦ card_look
health_stuck ¦ STOPPED says health command does not end ¦ the health command has no limit ¦ || { card_stop "$1: the health command does not end"; return 1; } ¦ || :
limit_polite ¦ it finished its waits ¦ a signal instead of the file ¦ : > "$CARD_OUT/please-end" ¦ kill -TERM "$p"
limit_deaf ¦ it lives ¦ a kill behind the grace ¦ then card_note "$p" "${CARD_WHAT[$1]}" held ¦ then kill -KILL "$p"
outer_limit ¦ gpu.lock is the supervisor's now ¦ the lock is not taken over ¦ flock -x 9 8>&- & ¦ sleep 0 &
outer_limit ¦ STOPPED ¦ the supervisor is in the turn's group ¦ set -m; ( card_supervisor "$@" ) & sup=$!; set +m ¦ ( card_supervisor "$@" ) & sup=$!
front_killed ¦ it was asked and reaped ¦ a killed front is not noticed ¦ && [ -d "/proc/$$" ] || ¦ ||
hangs_anywhere ¦ 99 ¦ nobody says that the supervisor hangs ¦ { card_dog "$BASHPID" 8>&- 9>&- & dog=$!; ¦ {
supervisor_killed ¦ the program holds the turnstile ¦ the program does not hold the locks ¦ < /dev/null & CARD_PID ¦ < /dev/null 8>&- 9>&- & CARD_PID
child_left ¦ it still waits ¦ only the first process counts ¦ || kill -0 -- "-$p" 2>/dev/null; do ¦ ; do
strays ¦ it waits for the stray ¦ strays are not looked for ¦ while card_left; do ¦ while false; do
turnstile_taken ¦ given back ¦ somebody in the turnstile is passed over ¦ flock -n -x 8 || ¦ true ||
no_turn ¦ a shared turn is not enough ¦ any lock counts as ours ¦ grep -q 'FLOCK.*WRITE' "/proc/$1/fdinfo/9" 2>/dev/null ¦ true
lock_lost ¦ STOPPED says lock is lost ¦ the lock is not looked at ¦ card_holds || { sleep 0.5; card_holds; } ¦ true
also ¦ STOPPED says also says no ¦ the script's own question is not asked ¦ [ -z "$CARD_ALSO" ] || "$CARD_ALSO" ¦ true
stopped_unwritable ¦ loud ¦ nobody looks whether STOPPED was written ¦ [ -s "$CARD_STOPPED" ] || echo ¦ true || echo
stopped_unwritable ¦ gpu.held stays instead ¦ gpu.held goes without STOPPED ¦ if [ -z "$CARD_WHY" ] || [ -s "$CARD_STOPPED" ]; ¦ if true;
device ¦ two cards ¦ several cards are fine ¦ [ ${#at[@]} = 1 ] && [ "${at[0]}" = "$CARD_PCI" ] ¦ true
another_card ¦ status 99 ¦ the card is not looked at before each start ¦ && card_device > "$CARD_OUT/device" ¦
exchanged ¦ status 99 ¦ the program is not looked at before each start ¦ && card_program "$CARD_FILE" "$CARD_COMMIT" "$CARD_DIGEST" ¦
program ¦ no commit ¦ an empty commit is fine ¦ [[ $2 =~ ^[0-9a-f]{40}$ && $3 =~ ^[0-9a-f]{64}$ ]] ¦ true; set -- "$1" "$(cat "${1%/*}/COMMIT")" "$3"; true
program ¦ another digest ¦ the digest is not compared ¦ [ "$(timeout -k 2 60 sha256sum < "$1")" = "$3  -" ] ¦ true
no_channel ¦ refused ¦ any program may run ¦ grep -qaF "$CARD_CHANNEL" "$1" ¦ true
own_names ¦ refused: LD_PRELOAD=x ¦ a caller may undo the pinning ¦ card_stop "$name: ${1%%=*} would undo the pinning or the cleaning"; return 1;; ¦ ;;
name_twice ¦ status 99 ¦ a name may be used twice ¦ [ -z "${CARD_PID[$1]:-}" ] ¦ true
good ¦ nothing inherited ¦ the environment is inherited ¦ CARD_ENV=(env -i ¦ CARD_ENV=(env
strict_caller ¦ red ¦ the caller's options count ¦ set +eum +o pipefail; ¦ set -eu;
careless_caller ¦ red all the same ¦ a red program is forgotten ¦ [ "$n" = 0 ] || [ $rc != 0 ] || rc=1 ¦ :
red_test ¦ red ¦ the test's status is lost ¦ "the supervisor ends, $rc"; exit $rc ¦ "the supervisor ends, $rc"; exit 0
F
}

ROOT=$(mktemp -d "${TMPDIR:-/tmp}/card-step.XXXXXX") || exit 1
trap 'rm -rf -- "$ROOT"' EXIT
cd "$ROOT" || exit 1
one() { # <case> <folder>: rc 0 green
  ( B=$2 BAD=0 RC='' OUTER=180; mkdir -p "$B"; [ "$1" = outer_limit ] && OUTER=2
    stage; "case_$1"; : > "$B/go"; exit $BAD ) > "$2.txt" 2>&1; }
several() { while [ "$(jobs -rp | wc -l)" -ge "${JOBS:-14}" ]; do wait -n; done; }

if [ "${1:-}" = --faults ]; then
  mapfile -t all < <(faults); n=0
  for f in "${all[@]}"; do
    [ $# = 1 ] || [[ " ${*:2} " == *" ${f%% *} "* ]] || continue
    n=$((n + 1)); several
    ( d=$ROOT/f$n; python3 -Ic 'import sys
name, want, what, a, b = (x.strip(" ") if i < 3 else x[1:].removesuffix(" ").replace("¶", "\n") for i, x in enumerate((sys.argv[3] + " ").split("¦")))
s = open(sys.argv[1]).read(); assert a and s.count(a) == 1, "the text is there %d times" % s.count(a)
open(sys.argv[2] + ".lib", "w").write(s.replace(a, b)); open(sys.argv[2] + ".plan", "w").write("%s\n%s\n%s\n" % (name, want, what))' "$LIB" "$d" "$f" 2> "$d.why" && bash -n "$d.lib" 2>> "$d.why" || { echo "NOT PLANTED  ${f:0:90}: $(tail -1 "$d.why")" > "$d.result"; exit; }
      { read -r name; read -r wanted; read -r what; } < "$d.plan"; LIB=$d.lib
      if one "$name" "$d"; then echo "STILL GREEN  $name: $what"; else got=$(sed -n 's/^    not so: //p' "$d.txt" | head -1); [ "$got" = "$wanted" ] && echo "red as it should be  $name: $what: $got" || echo "RED BY ANOTHER ASSERTION  $name: $what: ${got:-none}, wanted $wanted"; fi > "$d.result" ) &
  done; wait
  cat "$ROOT"/f*.result | sort; red=$(cat "$ROOT"/f*.result | grep -c '^red as'); echo "$red of $n planted faults turned the assertion red that is there for them"; [ "$red" = "$n" ]; exit
fi
[ $# -gt 0 ] && all=("$@") || mapfile -t all < <(compgen -A function | sed -n 's/^case_//p')
for c in "${all[@]}"; do several; { one "$c" "$ROOT/$c"; echo $? > "$ROOT/$c.rc"; } & done; wait
bad=0; for c in "${all[@]}"; do
  if [ "$(cat "$ROOT/$c.rc")" = 0 ]; then echo "ok   $c"; else bad=$((bad + 1)); echo "RED  $c"; cat "$ROOT/$c.txt"; sed 's/^/      | /' "$ROOT/$c/said" 2>/dev/null | tail -20; fi
done; echo "${#all[@]} cases, $bad red"; [ $bad = 0 ]
