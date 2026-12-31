#!/usr/bin/env bash
# The shared RAM cases of vk_smoke, one by one, to the first that is not green.
# On a real card these cases run ONLY through this script: a green plain vk_smoke run is no check of them.
#   scripts/vk_shared_ram_cases.sh                                   rehearsal on llvmpipe
#   scripts/vk_shared_ram_cases.sh --faults                          planted faults on llvmpipe; each has to fail by its own assertion
#   scripts/vk_shared_ram_cases.sh --build <folder>                  builds the program a reader and then the card get
#   scripts/vk_shared_ram_cases.sh --card <folder> <commit> <sha256> [case..]
#                                  the real run on the RTX 4090, in the card frame (card_step.sh), in two turns; all ten, or the cases named
#                                  (mapped refused start shader areas small read write ended back)
# Tested without a card by scripts/test_vk_shared_ram_cases.py.
# The frame is sourced first of all, for the card alone: it pins PATH, which the other modes need as it is.
case "${1:-}" in
    # shellcheck source=card_step.sh
    --card | --inside) . "${0%/*}/card_step.sh" ;;
esac
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
# Not named card_*: the frame clears the name card_name, and every CARD_ one, when it is sourced.
device_name="NVIDIA GeForce RTX 4090"
device_pci=0000:01:00.0
# The time of the last restart of the PC that the card work counts from: a sign of the driver since is a no.
baseline=/opt/vesuvite-lab/xid-baseline

shader=shared_ram::shader_alone::the_cases_shader_reads_and_writes_only_where_it_is_told
start=shared_ram::the_titles_start_with_shared_ram_imports_all_it_makes
read_=shared_ram::the_card_reads_what_the_cpu_wrote_at_the_titles_address
write_=shared_ram::the_card_writes_beside_the_cpus_bytes_in_one_page
back=shared_ram::memory_given_back_while_the_card_works_comes_back_at_its_address
ended=shared_ram::a_device_that_ends_with_memory_held_gives_the_pages_back
mapped=fixed_memory::card_memory_at_the_titles_address_shows_the_card_what_the_cpu_writes
refused=fixed_memory::a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles
areas=buffer_areas::what_the_title_writes_at_its_address_the_card_reads_there_and_neighbours_stay_apart
small=buffer_areas::a_small_card_reads_the_same_from_small_areas_and_from_ram
# id | name | a line its output must have. The safety reader's order 7 8 2 1 9 10 3 4 6 5.
case_mapped="mapped|$mapped|BY DESIGN with VSV_PLACED_MAPS=off"
case_refused="refused|$refused|BY DESIGN with VSV_PLACED_MAPS=off"
case_start="start|$start|shared_ram case done: start:"
case_shader="shader|$shader|test result: ok"
case_areas="areas|$areas|by design with VSV_PLACED_MAPS=off"
case_small="small|$small|by design with VSV_PLACED_MAPS=off"
case_read="read|$read_|shared_ram case done: cpu_to_card:"
case_write="write|$write_|shared_ram case done: card_to_cpu:"
case_ended="ended|$ended|shared_ram case done: end_held:"
case_back="back|$back|shared_ram case done: give_back:"
# Two turns: a step of the frame has 170 s (CARD_MOST), and ten cases with 10 s of watching each do not fit.
turn1=("$case_mapped" "$case_refused" "$case_start" "$case_shader" "$case_areas")
turn2=("$case_small" "$case_read" "$case_write" "$case_ended" "$case_back")

# A lost device or a time limit is never a pass, and never a planted fault.
lost='ERROR_DEVICE_LOST|DeviceLost|[Dd]evice (is )?lost'
overtime='exit status: (124|137)|did not answer|fence timed out'
# The whole line a checked end prints (card_case.rs): a summary that merely ends in "ended" is not one.
teardown='ended: idle reached, device destroyed, instance destroyed(, [1-9][0-9]* windows without pages)?'

# <status> <output> <line it must have>: whether a case is green; says which and shows why.
judge() {
    local rc=$1 out=$2 want=$3
    if grep -qE "$lost" <<<"$out"; then
        echo "RED, the device was lost (rc $rc)"
    elif [[ $out == *"SKIPPED "* || $out == *"NOTHING CHECKED"* || $out != *"running 1 test"* ]]; then
        echo "RED, not checked (rc $rc)"
    elif [[ $rc == 0 && $out == *"test result: ok. 1 passed"* && $out == *"$want"* ]] && grep -qxE "$teardown" <<<"$out" &&
        { [[ ${mode} != card ]] || [[ $out == *"card: $device_name by NVIDIA"* ]]; }; then
        echo "green"
        grep -E "IMPORTED|case done:|BY DESIGN|^card: |^ended: " <<<"$out"
        return 0
    else
        echo "RED (rc $rc)"
    fi
    tail -30 <<<"$out"
    return 1
}

# The cases the card run was asked for; none named is all.
only=()
chosen() { [[ ${#only[@]} == 0 || " ${only[*]} " == *" $1 "* ]]; }
# How many of the cases in the entries given are asked for.
count() {
    local entry n=0
    for entry in "$@"; do chosen "${entry%%|*}" && n=$((n + 1)); done
    echo "$n"
}

# The cases of one turn, supervised by the frame.
card_cases() {
    local entry id name want
    local -n cases=turn$1
    card_env "$CARD_OUT/box" || return 64
    for entry in "${cases[@]}"; do
        IFS='|' read -r id name want <<<"$entry"
        chosen "$id" || continue
        echo "started $id" >>"$results"
        card_start "$id" "$CARD_OUT/$id.log" VSV_VK_REQUIRE_DEVICE=1 VSV_PLACED_MAPS=off VSV_TEST_ISOLATED=1 "VSV_TEST_CARD=$device_name" \
            --exact "$name" --nocapture --test-threads=1 || return 1
        card_wait "$id" 60 30 || return 1
        # Ten seconds of looking and the health, red or not.
        card_watched "after $id" || return 1
        echo "== $name"
        judge "${CARD_RC[$id]}" "$(cat "$CARD_OUT/$id.log")" "$want" || return 1
        echo "green $id" >>"$results"
    done
}

mode=rehearsal
case "${1:-}" in
    "") ;;
    --faults) mode=faults ;;
    --build)
        [[ $# == 2 ]] || { echo "usage: $0 --build <folder>" >&2; exit 2; }
        cd "$here/.." || exit 2
        [[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "REFUSED: the tree has changes, so no commit names the program" >&2; exit 64; }
        commit=$(git rev-parse HEAD) || exit 2
        export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/opt/vesuvite-lab/targets/boot-w1c} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-6}
        built=$(timeout 1800 cargo test --profile gpu-test -p vesuvite-gpu-vk --test vk_smoke --no-run 2>&1) || { tail -40 <<<"$built"; echo "the build failed" >&2; exit 2; }
        bin=$(sed -n 's/.*Executable .*(\(.*vk_smoke-[0-9a-f]*\))$/\1/p' <<<"$built")
        [[ -x $bin ]] || { echo "no test program found in the build's output" >&2; exit 2; }
        mkdir -p "$2" && cp -- "$bin" "$2/vk_smoke" && echo "$commit" >"$2/COMMIT" || exit 2
        digest=$(sha256sum <"$2/vk_smoke" | cut -c1-64)
        echo "to read, then: $here/$(basename "$0") --card $(realpath "$2") $commit $digest"
        exit 0
        ;;
    --card | --inside)
        mode=card
        [[ $# -ge 4 ]] || { echo "usage: $0 --card <folder> <commit> <sha256> [case..]" >&2; exit 2; }
        folder=$(realpath -- "$2") commit=$3 digest=$4
        # --inside has the turn and the run's folder ahead of the cases' names.
        if [[ $1 == --inside ]]; then only=("${@:7}"); else only=("${@:5}"); fi
        ids=" "
        for entry in "${turn1[@]}" "${turn2[@]}"; do ids+="${entry%%|*} "; done
        for id in "${only[@]}"; do [[ $id != *" "* && $ids == *" $id "* ]] || { echo "REFUSED: no case is named '$id'; there are:$ids" >&2; exit 64; }; done
        card_nvidia "$device_pci"
        since=$(cat "$baseline" 2>/dev/null)
        [[ $since =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}:[0-9]{2}$ ]] || { echo "REFUSED: no time to count from in $baseline: '$since'" >&2; exit 64; }
        CARD_BACK=$since
        # Outside and inside the turn.
        card_device && card_program "$folder/vk_smoke" "$commit" "$digest" || exit 64
        if [[ $1 == --inside ]]; then
            results=$6/results
            card_supervised "$6/turn$5" card_cases "$5"
            exit
        fi
        run=$folder/run-$(date +%Y%m%d-%H%M%S)-$$
        mkdir -p "$run" && : >"$run/results" || exit 2
        rc=0
        for turn in 1 2; do
            declare -n of_turn=turn$turn
            [[ $(count "${of_turn[@]}") != 0 ]] || continue
            card_turn "$here/$(basename "$0")" --inside "$folder" "$commit" "$digest" "$turn" "$run" "${only[@]}"
            rc=$?
            [[ $rc == 0 ]] || break
        done
        unset -n of_turn
        planned=$(count "${turn1[@]}" "${turn2[@]}")
        ran=$(grep -c '^started ' "$run/results")
        green=$(grep -c '^green ' "$run/results")
        echo "card: planned $planned, run $ran, green $green, red $((ran - green)), not run $((planned - ran)), logs in $run"
        [[ $rc == 0 && $green == "$planned" ]] && exit 0
        exit $((rc ? rc : 1))
        ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

# From here on llvmpipe alone: nothing about the device or the layers is inherited.
unset VSV_ALIAS_SHARE VSV_SHARED_RAM_FAULT VSV_SHARED_RAM_REHEARSAL VSV_TEST_CARD VSV_VK_DEVICE VSV_VK_DESTROY_DEVICE_AT_EXIT \
    VSV_VK_FINAL_SET VSV_VK_COMPUTE_OBJECTS VK_ADD_DRIVER_FILES VK_INSTANCE_LAYERS VK_LOADER_LAYERS_ENABLE VK_LOADER_DRIVERS_SELECT \
    VK_LOADER_DRIVERS_DISABLE MESA_VK_DEVICE_SELECT DRI_PRIME __NV_PRIME_RENDER_OFFLOAD
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
devices=$(timeout 30 vulkaninfo --summary 2>/dev/null | sed -n 's/^[[:space:]]*deviceName[[:space:]]*=[[:space:]]*//p')
if [[ $(grep -c . <<<"$devices") != 1 || $devices != *llvmpipe* ]]; then
    echo "not llvmpipe alone, nothing is run: ${devices:-no device listed}" >&2
    exit 3
fi
echo "device: $devices"
export VSV_VK_REQUIRE_DEVICE=1 VSV_PLACED_MAPS=off VSV_TEST_ISOLATED=1 VSV_SHARED_RAM_REHEARSAL=1

cd "$here/.." || exit 2
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/opt/vesuvite-lab/targets/boot-w1c} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-6}
built=$(timeout 1800 cargo test --profile gpu-test -p vesuvite-gpu-vk --test vk_smoke --no-run 2>&1) || { tail -40 <<<"$built"; echo "the build failed" >&2; exit 2; }
bin=$(sed -n 's/.*Executable .*(\(.*vk_smoke-[0-9a-f]*\))$/\1/p' <<<"$built")
[[ -x $bin ]] || { echo "no test program found in the build's output" >&2; exit 2; }

if [[ $mode == rehearsal ]]; then
    # llvmpipe has no records interface, which the title's start of the areas' cases needs, and ignores a held address.
    entries=("$case_mapped" "$case_start" "$case_shader" "$case_read" "$case_write" "$case_ended" "$case_back")
else
    entries=(
        "switch|$start|the switch VSV_PLACED_MAPS=off is not on"
        "import|$start|four segments of list memory, imported"
        "byte|$read_|the card does not read what the CPU wrote"
        "write|$write_|wrong words of the card's 1 KiB"
        "held|$ended|pages are not given back"
        "idle|$back|the card had finished before all this was done")
fi

# Longer than any limit inside a case (5 + 60 s for a case's own child), so that the child is reaped by its parent.
outer=90
planned=${#entries[@]} run=0 green=0 red=0
for entry in "${entries[@]}"; do
    IFS='|' read -r id name want <<<"$entry"
    fault=
    [[ $mode == faults ]] && fault=VSV_SHARED_RAM_FAULT=$id
    out=$(env ${fault:+"$fault"} timeout -k 5 "$outer" "$bin" --exact "$name" --nocapture --test-threads=1 2>&1)
    rc=$?
    run=$((run + 1))
    if [[ $mode == rehearsal ]]; then
        echo "== $name"
        judge "$rc" "$out" "$want" || { red=$((red + 1)); break; }
    elif [[ $rc == 101 && $out == *"1 failed"* && $out == *"$want"* ]] && ! grep -qE "$lost|$overtime" <<<"$out"; then
        echo "RED as planted  $id  $name"
        grep -m1 -A3 "case_in_a_process_of_its_own' .* panicked" <<<"$out"
    else
        echo "NOT the planted assertion (rc $rc)  $id  $name"
        tail -30 <<<"$out"
        red=$((red + 1))
        break
    fi
    green=$((green + 1))
done
[[ $mode == rehearsal ]] && echo "llvmpipe: the cases only a card can run were not planned here"
echo "$mode: planned $planned, run $run, green $green, red $red, not run $((planned - run))"
[[ $green == "$planned" ]]
