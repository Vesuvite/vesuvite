#!/usr/bin/env bash
# vesuvite's start and memory on an AMD chip (RADV), one case at a time.
#   scripts/vk_radv_cases.sh                      rehearsal on llvmpipe: the byte case only, and the control that sync validation reports
#   scripts/vk_radv_cases.sh --faults             on llvmpipe: planted faults and the cases it cannot do; each has to fail by its own assertion
#   scripts/vk_radv_cases.sh --bundle <folder>    builds the program for the chip into the folder, for somebody to read
#   scripts/vk_radv_cases.sh --card <occupied|start|bytes|work> <program> <commit> <sha256> <new folder for the results>
# The run on the chip goes by scripts/card_step.sh: one turn, its own STOPPED, kernel log, health before and after. Only with the owner's "go".
# A case starts vesuvite's engine at most twice. A start submits nothing of its own (read in the code, not counted); the zeroing it leaves rides with the case's first list.
# Tested without a chip by scripts/test_vk_radv_cases.py.
here=$(readlink -f "$0"); here=${here%/*}
chip=(0000:0f:00.0 128) # PCI address and render node of the chip on this PC

occupied=radv_boot::an_address_that_is_taken_refuses_the_start_and_says_so
start=radv_boot::the_titles_start_on_radv_goes_by_way_l
bytes=radv_boot::bytes_go_both_ways_at_the_titles_addresses
work=radv_boot::a_dispatch_a_draw_and_a_ray_query_answer_as_computed
# name | a line its output must have. From the harmless to the drawing ones.
new() { echo "$1|radv case done: $2:"; }
declare -A case_of=([occupied]=$occupied [start]=$start [bytes]=$bytes [work]=$work)

# A lost device or a time limit is never a pass, and never a planted fault.
lost='ERROR_DEVICE_LOST|DeviceLost|[Dd]evice (is )?lost|does not say it is idle'
overtime='exit status: (124|137)|did not answer|fence timed out|did not end in'
complaint='VUID-|SYNC-HAZARD|VALIDATION (ERROR|WARNING)|Validation (Error|Warning)'

validation_settings() { # <folder>: the layer checks synchronization and says it on stdout
    printf '%s\n' "khronos_validation.validate_sync = true" "khronos_validation.debug_action = VK_DBG_LAYER_ACTION_LOG_MSG" \
        "khronos_validation.log_filename = stdout" "khronos_validation.report_flags = error,warn" >"$1/vk_layer_settings.txt"
}

# <case> <line it must have> <output> <status> <card|rehearsal>: says why not and fails unless the case ran, ended well and checked something.
passed() {
    local name=$1 want=$2 out=$3 rc=$4
    if grep -qE "$lost" <<<"$out"; then
        echo "RED, the device was lost or did not finish (status $rc)  $name"
    elif [[ $out == *"SKIPPED "* || $out == *"NOTHING CHECKED"* || $out != *"running 1 test"* ]]; then
        echo "RED, not checked (status $rc)  $name"
    elif [[ $name != *vk_control_* ]] && grep -qE "$complaint" <<<"$out"; then
        echo "RED, the validation layer says something (status $rc)  $name"
    elif [[ $rc != 0 || $out != *"test result: ok. 1 passed"* || $out != *"$want"* ]]; then
        echo "RED (status $rc)  $name"
    elif [[ $name == radv_boot::* && $out != *"ended: "* ]]; then
        echo "RED, no checked end (status $rc)  $name"
    elif [[ $5 == card ]] && ! grep -qE '(^|\.\.\. )device .*, radv ' <<<"$out"; then
        echo "RED, not by RADV (status $rc)  $name"
    else
        echo "green  $name"
        grep -E "(^|\.\.\. )device .*, radv |^device |case done:|^ended: |^way L|a small card|^bytes time:" <<<"$out"
        return 0
    fi
    grep -m5 -E "$complaint|$lost" <<<"$out"
    tail -30 <<<"$out"
    return 1
}

# ---- the chip ----
# Any new line of amdgpu in the kernel log since the step began stops, not the signs of a fault alone.
# The stream is the journal's export. Its first record is the cursor's own, from before the step; a MESSAGE with bytes that are no text is a name line, 8 bytes of length and the bytes.
export_without_amdgpu='
import re, sys
data = open(sys.argv[1], "rb").read()
signs = re.compile(sys.argv[2].encode())
at = records = 0
while at < len(data):
    end = data.find(b"\n", at)
    if end < 0:
        sys.exit(records > 0 and b"amdgpu" in data[at:] and not data.startswith(b"MESSAGE=", at))
    if end == at:
        records, at = records + 1, at + 1
        continue
    name, equals, value = data[at:end].partition(b"=")
    at = end + 1
    if not equals:
        size = int.from_bytes(data[at:at + 8], "little")
        value, at = data[at + 8:at + 8 + size], at + 8 + size + 1
    if records and name == b"MESSAGE" and b"amdgpu" in value and not (equals and signs.search(b"MESSAGE=" + value)):
        sys.exit(1)
'
# A fault sign in text form is left to the frame's own scan, so that it is named by its line; a reading that fails is a stop too.
radv_no_amdgpu_line() { python3 -SIc "$export_without_amdgpu" "$CARD_OUT/kernel.log" "$CARD_SIGNS"; }

steps() { # <case>, under the frame's supervisor
    local name=${case_of[$1]} log=$CARD_OUT/log
    card_env "$CARD_OUT" || return
    validation_settings "$CARD_OUT"
    CARD_ENV+=(VK_LAYER_SETTINGS_PATH="$CARD_OUT")
    card_start case "$log" VSV_VK_REQUIRE_DEVICE=1 VSV_RADV_NODE="$CARD_NODE" --exact "$name" --ignored --nocapture --test-threads=1 &&
        card_wait case 60 30
    card_watched "after $1" || return 1
    passed "$name" "radv case done: $1:" "$(cat "$log")" "${CARD_RC[case]:-none}" card
}

# <case> <program> <commit> <sha256> <folder>, outside and inside the turn
chip_frame() {
    . "$here/card_step.sh"
    . "$here/card_amd.sh"
    card_amd "${chip[@]}"
    CARD_ALSO=radv_no_amdgpu_line
    [[ $# == 5 && -n ${case_of[$1]:-} ]] || { echo "usage: --card <occupied|start|bytes|work> <program> <commit> <sha256> <new folder for the results>" >&2; exit 64; }
    card_device && card_program "$2" "$3" "$4" || exit 64
}

case "${1:-}" in
    --card)
        chip_frame "${@:2}"
        [[ $6 == /* && $3 == /* ]] || { echo "REFUSED: the program and the folder are given by their whole paths" >&2; exit 64; }
        [[ ! -e $6 ]] || { echo "REFUSED: $6 is there; each step has a new folder" >&2; exit 64; }
        mkdir -p "${CARD_STOPPED%/*}" || exit 64
        card_turn "$here/vk_radv_cases.sh" --inside "${@:2}"
        rc=$?
        echo "$2: status $rc, results in $6"
        exit $rc ;;
    --inside)
        chip_frame "${@:2}"
        card_supervised "$6" steps "$2"
        exit ;;
esac

# ---- no chip from here on ----
set -uo pipefail
mode=rehearsal
case "${1:-}" in
    "") ;;
    --faults) mode=faults ;;
    --bundle) mode=bundle; folder=${2:?usage: $0 --bundle <folder>} ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

# Nothing about the device or the layers is inherited.
unset VSV_ALIAS_SHARE VSV_PLACED_MAPS VSV_RADV_FAULT VSV_RADV_REHEARSAL VSV_RADV_NODE VSV_TEST_CARD VSV_TEST_ISOLATED CARD_STOP_FILE VSV_VK_DEVICE \
    VSV_VK_DEBUG VSV_VK_DESTROY_DEVICE_AT_EXIT VSV_VK_FINAL_SET VSV_VK_COMPUTE_OBJECTS VSV_NO_FINAL_SET_BLOCK VK_ADD_DRIVER_FILES VK_INSTANCE_LAYERS \
    VK_LOADER_LAYERS_ENABLE VK_LOADER_DRIVERS_SELECT VK_LOADER_DRIVERS_DISABLE MESA_VK_DEVICE_SELECT DRI_PRIME __NV_PRIME_RENDER_OFFLOAD RADV_DEBUG
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
export VSV_VK_REQUIRE_DEVICE=1 VSV_TEST_ISOLATED=1
if [[ $mode != bundle ]]; then
    summary=$(timeout 30 vulkaninfo --summary 2>/dev/null) || { echo "STOP: vulkaninfo failed, nothing is run" >&2; exit 3; }
    names=$(sed -n 's/^[[:space:]]*deviceName[[:space:]]*=[[:space:]]*//p' <<<"$summary")
    [[ $(grep -c . <<<"$names") == 1 && $names == *llvmpipe* ]] || { echo "STOP: not llvmpipe alone, nothing is run: ${names:-no device listed}" >&2; exit 3; }
    echo "device: $names"
fi

cd "$here/.." || exit 2
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/opt/vesuvite-lab/targets/boot-a2c} CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-6}
if [[ $mode == bundle ]]; then
    changed=$(git status --porcelain --untracked-files=no) || exit 2
    [[ -z $changed ]] || { echo "the tree has changes that no commit holds:" >&2; echo "$changed" >&2; exit 2; }
fi
built=$(timeout 1800 cargo test --profile gpu-test -p vesuvite-gpu-vk --test vk_smoke --no-run 2>&1) || { tail -40 <<<"$built"; echo "the build failed" >&2; exit 2; }
bin=$(sed -n 's/.*Executable .*(\(.*vk_smoke-[0-9a-f]*\))$/\1/p' <<<"$built")
[[ -x $bin ]] || { echo "no test program found in the build's output" >&2; exit 2; }

if [[ $mode == bundle ]]; then
    mkdir -p "$folder" && cp "$bin" "$folder/vk_smoke" && git rev-parse HEAD >"$folder/COMMIT" || exit 2
    folder=$(readlink -f "$folder")
    digest=$(sha256sum <"$folder/vk_smoke") || exit 2
    for name in occupied start bytes work; do
        echo "$here/vk_radv_cases.sh --card $name $folder/vk_smoke $(cat "$folder/COMMIT") ${digest%% *} $folder/result-$name"
    done
    exit 0
fi

export VSV_RADV_REHEARSAL=1
settings=$(mktemp -d) || exit 2
trap 'rm -rf "$settings"' EXIT
validation_settings "$settings"
export VK_LAYER_SETTINGS_PATH=$settings
case $mode in
    rehearsal) cases=("multipass_barriers::vk_control_two_unordered_copies_are_a_hazard|SYNC-HAZARD-WRITE-AFTER-WRITE" "$(new "$bytes" bytes)") ;;
    faults) cases=(
        "$occupied|-|the address is not taken"
        "$start|-|is not L"
        "$work|-|the set needs 393216"
        "$bytes|byte|the card does not read what the CPU wrote"
        "$bytes|write|wrong words of the card's 1 KiB"
        "$bytes|zero|the view pool is not zero") ;;
esac

planned=${#cases[@]} run=0 green=0
for entry in "${cases[@]}"; do
    IFS='|' read -r name want planted_text <<<"$entry"
    args=(--exact "$name" --nocapture --test-threads=1 --ignored)
    if [[ $name == *vk_control_* ]]; then
        out=$(VSV_VK_DEBUG=1 timeout -k 5 90 "$bin" "${args[@]}" 2>&1)
    elif [[ $mode == faults && $want != - ]]; then
        out=$(VSV_RADV_FAULT=$want timeout -k 5 90 "$bin" "${args[@]}" 2>&1)
    else
        out=$(timeout -k 5 90 "$bin" "${args[@]}" 2>&1)
    fi
    rc=$?
    run=$((run + 1))
    if [[ $mode == faults ]]; then
        if [[ $rc == 101 && $out == *"1 failed"* && $out == *"$planted_text"* ]] && ! grep -qE "$lost|$overtime|$complaint" <<<"$out"; then
            green=$((green + 1)); echo "RED as planted  $want  $name"
            grep -m1 -A3 "case_in_a_process_of_its_own' .* panicked" <<<"$out"
        else
            echo "NOT the planted assertion (status $rc)  $want  $name"; tail -30 <<<"$out"; break
        fi
    elif passed "$name" "$want" "$out" "$rc" rehearsal; then
        green=$((green + 1))
    else
        break
    fi
done

[[ $mode == rehearsal ]] && echo "llvmpipe: of the chip's ${#case_of[@]} cases 1 was run; the title's start, records and way L need the chip"
echo "$mode: planned $planned, run $run, green $green, not run $((planned - run))"
[[ $green == "$planned" ]]
