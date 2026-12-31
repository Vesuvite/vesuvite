# card_amd.sh   To be sourced behind card_step.sh: the parameters of an AMD chip on the driver amdgpu, the same names card_nvidia sets.
#   . scripts/card_step.sh; . scripts/card_amd.sh; card_amd 0000:0f:00.0 128
# amdgpu says nothing like a recovery action. The health asked: the chip is on the bus under amdgpu, the render node is its own, and it answers a read of its load.
# NOT SEEN: a chip that is wedged and still answers that read; and CARD_SIGNS_AMD was never seen at a real fault.
# The turn's line, gpu.lock and gpu.held are the frame's, shared with the 4090: a chip test that does not end holds them.

card_amd() { # <PCI address> <render node number>
  CARD_PCI=$1 CARD_NODE=$2 CARD_KMOD=amdgpu CARD_ICD=/usr/share/vulkan/icd.d/radeon_icd.json CARD_SIGNS=$CARD_SIGNS_AMD
  CARD_HEALTH=(bash -c 'd=$1/bus/pci/devices/$2
    grep "^PCI_SLOT_NAME=" "$d/uevent" && driver=$(readlink -f "$d/driver") && [ -e "$d/drm/renderD$3" ] && busy=$(cat "$d/gpu_busy_percent") &&
    echo "state: driver ${driver##*/}, render node $3, busy $busy"' card-amd-health "$CARD_SYSFS" "$1" "$2")
  CARD_STOPPED=$CARD_VESUVITE/records/amd-boot/STOPPED   # the chip's own: a stop here does not block the 4090, nor the other way round
  CARD_HEALTH_NAMES="^PCI_SLOT_NAME=$1\$" CARD_HEALTH_LINE='^state:' CARD_HEALTHY="^state: driver amdgpu, render node $2, busy [0-9]+\$"
}
