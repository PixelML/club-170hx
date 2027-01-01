#!/bin/bash
# One driver load. Needs: layout applied, kexec done, no nvidia module loaded, no writable disk mounted.
set -euo pipefail
KO=${KO:?path to the nvidia.ko built by driver/build.sh}; UVM=${UVM:?path to nvidia-uvm.ko from the same build}
[ -z "$(lsmod | grep '^nvidia')" ] || { echo "nvidia already loaded"; exit 1; }
grep -qw 'iommu=pt' /proc/cmdline && { echo "boot without iommu=pt: translation must stay on"; exit 1; }
W='RMPcieP2PType=1;RmForceEnableGen2=1;RMPcieLinkSpeed=0x5;CmpGen3=1;RmGspBootRetryAttempts=1'
# Do not add RMForceStaticBar1: static BAR1 turns itself on when BAR1 is larger than the card memory.
insmod "$KO" "NVreg_RegistryDwords=$W"; insmod "$UVM"
nvidia-smi --query-gpu=index,memory.total,temperature.gpu --format=csv
dmesg | grep -E 'CMP_BAR1_SIZE|CMP_STATIC_BAR1'
[ "$(dmesg | grep -c 'CMP_STATIC_BAR1: on')" -eq 4 ] || { echo "static BAR1 is not on for 4 cards"; exit 1; }
if dmesg | grep -E 'Assertion failed|CMP_P2P_GUARD|GSP_INIT.*fail|Oops|\] BUG:|Xid'; then echo "KERNEL LOG NOT CLEAN"; exit 1; fi
nvidia-smi -pm 1   # keeps the cards initialised: a new init would reset the size register again
