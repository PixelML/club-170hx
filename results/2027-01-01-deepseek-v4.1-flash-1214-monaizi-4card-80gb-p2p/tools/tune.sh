#!/bin/bash
# After the driver load. ACS stays on, because IOMMU translation is on.
set -u
nvidia-smi -pm 1; nvidia-smi -pl 140
for b in $(python3 -c 'import json,os;print(*json.load(open(os.environ.get("CMP_TOPOLOGY","topology.json")))["cards"])'); do setpci -s "$b" CAP_EXP+08.w=5000:7000; done   # MaxReadReq 4096
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g" 2>/dev/null; done
sysctl -qw kernel.numa_balancing=0 vm.swappiness=1
