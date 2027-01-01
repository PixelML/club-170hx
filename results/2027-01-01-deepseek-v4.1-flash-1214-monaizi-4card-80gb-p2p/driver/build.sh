#!/bin/bash
# Stock NVIDIA 615.71.09 source + the patch in this folder -> nvidia.ko and nvidia-uvm.ko. Installs nothing.
set -euo pipefail
K=${K:-$(uname -r)}; H=${H:-/usr/src/linux-headers-$K}; D=$(cd "$(dirname "$0")" && pwd); W=${W:-$PWD/open-gpu-kernel-modules-615.71.09}
curl -L --fail -o src.tgz https://github.com/NVIDIA/open-gpu-kernel-modules/archive/refs/tags/615.71.09.tar.gz
echo "caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a  src.tgz" | sha256sum -c
mkdir "$W"; tar xzf src.tgz -C "$W" --strip-components=1; cd "$W"
patch -p1 < "$D/cmp170hx-615.71.09-80gb-bar1-p2p.patch"
make -C src/nvidia -j"$(nproc)"; make -C src/nvidia-modeset -j"$(nproc)"
make -j"$(nproc)" SYSSRC="$H" SYSOUT="$H" modules
ls -l kernel-open/*.ko
