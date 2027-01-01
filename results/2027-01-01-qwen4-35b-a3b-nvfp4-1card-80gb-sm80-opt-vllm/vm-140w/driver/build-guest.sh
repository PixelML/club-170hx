#!/bin/bash
# Run INSIDE the guest. Stock NVIDIA 615.71.09 source + 2 patches -> kernel modules. Installs nothing.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../../../.." && pwd); K=${K:-$(uname -r)}; H=${H:-/usr/src/linux-headers-$K}
W=${W:-$PWD/open-gpu-kernel-modules-615.71.09}
curl -L --fail -o src.tgz https://github.com/NVIDIA/open-gpu-kernel-modules/archive/refs/tags/615.71.09.tar.gz
echo "caf48cda7d5fe7374d1d24ca4a90efb4dc783eefabfad5fa4b64fdc24213b62a  src.tgz" | sha256sum -c
mkdir "$W"; tar xzf src.tgz -C "$W" --strip-components=1; cd "$W"
patch -p1 < "$R/results/2027-01-01-deepseek-v4.1-flash-1214-monaizi-4card-80gb-p2p/driver/cmp170hx-615.71.09-80gb-bar1-p2p.patch"
patch -p1 < "$D/0001-cmp-small-bar1-passthrough.patch"
make -j"$(nproc)" SYSSRC="$H" SYSOUT="$H" modules
ls -l kernel-open/*.ko
