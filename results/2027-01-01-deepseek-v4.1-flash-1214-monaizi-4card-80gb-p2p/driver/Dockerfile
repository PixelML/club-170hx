# Toolchain used for the kernel modules (GCC 14.2.0). Kernel headers come from the host.
FROM debian:trixie
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ make bc kmod libelf1t64 libdw1t64 zlib1g libssl3t64 xz-utils patch binutils pahole curl ca-certificates
