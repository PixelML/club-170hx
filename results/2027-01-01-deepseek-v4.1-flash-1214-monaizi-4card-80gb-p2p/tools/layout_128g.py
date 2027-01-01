#!/usr/bin/env python3
"""Program a CMP 170HX PCIe layout that fits a full 128 GB BAR1 per card (80 GB VFI geometry).

Run with no driver bound to the GPUs, then kexec so the kernel adopts the
layout as firmware assignments. Fails closed (exit 2, hardware untouched)
if 0xDCC=0x8000000B does not advertise 128 GB (bit 21) in 0xBBC on the first card.

The PCI map comes from topology.json (see topology.example.json); the original run had it inline.
"""
import json
import os
import subprocess
import sys

G = 1 << 30
M = 1 << 20
BAR1 = 128 * G
BAR3 = 32 * M

# card BDF -> (downstream port, 128 GB-aligned BAR1 base, 32 MB-aligned BAR3 base), from topology.json
_T = json.load(open(os.environ.get("CMP_TOPOLOGY", "topology.json")))
CARDS = {c: (v["port"], int(v["bar1"], 16), int(v["bar3"], 16)) for c, v in _T["cards"].items()}
UPSTREAM = _T["bridges"]
DRY = "--dry-run" in sys.argv
UNLOCK = "--unlock" in sys.argv
CMP_IDS = ("0x10de", "0x20c2")


def sysfs(bdf, attr):
    with open(f"/sys/bus/pci/devices/0000:{bdf}/{attr}") as f:
        return f.read().strip()


def refuse(msg):
    """Exit 2: nothing was moved."""
    print(f"{msg}; layout not applied", file=sys.stderr)
    sys.exit(2)


def check_topology():
    """Refuse to touch anything unless the cards sit exactly where the layout expects."""
    for card, (port, bar1, bar3) in CARDS.items():
        if not os.path.exists(f"/sys/bus/pci/devices/0000:{card}"):
            refuse(f"{card} not present")
        if (sysfs(card, "vendor"), sysfs(card, "device")) != CMP_IDS:
            refuse(f"{card} is not a CMP 170HX")
        if os.path.exists(f"/sys/bus/pci/devices/0000:{card}/driver"):
            refuse(f"{card} already has a driver bound")
        parent = os.path.basename(os.path.dirname(os.path.realpath(f"/sys/bus/pci/devices/0000:{card}")))
        if parent != f"0000:{port}":
            refuse(f"{card} sits behind {parent}, expected {port}")
        assert bar1 % BAR1 == 0, f"{card} BAR1 not 128 GB aligned"
        assert bar3 % BAR3 == 0, f"{card} BAR3 not 32 MB aligned"


def readpci(bdf, reg):
    return subprocess.check_output(["setpci", "-s", bdf, reg], text=True).strip()


def setpci(bdf, reg, val):
    arg = f"{reg}={val}"
    print(f"setpci -s {bdf} {arg}")
    if not DRY:
        subprocess.run(["setpci", "-s", bdf, arg], check=True)


def card_range(bar1, bar3):
    return min(bar1, bar3), max(bar1 + BAR1, bar3 + BAR3) - 1


def set_window(bdf, base, limit):
    assert base % M == 0 and (limit + 1) % M == 0
    setpci(bdf, "0x24.w", f"{((base >> 16) & 0xfff0) | 1:04x}")
    setpci(bdf, "0x26.w", f"{((limit >> 16) & 0xfff0) | 1:04x}")
    setpci(bdf, "0x28.l", f"{base >> 32:08x}")
    setpci(bdf, "0x2c.l", f"{limit >> 32:08x}")


def set_bar64(bdf, reg_lo, addr):
    setpci(bdf, f"{reg_lo:#x}.l", f"{(addr & 0xffffffff) | 0xc:08x}")
    setpci(bdf, f"{reg_lo + 4:#x}.l", f"{addr >> 32:08x}")


check_topology()

# Fail-closed probe: verify 0xDCC=0x8000000B unlocks bit 21 (128 GB) in 0xBBC BEFORE touching any BAR or bridge.
if UNLOCK and not DRY:
    probe_card = next(iter(CARDS))
    orig_724 = readpci(probe_card, "0x724.l")
    orig_dcc = readpci(probe_card, "0xdcc.l")
    setpci(probe_card, "0x724.l", "00000030")
    setpci(probe_card, "0xdcc.l", "8000000b")
    bbc = int(readpci(probe_card, "0xbbc.l"), 16)
    print(f"probe {probe_card}: orig_724=0x{orig_724} orig_dcc=0x{orig_dcc} -> 0xbbc=0x{bbc:08x} bit21={(bbc >> 21) & 1}")
    if not (bbc & (1 << 21)):
        setpci(probe_card, "0xdcc.l", orig_dcc)
        setpci(probe_card, "0x724.l", orig_724)
        refuse(f"128 GB ReBAR bit 21 not advertised in 0xBBC=0x{bbc:08x}")

for card, (port, bar1, bar3) in CARDS.items():
    setpci(card, "COMMAND", "0000:0006")  # memory/bus-master decode off
    if UNLOCK:
        # Open ReBAR capability up to 128 GB (0x8000000B), then select size 17 (0x11 = 128 GB).
        setpci(card, "0x724.l", "00000030")
        setpci(card, "0xdcc.l", "8000000b")
        setpci(card, "0xbc0.w", "1100:3f00")  # ReBAR ctrl BAR1 size field = 17 (128 GB)
    set_bar64(card, 0x14, bar1)           # BAR1 (128 GB)
    set_bar64(card, 0x1c, bar3)           # BAR3 (32 MB)
    set_window(port, *card_range(bar1, bar3))

for bridge, cards in UPSTREAM.items():
    ranges = [card_range(CARDS[c][1], CARDS[c][2]) for c in cards]
    set_window(bridge, min(r[0] for r in ranges), max(r[1] for r in ranges))
