#!/usr/bin/env python3
"""Verify 0 register spills / 0 stack frame across all Humming JIT cubins."""
import glob, json, os, re, subprocess, sys

cdir = sys.argv[1]
out_json = sys.argv[2] if len(sys.argv) > 2 else None
cubins = sorted(glob.glob(f"{cdir}/**/*.cubin", recursive=True) + glob.glob(f"{cdir}/**/*.so", recursive=True))
report = {"cache_dir": cdir, "files": len(cubins), "kernels": 0, "spills": []}
for cb in cubins:
    p = subprocess.run(["cuobjdump", "--dump-resource-usage", cb], capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if "REG:" in line and "STACK:" in line:
            report["kernels"] += 1
            m = re.search(r"STACK:(\d+)", line)
            st = int(m.group(1)) if m else 0
            if st != 0 or ("SPILL" in line and not re.search(r"SPILL:0\b", line)):
                report["spills"].append({"file": os.path.basename(cb), "line": line.strip()})
report["zero_spill_pass"] = (report["kernels"] > 0 and len(report["spills"]) == 0)
print(json.dumps(report))
if out_json:
    json.dump(report, open(out_json, "w"), indent=2)
sys.exit(0 if report["zero_spill_pass"] else 1)
