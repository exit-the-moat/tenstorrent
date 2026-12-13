#!/usr/bin/env python3
"""h3 power/clock/temperature sampler for device 2 (+ mainboard SYSTIN/CPUTIN). log <out.jsonl> <stopfile> [period]"""
import json, os, re, subprocess, sys, time
TT_SMI = "/opt/tenstorrent/venv/bin/tt-smi"
def sample():
    d = json.loads(subprocess.run([TT_SMI, "-s"], capture_output=True, text=True, timeout=30).stdout)
    x = d["device_info"][int(os.environ.get("PW_DEV", "2"))]
    t = x["telemetry"]
    r = dict(t=time.time(), bus=x["board_info"].get("bus_id"))
    for k in ("power", "board_power", "aiclk", "asic_temperature", "voltage", "current"):
        try: r[k] = float(t[k])
        except Exception: pass
    s = subprocess.run(["sensors"], capture_output=True, text=True).stdout
    for k in ("SYSTIN", "CPUTIN"):
        m = re.search(k + r":\s+\+?([\d.]+)", s)
        if m: r[k] = float(m.group(1))
    return r
out, stop = sys.argv[2], sys.argv[3]
per = float(sys.argv[4]) if len(sys.argv) > 4 else 5
with open(out, "a") as f:
    while not os.path.exists(stop):
        try: f.write(json.dumps(sample()) + "\n"); f.flush()
        except Exception as e: f.write(json.dumps(dict(t=time.time(), error=str(e))) + "\n")
        time.sleep(per)
