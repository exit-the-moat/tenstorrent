p = "/opt/qwen4/model/mmcfg.py"
s = open(p).read()
old = "           (2560, 2560): 40}"
assert s.count(old) == 1
s = s.replace(old, "           (2560, 2560): 40,\n           (8192, 256): 32}  # Qwen4 HC mm1 (K 8192, N 256): block-width sweep p2_bw_sweep, 26.5 us vs 183 at bw 1")
open(p, "w").write(s)
print("patched")
