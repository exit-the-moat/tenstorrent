import sys
p = "/opt/qwen4/model/bsfp4/kernels/emm4_compute.cpp"
s = open(p).read()
a = "#ifdef BS_ROWACT\n            // (ink-ep)"
b = "#ifndef BS_ROWACT   // (no #else"
c = "            mul_binary_tile(1, 0, 1);\n#endif\n            tile_regs_commit();\n            co.reserve_back(1);"
for x in (a, b, c):
    assert s.count(x) == 1, x[:40]
s = s.replace(a, "#if defined(BS_ROWACT) && !defined(BS_SILU)\n            // (ink-ep)")
s = s.replace(b, "#if !defined(BS_ROWACT) && !defined(BS_SILU)   // (no #else")
s = s.replace(c, "            mul_binary_tile(1, 0, 1);\n#endif\n#ifdef BS_SILU   // Qwen4: standard SwiGLU, silu(g) * u (dst1 = g, dst2 = g, dst0 = u)\n            sigmoid_tile_init();\n            sigmoid_tile(2);\n            mul_binary_tile_init();\n            mul_binary_tile(1, 2, 1);\n            mul_binary_tile(1, 0, 1);\n#endif\n            tile_regs_commit();\n            co.reserve_back(1);")
open(p, "w").write(s)
print("patched")
