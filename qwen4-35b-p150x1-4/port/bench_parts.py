# flash1: device time of each part of a decode layer (traced, 20 replays each).
import os, sys, time
import numpy as np, torch, ttnn
sys.path.insert(0, "/w"); sys.path.insert(0, "/w/model")
import flash_stage as fs
from flash_card import GatedResidual, H, HC

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=256 << 20)
counts = np.load("/out/ref_c1/counts.npy")
SL = int(os.environ.get("SLOTS", "512"))
st = fs.Stage(dev, 0, 4, placement=fs.static_placement(counts, 0, 1, SL))
lay0, lay3 = st.layers[0], st.layers[3]
h = st.h_in
x, injb = lay0["gra"](h)
x3 = ttnn.reshape(x, (1, 1, H))
xm = x
pool = st.pools[0]
pool.set_routing(list(range(10)), [0.1] * 10)

parts = {
    "gated_residual": lambda: lay0["gra"](h),
    "inject": lambda: GatedResidual.inject(h, injb, x),
    "gdn": lambda: lay0["mix"].forward(x3, mode="recurrent"),
    "attention": lambda: lay3["mix"].forward(x3, st.cos_buf, st.sin_buf, position_tensor=st.pos_buf, page_table=st.page_table),
    "shared": lambda: lay0["shared"](xm),
    f"pool_S{SL}": lambda: pool(xm),
    "rms_norm_4x": lambda: ttnn.rms_norm(h, epsilon=1e-6),
    "sum_dim1": lambda: ttnn.sum(ttnn.matmul(h, lay0["gra"].wd), dim=1, keepdim=True),
    "matmul_4x2560x320": lambda: ttnn.matmul(h, lay0["gra"].wd),
    "repeat": lambda: ttnn.repeat(x, ttnn.Shape([1, HC, 1, 1])),
}
for name, f in parts.items():
    f(); ttnn.synchronize_device(dev)                      # compile
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    for _ in range(10):
        f()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t = time.time()
    for _ in range(5):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.time() - t) / 50
    print(f"[part] {name:20s} {dt*1e6:8.1f} us", flush=True)
    ttnn.release_trace(dev, tid)
ttnn.close_device(dev)
print("PARTS_DONE")
