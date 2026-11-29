// SPDX-License-Identifier: Apache-2.0
// bsfp4 TR3: prefill K/V cache write with the position from the device chunk-params tensor (trace-safe).
// new [1, NKV, M, 128] bf16 TILE -> cache [1, NKV, S, 128] bf16 TILE at the chunk's positions p0 .. p0 + n - 1:
// - global (RING = 0): row tile t -> cache row tile p0 / 32 + t;
// - local (RING = 1): ring slots, row tile t -> (p0 / 32 + t) % CST for the chunk's last WIN rows (t >= T0); a tile that
//   is only partly inside [T0 rows, n) is written row by row (the other slots keep older keys of the window).
// Needs p0 % 32 == 0 (the caller checks; traced chunks always have it). Tasks (h << 8 | t) cover every row tile of the
// buffer, so the program is the same for every n: tiles past n are skipped by the kernel.
// chunk params (uint32 [16], one 64 B page): 0 p0, 1 n, 2 M, 3 p0 % WIN, 4 (p0 / 32) % (WIN / 32), ...
// Compile args: CS (cache row tiles per head), MT (new row tiles per head), RING, CST (ring slot tiles), accessors new,
// cache, params. Runtime args: new, cache, params, ntask, tasks.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_p = 1;

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t CS = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t RING = get_compile_time_arg_val(2);
    constexpr uint32_t CST = get_compile_time_arg_val(3);
    constexpr auto n_a = TensorAccessorArgs<4>();
    constexpr auto c_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto nw = TensorAccessor(n_a, get_arg_val<uint32_t>(0), 2048);
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(1), 2048);
    const auto prm = TensorAccessor(p_a, get_arg_val<uint32_t>(2), 64);
    const uint32_t ntask = get_arg_val<uint32_t>(3);
    CircularBuffer ca(cb_a), cp(cb_p);
    ca.reserve_back(1);
    cp.reserve_back(1);
    const uint32_t la = ca.get_write_ptr(), lp = cp.get_write_ptr();
    noc_async_read(prm.get_noc_addr(0, 0), lp, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp);
    const uint32_t p0 = pw[0], n = pw[1];
    if (n == 0) return;
    const uint32_t lastt = (n - 1) / 32, nr = n % 32;
    const uint32_t P0T = p0 / 32;
    // local: rows before n - WIN are older than the window (only when the chunk is longer than the ring)
    const uint32_t r0 = (RING && n > CST * 32) ? n - CST * 32 : 0;
    const uint32_t T0 = r0 / 32, hr = r0 % 32;
    for (uint32_t i = 0; i < ntask; i++) {
        const uint32_t jb = get_arg_val<uint32_t>(4 + i), h = jb >> 8, t = jb & 0xFF;
        if (t > lastt || t < T0) continue;
        const uint32_t dt = RING ? (P0T + t) % CST : P0T + t;
        const uint32_t ra = (t == T0) ? hr : 0, rb = (t == lastt && nr != 0) ? nr : 32;
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(nw.get_noc_addr((h * MT + t) * 4 + c, 0), la, 2048);
            noc_async_read_barrier();
            const uint32_t ti = (h * CS + dt) * 4 + c;
            if (ra == 0 && rb == 32) {
                noc_async_write(la, cache.get_noc_addr(ti, 0), 2048);
            } else {
                for (uint32_t r = ra; r < rb; r++) {
                    noc_async_write(la + row16(r), cache.get_noc_addr(ti, row16(r)), 32);
                    noc_async_write(la + row16(r) + 512, cache.get_noc_addr(ti, row16(r) + 512), 32);
                }
            }
            noc_async_write_barrier();
        }
    }
}
