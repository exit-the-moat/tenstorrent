// SPDX-License-Identifier: Apache-2.0
// bsfp4 K1r: BiasT's per-token rows straight from the projection y [1, 1, M, YT * 32] bf16 (q | r | gate | sink):
// out [1, M, NH, 32] bf16 TILE (one tile per token m: row h = [l2clip(r_h * rscale_h) (16) | sink_h | 1 | 0 ...]).
// Data movement. Jobs = row tiles rt (32 tokens), consecutive per core. Reader: per rt the NH / 2 r tiles (rt, RT0 + j)
// and the sink tile (rt, ST0) into cb_src; per token it assembles T_m (the raw r_h in row h, cols 0..15; 32-byte face
// row copies) and SK_m (sink_h at col 16, 1.0 at col 17) in L1 and pushes them. Writer: the out tile of each token.
// Compile args: role, YT, RT0, ST0, NH, accessors y, out, R, J, ONE. Runtime args: nr, r0, y, out, R, J, ONE.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_src = 0, cb_t = 1, cb_sk = 2, cb_o = 16;

inline uint32_t foff(uint32_t r, uint32_t c) {   // byte offset of element (r, c) in a bf16 32x32 tile (4 faces)
    return ((r >> 4) * 2 + (c >> 4)) * 512 + ((r & 15) * 16 + (c & 15)) * 2;
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t YT = get_compile_time_arg_val(1);
    constexpr uint32_t RT0 = get_compile_time_arg_val(2);
    constexpr uint32_t ST0 = get_compile_time_arg_val(3);
    constexpr uint32_t NH = get_compile_time_arg_val(4);
    constexpr uint32_t NRT = NH / 2;
    constexpr auto y_a = TensorAccessorArgs<5>();
    constexpr auto o_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto j_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<j_a.next_compile_time_args_offset()>();
#ifdef K1R_TAU   // ink2 S147: global visits: the token's tau (tau rows [1, 1, M, 32] fp32) as a scalar page per token
    constexpr auto t_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
#endif
    const uint32_t nr = get_arg_val<uint32_t>(0), r0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(2), 2048);
        CircularBuffer cs(cb_src), ct(cb_t), ck(cb_sk), crr(3), cjj(4), cnn(5);
        {   // the constant tiles: R (rscale rows, fp32), J (ones, bf16), ONE (ones, fp32)
            const auto R = TensorAccessor(r_a, get_arg_val<uint32_t>(4), 4096);
            const auto J = TensorAccessor(j_a, get_arg_val<uint32_t>(5), 2048);
            const auto ONE = TensorAccessor(n_a, get_arg_val<uint32_t>(6), 4096);
            crr.reserve_back(1);
            cjj.reserve_back(1);
            cnn.reserve_back(1);
            noc_async_read(R.get_noc_addr(0, 0), crr.get_write_ptr(), 4096);
            noc_async_read(J.get_noc_addr(0, 0), cjj.get_write_ptr(), 2048);
            noc_async_read(ONE.get_noc_addr(0, 0), cnn.get_write_ptr(), 4096);
            noc_async_read_barrier();
            crr.push_back(1);
            cjj.push_back(1);
            cnn.push_back(1);
        }
        cs.reserve_back(NRT + 1);
        const uint32_t src = cs.get_write_ptr();
#ifdef K1R_TAU
        const auto TA = TensorAccessor(t_a, get_arg_val<uint32_t>(7), 4096);
        CircularBuffer ctl(7), ctv(6);
        ctl.reserve_back(1);
        const uint32_t tl = ctl.get_write_ptr();
#endif
        for (uint32_t t = 0; t < nr; t++) {
            const uint32_t rt = r0 + t;
            for (uint32_t j = 0; j < NRT; j++) noc_async_read(y.get_noc_addr(rt * YT + RT0 + j, 0), src + j * 2048, 2048);
            noc_async_read(y.get_noc_addr(rt * YT + ST0, 0), src + NRT * 2048, 2048);
#ifdef K1R_TAU
            noc_async_read(TA.get_noc_addr(rt, 0), tl, 4096);
#endif
            noc_async_read_barrier();
            for (uint32_t m = 0; m < 32; m++) {
                ct.reserve_back(1);
                ck.reserve_back(1);
                volatile tt_l1_ptr uint32_t* T = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ct.get_write_ptr());
                volatile tt_l1_ptr uint32_t* K = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ck.get_write_ptr());
                for (uint32_t w = 0; w < 512; w++) {
                    T[w] = 0;
                    K[w] = 0;
                }
                for (uint32_t h = 0; h < NH; h++) {
                    // r_h of token m: y tile j = h / 2, row m, cols (h % 2) * 16 .. + 15 (one 32-byte face row)
                    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(
                        src + (h >> 1) * 2048 + foff(m, (h & 1) * 16));
                    const uint32_t d = foff(h, 0) >> 2;
                    for (uint32_t w = 0; w < 8; w++) T[d + w] = s[w];
                    // sink_h (col 16) and 1.0 (col 17): one 32-bit word (low half = col 16)
                    const uint16_t sv = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(src + NRT * 2048 + foff(m, h));
                    K[foff(h, 16) >> 2] = static_cast<uint32_t>(sv) | (0x3F80u << 16);
                }
                asm volatile("fence" ::: "memory");
                ct.push_back(1);
                ck.push_back(1);
#ifdef K1R_TAU
                ctv.reserve_back(1);   // tau of token m: fp32 element (m, 0) of the tau tile
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctv.get_write_ptr()) =
                    *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tl + (((m >> 4) * 2) * 256 + (m & 15) * 16) * 4);
                asm volatile("fence" ::: "memory");
                ctv.push_back(1);
#endif
            }
        }
    } else {
        const auto out = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
        CircularBuffer co(cb_o);
        for (uint32_t t = 0; t < nr; t++) {
            for (uint32_t m = 0; m < 32; m++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), out.get_noc_addr((r0 + t) * 32 + m, 0), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
