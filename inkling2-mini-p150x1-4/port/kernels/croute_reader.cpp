// SPDX-License-Identifier: Apache-2.0
// bsfp4 S35 on-card prefill routing, reader: the bias tiles (pre-broadcast to 32 rows) once, then per row tile of this
// core the ET fp32 logit tiles (lg [1, 1, M, WT * 32] TILE, experts in the first ET column tiles).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr auto lg_a = TensorAccessorArgs<2>();
    constexpr auto b_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    const auto lg = TensorAccessor(lg_a, get_arg_val<uint32_t>(0), 4096);
    const auto bb = TensorAccessor(b_a, get_arg_val<uint32_t>(1), 4096);
    const uint32_t r0 = get_arg_val<uint32_t>(2), nr = get_arg_val<uint32_t>(3);
    if (nr == 0) return;
    CircularBuffer cb(1), cl(0);
    cb.reserve_back(ET);
    for (uint32_t e = 0; e < ET; e++) noc_async_read(bb.get_noc_addr(e), cb.get_write_ptr() + e * 4096, 4096);
    noc_async_read_barrier();
    cb.push_back(ET);
    for (uint32_t r = r0; r < r0 + nr; r++) {
        cl.reserve_back(ET);
        for (uint32_t e = 0; e < ET; e++) noc_async_read(lg.get_noc_addr(r * WT + e), cl.get_write_ptr() + e * 4096, 4096);
        noc_async_read_barrier();
        cl.push_back(ET);
    }
#ifdef CR_SPLIT   // core 0 only: the odd experts of the ranking pass (the writer does the even ones), same L1 arrays
    if (get_arg_val<uint32_t>(4) == 0) return;
    {
        constexpr uint32_t K = CR_K, E = ET * 32, SMAX = CR_SMAX;
        const uint32_t M = get_arg_val<uint32_t>(5), MK = M * K;
        CircularBuffer cbig(3);
        uint32_t* const id_ = reinterpret_cast<uint32_t*>(cbig.get_write_ptr());
        uint32_t* const w_ = id_ + MK;
        uint32_t* const gi = w_ + MK;
        uint32_t* const si = gi + SMAX * 32;
        uint32_t* const sk = si + MK;
        uint32_t* const wk = sk + MK;
        uint32_t* const cn = wk + MK;
        uint32_t* const gc = cn + 4 * E + 32;
        uint32_t* const skc = gc + SMAX * 32;
        uint32_t* const wrw_ = skc + MK;
        uint32_t* const rmp_ = gc;
        uint32_t* const gs = cn + E + 32 + E;
        uint32_t* const run = gs + E;
        volatile tt_l1_ptr uint32_t* const flg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wrw_ + SMAX * 32);
        while (flg[0] != 0x5EC0FFEEu) {
            invalidate_l1_cache();
        }
        invalidate_l1_cache();   // and see the writer's counts / group starts
        flg[0] = 0;
        asm volatile("fence" ::: "memory");
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t i = m * K + k, e = id_[i];
                if (!(e & 1)) continue;
                const uint32_t rk = run[e]++;
                const uint32_t pos = gs[e] * 32 + rk, km = k * M + m;
                const uint32_t w = w_[i];
                si[i] = pos;
                gi[pos] = m;
                sk[km] = pos;
                wk[km] = w;
                rmp_[pos] = km;
                wrw_[pos] = w;
            }
        asm volatile("fence" ::: "memory");
        flg[1] = 1;
    }
#endif
}
