// SPDX-License-Identifier: Apache-2.0
// ink2 S137 FPA writer: per job (qt, g) and head hh, the DT output tiles -> out [1, NH, M, HD] (head g*NG + hh, tile qt).
// Runtime args: out, njobs, jobs (qt << 8 | g) x JMAX.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t JMAXW = 8;

void kernel_main() {
    constexpr uint32_t NG = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t QT = get_compile_time_arg_val(2);
    constexpr uint32_t NSPL = get_compile_time_arg_val(3);   // S143: > 1 = partials: O fp32 [NSPL * NH, M, HD], l / m [.., 32]
    constexpr uint32_t NH = get_compile_time_arg_val(4);
    constexpr auto o_a = TensorAccessorArgs<5>();
    constexpr uint32_t OPG = NSPL > 1 ? 4096 : 2048;
    const auto oa = TensorAccessor(o_a, get_arg_val<uint32_t>(0), OPG);
    const auto la = TensorAccessor(o_a, get_arg_val<uint32_t>(JMAXW + 2), 4096);
    const auto ma = TensorAccessor(o_a, get_arg_val<uint32_t>(JMAXW + 3), 4096);
    const uint32_t nj = get_arg_val<uint32_t>(1);
    CircularBuffer co(16);
    for (uint32_t j = 0; j < nj; j++) {
        const uint32_t jw = get_arg_val<uint32_t>(2 + j), qt = (jw >> 8) & 0xFFF, g = jw & 0xFF, sp = jw >> 20;
        for (uint32_t hh = 0; hh < NG; hh++) {
            const uint32_t hs = sp * NH + g * NG + hh;   // the partial's head row (sp = 0 without a split)
            for (uint32_t d = 0; d < DT; d++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), oa.get_noc_addr((hs * QT + qt) * DT + d, 0), OPG);
                noc_async_write_barrier();
                co.pop_front(1);
            }
            if constexpr (NSPL > 1) {
                for (uint32_t c_ = 0; c_ < 2; c_++) {
                    co.wait_front(1);
                    noc_async_write(co.get_read_ptr(), (c_ == 0 ? la : ma).get_noc_addr(hs * QT + qt, 0), 4096);
                    noc_async_write_barrier();
                    co.pop_front(1);
                }
            }
        }
    }
}
