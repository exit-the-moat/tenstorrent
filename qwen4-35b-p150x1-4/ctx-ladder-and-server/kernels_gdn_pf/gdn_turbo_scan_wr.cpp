// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdn_turbo_scan_wr.cpp: Receiver writer for GdnTurboFused (writes head-major o [HV, T, 128]
// and final_state [1, HV, 128, 128] for V slice [v_off .. v_off + VT - 1]).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_final = 17;

void kernel_main() {
    constexpr uint32_t KT      = get_compile_time_arg_val(0); // 4
    constexpr uint32_t VT      = get_compile_time_arg_val(1); // local V tiles (4 or 2)
    constexpr uint32_t TBO     = get_compile_time_arg_val(2); // 4096 (fp32) or 2048 (bf16)
    constexpr uint32_t VT_FULL = get_compile_time_arg_val(3); // full head V tiles (4)
    constexpr auto out_a = TensorAccessorArgs<4>();
    constexpr auto fin_a = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t fin_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t NC       = get_arg_val<uint32_t>(0);
    const uint32_t h        = get_arg_val<uint32_t>(1);
    const uint32_t v_off    = get_arg_val<uint32_t>(2);

    constexpr uint32_t TB_F32 = 4096;
    constexpr uint32_t KV     = KT * VT;

    const auto out = TensorAccessor(out_a, out_addr, TBO);
    const auto fin = TensorAccessor(fin_a, fin_addr, TB_F32);
    CircularBuffer cout(cb_out), cfin(cb_final);

    const uint32_t head_base = h * NC * VT_FULL + v_off;
    for (uint32_t c = 0; c < NC; c++) {
        cout.wait_front(VT);
        const uint32_t p = cout.get_read_ptr();
        const uint32_t base = head_base + c * VT_FULL;
        for (uint32_t d = 0; d < VT; d++) {
            noc_async_write(p + d * TBO, out.get_noc_addr(base + d), TBO);
        }
        noc_async_write_barrier();
        cout.pop_front(VT);
    }

    cfin.wait_front(KV);
    const uint32_t fp = cfin.get_read_ptr();
    const uint32_t f_base = h * KT * VT_FULL + v_off;
    for (uint32_t kt = 0; kt < KT; kt++) {
        for (uint32_t vt = 0; vt < VT; vt++) {
            noc_async_write(fp + (kt * VT + vt) * TB_F32,
                            fin.get_noc_addr(f_base + kt * VT_FULL + vt), TB_F32);
        }
    }
    noc_async_write_barrier();
    cfin.pop_front(KV);
}
