// SPDX-License-Identifier: Apache-2.0
// ink2: attention-residual read with the source norms inside (ares3 v2), reader of core k (chunks c0 .. c0+PER):
//   A16 tiles (bf16): rows 0..K-1 = the pre-scaled queries, rows 16+i = bf16 source i (i < N16);
//   A32 tiles (fp32): rows 16+N16+j = fp32 source j (no query rows);
//   S16 tiles (bf16): row i = bf16 source i;  S32 tiles (fp32): row N16+j = fp32 source j;
// plus the fp32 constant tiles (mask, row mask, shifted identity, shift matrix), the bf16 ones tile and, with NORM, the
// norm weight rows (fp32, row 0). bf16 rows: 64-byte staging + 32-byte copies; fp32 rows: 64-byte reads into place.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a16 = 0, cb_s16 = 1, cb_stg = 2, cb_m = 3, cb_r = 4, cb_one = 5, cb_a32 = 12, cb_s32 = 13,
                   cb_eye = 14, cb_wt = 15, cb_sh = 24;

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t N16 = get_compile_time_arg_val(1);
    constexpr uint32_t N32 = get_compile_time_arg_val(2);
    constexpr uint32_t NORM = get_compile_time_arg_val(3);
    constexpr auto q_a = TensorAccessorArgs<4>();
    constexpr auto b_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();   // bf16 source rows
    constexpr auto f_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();   // fp32 source rows
    constexpr auto m_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();   // fp32 tiles
    constexpr auto o_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();   // bf16 ones
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t c0 = k * PER;
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto q = TensorAccessor(q_a, get_arg_val<uint32_t>(1), tb);
    const auto mk = TensorAccessor(m_a, get_arg_val<uint32_t>(2), tf);
    const auto rk = TensorAccessor(m_a, get_arg_val<uint32_t>(3), tf);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(4), tb);
    const auto eye = TensorAccessor(m_a, get_arg_val<uint32_t>(5), tf);
    const auto wt = TensorAccessor(m_a, get_arg_val<uint32_t>(6), tf);
    const auto sh = TensorAccessor(m_a, get_arg_val<uint32_t>(7), tf);
    CircularBuffer ca16(cb_a16), cs16(cb_s16), ca32(cb_a32), cs32(cb_s32), stg(cb_stg), cm(cb_m), cr(cb_r), co(cb_one),
        ce(cb_eye), cw(cb_wt), csh(cb_sh);
    ca16.reserve_back(PER);
    cs16.reserve_back(PER);
    ca32.reserve_back(PER);
    cs32.reserve_back(PER);
    stg.reserve_back(1);
    cm.reserve_back(1);
    cr.reserve_back(1);
    co.reserve_back(1);
    ce.reserve_back(1);
    csh.reserve_back(1);
    const uint32_t a16 = ca16.get_write_ptr(), s16 = cs16.get_write_ptr(), a32 = ca32.get_write_ptr(),
                   s32 = cs32.get_write_ptr(), st = stg.get_write_ptr();
    uint32_t w0 = 0;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < PER * tb; o += 512) {
        noc_async_read(zeros, s16 + o, 512);
    }
    if constexpr (N32) {
        for (uint32_t o = 0; o < PER * tf; o += 512) {
            noc_async_read(zeros, a32 + o, 512);
            noc_async_read(zeros, s32 + o, 512);
        }
    }
    if constexpr (NORM) {
        cw.reserve_back(PER);
        w0 = cw.get_write_ptr();
        for (uint32_t o = 0; o < PER * tf; o += 512) {
            noc_async_read(zeros, w0 + o, 512);
        }
    }
    noc_async_read_barrier();
    for (uint32_t t = 0; t < PER; t++) {                          // A16 = the query tile (rows K.. are zero)
        noc_async_read(q.get_noc_addr(c0 + t, 0), a16 + t * tb, tb);
    }
    for (uint32_t i = 0; i < N16; i++) {
        const auto s = TensorAccessor(b_a, get_arg_val<uint32_t>(8 + i), tb);
        for (uint32_t t = 0; t < PER; t++) {
            const uint32_t sp = st + (i * PER + t) * 128;
            noc_async_read(s.get_noc_addr(c0 + t, 0), sp, 64);
            noc_async_read(s.get_noc_addr(c0 + t, 512), sp + 64, 64);
        }
    }
    for (uint32_t j = 0; j < N32; j++) {
        const auto s = TensorAccessor(f_a, get_arg_val<uint32_t>(8 + N16 + j), tf);
        const uint32_t r = N16 + j;
        for (uint32_t t = 0; t < PER; t++) {
            noc_async_read(s.get_noc_addr(c0 + t, 0), s32 + t * tf + r * 64, 64);              // S32 row r (faces 0 / 1)
            noc_async_read(s.get_noc_addr(c0 + t, 1024), s32 + t * tf + 1024 + r * 64, 64);
            noc_async_read(s.get_noc_addr(c0 + t, 0), a32 + t * tf + 2048 + r * 64, 64);       // A32 row 16 + r (faces 2 / 3)
            noc_async_read(s.get_noc_addr(c0 + t, 1024), a32 + t * tf + 3072 + r * 64, 64);
        }
    }
    if constexpr (NORM) {
        for (uint32_t t = 0; t < PER; t++) {
            noc_async_read(wt.get_noc_addr(c0 + t, 0), w0 + t * tf, 64);
            noc_async_read(wt.get_noc_addr(c0 + t, 1024), w0 + t * tf + 1024, 64);
        }
    }
    noc_async_read(mk.get_noc_addr(0, 0), cm.get_write_ptr(), tf);
    noc_async_read(rk.get_noc_addr(0, 0), cr.get_write_ptr(), tf);
    noc_async_read(eye.get_noc_addr(0, 0), ce.get_write_ptr(), tf);
    noc_async_read(sh.get_noc_addr(0, 0), csh.get_write_ptr(), tf);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), tb);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < N16; i++) {
        for (uint32_t t = 0; t < PER; t++) {
            const uint32_t sp = st + (i * PER + t) * 128;
            const uint32_t d = s16 + t * tb + i * 32, e = a16 + t * tb + 1024 + i * 32;   // S16 row i, A16 row 16 + i
            noc_async_read(get_noc_addr(sp), d, 32);
            noc_async_read(get_noc_addr(sp + 64), d + 512, 32);
            noc_async_read(get_noc_addr(sp), e, 32);
            noc_async_read(get_noc_addr(sp + 64), e + 512, 32);
        }
    }
    noc_async_read_barrier();
    ca16.push_back(PER);
    cs16.push_back(PER);
    ca32.push_back(PER);
    cs32.push_back(PER);
    cm.push_back(1);
    cr.push_back(1);
    co.push_back(1);
    ce.push_back(1);
    csh.push_back(1);
    if constexpr (NORM) {
        cw.push_back(PER);
    }
}
