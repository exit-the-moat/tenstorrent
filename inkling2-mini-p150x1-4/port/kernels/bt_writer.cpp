// SPDX-License-Identifier: Apache-2.0
// ink2 S120 BiasT writer: every key tile of every (head, query tile) of the group into the SDPA mask
// [1, NH, QT*32, NK*32] bf16 (tile (h, qt - qt0, kt)), in key order: COMPUTED tiles from compute (a chunk tile at or
// past n: the mask tile; the chunk's last partial tile: columns >= n - 32 t set to the mask value in place), the sink
// tile from the reader, the mask tile otherwise. p0 / n from the chunk-params tensor (trace-safe).
// Runtime args: mask, qt0, QT, cp, ngroups, groups (qt << 8 | h0) x GMAX.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "bt_types.h"

constexpr uint32_t cb_sk = 6, cb_mk = 4, cb_cp8 = 8, cb_out = 16;

inline uint32_t fidx(uint32_t r, uint32_t c) {
    return ((r >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0)) * 256 + (r & 15) * 16 + (c & 15);
}

void kernel_main() {
    constexpr uint32_t AT = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr uint32_t NDV = get_compile_time_arg_val(3);
    constexpr uint32_t NK = get_compile_time_arg_val(4);
    constexpr uint32_t HB = get_compile_time_arg_val(5);
    constexpr uint32_t MV = get_compile_time_arg_val(6);
    constexpr uint32_t KT0 = get_compile_time_arg_val(7);   // S122: the key window [KT0, KT0 + NK) of this row block
    constexpr uint32_t KO = AT + 1;
    constexpr uint32_t GLOB = get_compile_time_arg_val(9);   // S130: a global visit (no ring; ZERO tiles past the table)
    constexpr uint32_t BS0 = get_compile_time_arg_val(10);  // S130: the band's first cache slot tile (global)
    constexpr auto m_a = TensorAccessorArgs<11>();
    constexpr auto p_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    const auto mk = TensorAccessor(m_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t qt0 = get_arg_val<uint32_t>(1), QT = get_arg_val<uint32_t>(2);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(3), 64);
    const uint32_t ng = get_arg_val<uint32_t>(4);
    CircularBuffer ck(cb_sk), cm(cb_mk), cp8(cb_cp8), co(cb_out);
    cm.reserve_back(1);
    const uint32_t mt = cm.get_write_ptr();
    cp8.reserve_back(1);
    const uint32_t cpl = cp8.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), cpl, 64);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mt);
        for (uint32_t i = 0; i < 512; i++) p[i] = MV | (MV << 16);
    }
    uint32_t zt = 0;
    if constexpr (GLOB) {   // S130: a zero tile (from the hardware zero area)
        CircularBuffer cz(9);
        cz.reserve_back(1);
        zt = cz.get_write_ptr();
        for (uint32_t o = 0; o < 2048; o += MEM_ZEROS_SIZE) noc_async_read(get_noc_addr(MEM_ZEROS_BASE), zt + o, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
    const int32_t p0 = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[0]);
    const int32_t n = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[1]);
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t gw = get_arg_val<uint32_t>(5 + g), qt = gw >> 8, h0 = gw & 0xFF;
        ck.wait_front(HB);
        const uint32_t sk0 = ck.get_read_ptr();
        for (uint32_t kk = 0; kk < NK; kk++) {
            const uint32_t kt = KT0 + kk;
            int32_t dv = 0;
            const uint32_t kd = bt::kind<AT, MT, WIN, NDV, GLOB, BS0>(kt, qt, p0, dv);
            const bool chunk = kt >= KO && kt - KO < MT;
            const int32_t t = static_cast<int32_t>(kt) - static_cast<int32_t>(KO);
            for (uint32_t hh = 0; hh < HB; hh++) {
                const uint64_t dst = mk.get_noc_addr(((h0 + hh) * QT + (qt - qt0)) * NK + kk, 0);
                if (kd == bt::COMP) {
                    co.wait_front(1);
                    const uint32_t pg = co.get_read_ptr();
                    if (chunk && t * 32 >= n) {
                        noc_async_write(mt, dst, 2048);
                    } else {
                        if (chunk && t * 32 + 32 > n) {   // the last partial chunk tile: columns >= ncol masked
                            const uint32_t ncol = static_cast<uint32_t>(n - t * 32);
                            volatile tt_l1_ptr uint16_t* P = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pg);
                            for (uint32_t r = 0; r < 32; r++)
                                for (uint32_t c = ncol; c < 32; c++) P[fidx(r, c)] = MV;
                            asm volatile("fence" ::: "memory");
                        }
                        noc_async_write(pg, dst, 2048);
                    }
                    noc_async_writes_flushed();
                    co.pop_front(1);
                } else if (kd == bt::SINK) {
                    noc_async_write(sk0 + hh * 2048, dst, 2048);
                } else if (kd == bt::ZERO) {   // S130: global, past the table: bias 0
                    noc_async_write(zt, dst, 2048);
                } else {
                    noc_async_write(mt, dst, 2048);
                }
            }
        }
        noc_async_write_barrier();
        ck.pop_front(HB);
    }
}
