// SPDX-License-Identifier: Apache-2.0
// ink2 S120 BiasT reader. Per group (query tile qt, heads h0 .. h0+HB-1):
//   - the 32 token tiles of raug [1, M, NH, 32] (token qt*32 + i; row = head; cols [r (16) | sink | 1 | 0]) staged once;
//   - per head 17 diag tiles into cb_dg: diag(r_c) for c < 16 (element (i, i) = r of token i), c = 16 the identity
//     (the mask table's weight); the off-diagonal stays zero (the CB is zeroed once and holds exactly one group);
//   - per head the sink tile into cb_sk: column 0 = the sink logit of token i, the other columns the mask value;
//   - per COMPUTED key tile (bt_types.h), in key order, its 17 table tiles T[dv][c] into cb_t.
// Runtime args: raug, table, cp, ngroups, groups (qt << 8 | h0) x GMAX.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "bt_types.h"

constexpr uint32_t cb_t = 1, cb_stg = 2, cb_dg = 5, cb_sk = 6, cb_cp = 7;

inline uint32_t fidx(uint32_t r, uint32_t c) {   // halfword index of (r, c) in a tile (4 faces of 16 x 16)
    return ((r >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0)) * 256 + (r & 15) * 16 + (c & 15);
}

void kernel_main() {
    constexpr uint32_t AT = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr uint32_t NDV = get_compile_time_arg_val(3);
    constexpr uint32_t NK = get_compile_time_arg_val(4);
    constexpr uint32_t HB = get_compile_time_arg_val(5);
    constexpr uint32_t MV = get_compile_time_arg_val(6);   // mask value, bf16 bits
    constexpr uint32_t KT0 = get_compile_time_arg_val(7);  // S122: the key window [KT0, KT0 + NK) of this row block
    constexpr uint32_t TPG = get_compile_time_arg_val(8);  // S123: table page size (2048 bf16 / 1088 bf8)
    constexpr uint32_t GMAX = 8;
    constexpr uint32_t GLOB = get_compile_time_arg_val(9);   // S130: a global visit (no ring; ZERO tiles past the table)
    constexpr uint32_t BS0 = get_compile_time_arg_val(10);  // S130: the band's first cache slot tile (global)
    constexpr auto r_a = TensorAccessorArgs<11>();
    constexpr auto t_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    const auto ra = TensorAccessor(r_a, get_arg_val<uint32_t>(0), 2048);
    const auto tb = TensorAccessor(t_a, get_arg_val<uint32_t>(1), TPG);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(2), 64);
    const uint32_t ng = get_arg_val<uint32_t>(3);
    CircularBuffer ct(cb_t), cs(cb_stg), cd(cb_dg), ck(cb_sk), cc(cb_cp);
    cc.reserve_back(1);
    const uint32_t cpl = cc.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), cpl, 64);
    // zero the diag CB once (it holds exactly one group: the slots keep their addresses); identity tiles; sink MV fill
    cd.reserve_back(HB * 17);
    const uint32_t dg0 = cd.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < HB * 17 * 2048; off += MEM_ZEROS_SIZE) noc_async_read(zeros, dg0 + off, MEM_ZEROS_SIZE);
    ck.reserve_back(HB);
    const uint32_t sk0 = ck.get_write_ptr();
    noc_async_read_barrier();
    const int32_t p0 = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[0]);
    {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk0);
        for (uint32_t i = 0; i < HB * 512; i++) s[i] = MV | (MV << 16);
        for (uint32_t hh = 0; hh < HB; hh++) {
            volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dg0 + (hh * 17 + 16) * 2048);
            for (uint32_t i = 0; i < 32; i++) id[fidx(i, i)] = 0x3F80;   // 1.0
        }
    }
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();   // 32 token tiles
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t gw = get_arg_val<uint32_t>(4 + g), qt = gw >> 8, h0 = gw & 0xFF;
        for (uint32_t i = 0; i < 32; i++) noc_async_read(ra.get_noc_addr(qt * 32 + i, 0), stg + i * 2048, 2048);
        noc_async_read_barrier();
        if (g > 0) {   // the previous group's diag / sink tiles are consumed: reserve them again (same addresses)
            cd.reserve_back(HB * 17);
            ck.reserve_back(HB);
        }
        volatile tt_l1_ptr uint16_t* S = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stg);
        for (uint32_t hh = 0; hh < HB; hh++) {
            const uint32_t h = h0 + hh;
            volatile tt_l1_ptr uint16_t* sk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sk0 + hh * 2048);
            for (uint32_t c = 0; c < 16; c++) {
                volatile tt_l1_ptr uint16_t* D = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dg0 + (hh * 17 + c) * 2048);
                for (uint32_t i = 0; i < 32; i++) D[fidx(i, i)] = S[i * 1024 + fidx(h, c)];
            }
            for (uint32_t i = 0; i < 32; i++) sk[fidx(i, 0)] = S[i * 1024 + fidx(h, 16)];
        }
        asm volatile("fence" ::: "memory");
        cd.push_back(HB * 17);
        ck.push_back(HB);
        {   // S130: the number of computed key tiles of this group for the compute (from p0: trace-safe)
            uint32_t cnt = 0;
            for (uint32_t kk = 0; kk < NK; kk++) {
                int32_t dv_ = 0;
                if (bt::kind<AT, MT, WIN, NDV, GLOB, BS0>(KT0 + kk, qt, p0, dv_) == bt::COMP) cnt++;
            }
            CircularBuffer cn(10);
            cn.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cn.get_write_ptr()) = cnt;
            cn.push_back(1);
        }
        for (uint32_t kk = 0; kk < NK; kk++) {
            const uint32_t kt = KT0 + kk;
            int32_t dv = 0;
            if (bt::kind<AT, MT, WIN, NDV, GLOB, BS0>(kt, qt, p0, dv) != bt::COMP) continue;
            ct.reserve_back(17);
            const uint32_t w = ct.get_write_ptr();
            for (uint32_t c = 0; c < 17; c++) noc_async_read(tb.get_noc_addr(static_cast<uint32_t>(dv) * 17 + c, 0), w + c * TPG, TPG);
            noc_async_read_barrier();
            ct.push_back(17);
        }
    }
}
