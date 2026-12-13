// SPDX-License-Identifier: Apache-2.0
// embed_hc4_dm.cpp: Fused 110-core Dual-NOC embedding gather + tilize + HC=4 stream broadcast!
// Replaces ttnn.embedding + ttnn.tilize + ttnn.repeat (7.52 ms -> ~0.35 ms = -7.1 ms!).
// Inputs: emb_rm [V, H] bf16 ROW_MAJOR, ids_rm [MT, 32] uint32 ROW_MAJOR.
// Output: h_tile [1, HC, MT*32, H] bf16 TILE.
// CTAs: [ROLE, HT, HT_BLK, HC, NC] + acc(emb_rm, ids_rm, h_tile)
// Common RTAs: [emb_addr, ids_addr, h_addr, MT]; Per-core RTA: [me]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_ids = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t HT_    = get_compile_time_arg_val(1);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(2);
    constexpr uint32_t HC_    = get_compile_time_arg_val(3);
    constexpr uint32_t NC     = get_compile_time_arg_val(4);
    constexpr uint32_t NSTRIPS = HT_ / HT_BLK;
    constexpr uint32_t ROW_BYTES = HT_ * 64;
    constexpr uint32_t STRIP_BYTES = HT_BLK * 64;

    constexpr auto e_a = TensorAccessorArgs<5>();
    constexpr auto i_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();

    const uint32_t emb_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ids_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t h_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t MT       = get_common_arg_val<uint32_t>(3);
    const uint32_t me       = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
    const uint32_t j0 = me * per + (me < rem ? me : rem);
    if (nj == 0) return;

    if constexpr (ROLE == 0) {
        const auto emb_acc = TensorAccessor(e_a, emb_addr, ROW_BYTES);
        const auto ids_acc = TensorAccessor(i_a, ids_addr, 128);
        CircularBuffer crm(cb_rm), cids(cb_ids);
        cids.reserve_back(1);
        const uint32_t ids_l1 = cids.get_write_ptr();
        volatile tt_l1_ptr uint32_t* ids_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        uint32_t prev_tr = 0xFFFFFFFFu;

        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j - tr * NSTRIPS;
            const uint32_t col_off = st * STRIP_BYTES;
            if (tr != prev_tr) {
                noc_async_read(ids_acc.get_noc_addr(tr), ids_l1, 128);
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");
                prev_tr = tr;
            }
            crm.reserve_back(HT_BLK);
            const uint32_t dst = crm.get_write_ptr();
            for (uint32_t r = 0; r < 32; r++) {
                const uint32_t tok = ids_buf[r];
                noc_async_read(emb_acc.get_noc_addr(tok, col_off), dst + r * STRIP_BYTES, STRIP_BYTES);
            }
            noc_async_read_barrier();
            crm.push_back(HT_BLK);
        }
    } else {
        const auto h_acc = TensorAccessor(h_a, h_addr, 2048);
        const uint32_t stream_tiles = MT * HT_;
        CircularBuffer cout(cb_out);
        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j - tr * NSTRIPS;
            const uint32_t base = tr * HT_ + st * HT_BLK;
            cout.wait_front(HT_BLK);
            const uint32_t src = cout.get_read_ptr();
            for (uint32_t s = 0; s < HC_; s++) {
                const uint32_t sb = s * stream_tiles + base;
                for (uint32_t u = 0; u < HT_BLK; u++) {
                    noc_async_write(src + u * 2048, h_acc.get_noc_addr(sb + u), 2048);
                }
            }
            noc_async_writes_flushed();
            cout.pop_front(HT_BLK);
        }
        noc_async_write_barrier();
    }
}
