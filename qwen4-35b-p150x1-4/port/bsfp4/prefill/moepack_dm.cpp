// SPDX-License-Identifier: Apache-2.0
// moepack_dm.cpp: Fused token-row gather from ROW_MAJOR x_rm [C, H] bf16 -> TILE xs [1, nslot, 32, H] bf16.
// Replaces concat(xm, zpad) + embedding(tgi, x_rm) with one 110-core program.
// ROLE 0 (reader): reads 32 uint32 token indices per slot, gathers 32 x (HT_BLK * 64B) strips (64B-aligned).
// ROLE 1 (writer): writes tilized HT_BLK-tile strips to xs [1, nslot, 32, H] TILE.
// CTAs: [ROLE, HT, HT_BLK, NC] + TensorAccessorArgs(x_rm, gidx, xs)
// Common RTAs: [x_addr, gidx_addr, xs_addr, nslot]; Per-core RTA: [core_id]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_idx = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT_ = get_compile_time_arg_val(1);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t NSTRIPS = HT_ / HT_BLK;
    constexpr uint32_t ROW_BYTES = HT_ * 64;
    constexpr uint32_t STRIP_BYTES = HT_BLK * 64;

    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto i_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t i_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t nslot = get_common_arg_val<uint32_t>(3);
    const uint32_t me = get_arg_val<uint32_t>(0);

    const uint32_t per = nslot / NC;
    const uint32_t rem = nslot - per * NC;
    const uint32_t ns = per + (me < rem ? 1u : 0u);
    const uint32_t s0 = me * per + (me < rem ? me : rem);
    if (ns == 0) return;

    if constexpr (ROLE == 0) {
        const auto x_acc = TensorAccessor(x_a, x_addr, ROW_BYTES);
        const auto i_acc = TensorAccessor(i_a, i_addr, 128);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        CircularBuffer cin(cb_in), cidx(cb_idx);
        cidx.reserve_back(1);
        const uint32_t idx_l1 = cidx.get_write_ptr();
        volatile tt_l1_ptr uint32_t* idx_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1);
        for (uint32_t s = s0; s < s0 + ns; s++) {
            noc_async_read(i_acc.get_noc_addr(s), idx_l1, 128);
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");
            for (uint32_t st = 0; st < NSTRIPS; st++) {
                cin.reserve_back(HT_BLK);
                const uint32_t dst = cin.get_write_ptr();
                const uint32_t col_off = st * STRIP_BYTES;
                for (uint32_t r = 0; r < 32; r++) {
                    const uint32_t tok = idx_buf[r];
                    if (tok == 0xFFFFFFFFu) {
                        for (uint32_t z = 0; z < STRIP_BYTES; z += 512) {
                            noc_async_read(zeros, dst + r * STRIP_BYTES + z, 512);
                        }
                    } else {
                        noc_async_read(x_acc.get_noc_addr(tok, col_off), dst + r * STRIP_BYTES, STRIP_BYTES);
                    }
                }
                noc_async_read_barrier();
                cin.push_back(HT_BLK);
            }
        }
    } else {
#ifdef MOEPACK_BFP8
        constexpr uint32_t OTB = 1088;
#else
        constexpr uint32_t OTB = 2048;
#endif
        const auto o_acc = TensorAccessor(o_a, o_addr, OTB);
        CircularBuffer cout(cb_out);
        for (uint32_t s = s0; s < s0 + ns; s++) {
            for (uint32_t st = 0; st < NSTRIPS; st++) {
                cout.wait_front(HT_BLK);
                const uint32_t src = cout.get_read_ptr();
                const uint32_t base_tile = s * HT_ + st * HT_BLK;
                for (uint32_t j = 0; j < HT_BLK; j++) {
                    noc_async_write(src + j * OTB, o_acc.get_noc_addr(base_tile + j), OTB);
                }
                noc_async_writes_flushed();
                cout.pop_front(HT_BLK);
            }
        }
        noc_async_write_barrier();
    }
}
