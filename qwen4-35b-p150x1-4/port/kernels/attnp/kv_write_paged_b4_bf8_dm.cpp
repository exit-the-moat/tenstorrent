// SPDX-License-Identifier: Apache-2.0
// kv_write_paged_b4_bf8_dm.cpp: Race-free 64-core BF8/BFP8 batched paged-KV writer (DM0 reader + DM1 writer).
// Works with kv_write_paged_b4_bf8_compute.cpp to unpack bfloat8_b -> bfloat16, patch R rows in L1,
// repack bfloat16 -> bfloat8_b, and write back to DRAM k_pool/v_pool [num_blocks, NKV, BLOCK_SIZE, 256] bfloat8_b!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_plan = 1, cb_bf16 = 2, cb_patched = 3, cb_plan_w = 4, cb_out = 16;
constexpr uint32_t TB = 2048;
constexpr uint32_t TB8 = 1088;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t B          = get_compile_time_arg_val(1);
    constexpr uint32_t R          = get_compile_time_arg_val(2);
    constexpr uint32_t NKV        = get_compile_time_arg_val(3);
    constexpr uint32_t BLOCK_SIZE = get_compile_time_arg_val(4);
    constexpr auto ksrc_a  = TensorAccessorArgs<5>();
    constexpr auto vsrc_a  = TensorAccessorArgs<ksrc_a.next_compile_time_args_offset()>();
    constexpr auto kpool_a = TensorAccessorArgs<vsrc_a.next_compile_time_args_offset()>();
    constexpr auto vpool_a = TensorAccessorArgs<kpool_a.next_compile_time_args_offset()>();
    constexpr auto plan_a  = TensorAccessorArgs<vpool_a.next_compile_time_args_offset()>();

    constexpr uint32_t BT = BLOCK_SIZE >> 5;
    constexpr uint32_t PLAN_BYTES = B * 16;

    const uint32_t ksrc_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t vsrc_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t kpool_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t vpool_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t plan_addr  = get_common_arg_val<uint32_t>(4);

    const uint32_t is_v    = get_arg_val<uint32_t>(0);
    const uint32_t h       = get_arg_val<uint32_t>(1);
    const uint32_t j       = get_arg_val<uint32_t>(2);
    const uint32_t b_start = get_arg_val<uint32_t>(3);
    const uint32_t b_end   = get_arg_val<uint32_t>(4);

    const auto plan_t = TensorAccessor(plan_a, plan_addr, PLAN_BYTES);

    if constexpr (ROLE == 0) {
        CircularBuffer cin(cb_in), cplan(cb_plan), cbf(cb_bf16), cpat(cb_patched);
        cplan.reserve_back(1);
        const uint32_t p_plan = cplan.get_write_ptr();
        noc_async_read(plan_t.get_noc_addr(0), p_plan, PLAN_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_plan);
        const uint32_t src_off0 = rowoff(h, 0), src_off1 = rowoff(h, 1);

        auto run_dm0 = [&](const auto& src, const auto& dst) {
            for (uint32_t b = b_start; b < b_end; b++) {
                const uint32_t valid = pl[b * 4 + 3];
                cin.reserve_back(2);
                const uint32_t pin = cin.get_write_ptr();
                if (valid == 0) {
                    cin.push_back(2);
                    cbf.wait_front(2);
                    cpat.reserve_back(2);
                    cpat.push_back(2);
                    cbf.pop_front(2);
                    continue;
                }
                const uint32_t p0        = pl[b * 4 + 0];
                const uint32_t phys_blk0 = pl[b * 4 + 1];
                const uint32_t phys_blk1 = pl[b * 4 + 2];
                const uint32_t tb0 = (p0 % BLOCK_SIZE) >> 5;
                const uint32_t tb1 = ((p0 + R - 1) % BLOCK_SIZE) >> 5;
                const uint32_t page0 = ((phys_blk0 * NKV + h) * BT + tb0) * 8 + j;
                const uint32_t page1 = ((phys_blk1 * NKV + h) * BT + tb1) * 8 + j;

                noc_async_read(dst.get_noc_addr(page0), pin, TB8);
                noc_async_read(dst.get_noc_addr(page1), pin + TB8, TB8);
                noc_async_read_barrier();
                cin.push_back(2);

                cbf.wait_front(2);
                cpat.reserve_back(2);
                const uint32_t pbf  = cbf.get_read_ptr();
                const uint32_t ppat = cpat.get_write_ptr();
                // Copy unpacked 2 bf16 tiles to cb_patched, then scatter R rows on top
                noc_async_read(get_noc_addr(pbf), ppat, 2 * TB);
                noc_async_read_barrier();

                const uint32_t t0_tile = p0 >> 5;
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t pos  = p0 + r;
                    const uint32_t slot = ((pos >> 5) == t0_tile) ? 0u : 1u;
                    const uint32_t row  = pos & 31u;
                    const uint32_t spg  = (b * R + r) * 8 + j;
                    noc_async_read(src.get_noc_addr(spg, src_off0), ppat + slot * TB + rowoff(row, 0), 32);
                    noc_async_read(src.get_noc_addr(spg, src_off1), ppat + slot * TB + rowoff(row, 1), 32);
                }
                noc_async_read_barrier();
                cpat.push_back(2);
                cbf.pop_front(2);
            }
        };

        if (is_v == 0) {
            run_dm0(TensorAccessor(ksrc_a, ksrc_addr, TB), TensorAccessor(kpool_a, kpool_addr, TB8));
        } else {
            run_dm0(TensorAccessor(vsrc_a, vsrc_addr, TB), TensorAccessor(vpool_a, vpool_addr, TB8));
        }
    } else {
        CircularBuffer cplan(cb_plan_w), cout(cb_out);
        cplan.reserve_back(1);
        const uint32_t p_plan = cplan.get_write_ptr();
        noc_async_read(plan_t.get_noc_addr(0), p_plan, PLAN_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_plan);

        auto run_dm1 = [&](const auto& dst) {
            for (uint32_t b = b_start; b < b_end; b++) {
                const uint32_t valid = pl[b * 4 + 3];
                cout.wait_front(2);
                if (valid != 0) {
                    const uint32_t p0        = pl[b * 4 + 0];
                    const uint32_t phys_blk0 = pl[b * 4 + 1];
                    const uint32_t phys_blk1 = pl[b * 4 + 2];
                    const uint32_t tb0 = (p0 % BLOCK_SIZE) >> 5;
                    const uint32_t tb1 = ((p0 + R - 1) % BLOCK_SIZE) >> 5;
                    const uint32_t page0 = ((phys_blk0 * NKV + h) * BT + tb0) * 8 + j;
                    const uint32_t page1 = ((phys_blk1 * NKV + h) * BT + tb1) * 8 + j;
                    const uint32_t po = cout.get_read_ptr();
                    noc_async_write(po, dst.get_noc_addr(page0), TB8);
                    if (page1 != page0) {
                        noc_async_write(po + TB8, dst.get_noc_addr(page1), TB8);
                    }
                    noc_async_write_barrier();
                }
                cout.pop_front(2);
            }
        };

        if (is_v == 0) {
            run_dm1(TensorAccessor(kpool_a, kpool_addr, TB8));
        } else {
            run_dm1(TensorAccessor(vpool_a, vpool_addr, TB8));
        }
    }
}
