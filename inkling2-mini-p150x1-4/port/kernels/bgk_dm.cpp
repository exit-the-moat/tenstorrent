// SPDX-License-Identifier: Apache-2.0
// bsfp4 S34: prefill band-gather of the attention bias (replaces ttnn.embedding + permute):
//   out[h, m, k] = tbl[m][t(m, k)][h], t = idx[m, k] - m * TBL (idx = the gather rows of ink_prefill._idx)
// tbl: [1, 1, M, TBL * NH] bf16 ROW_MAJOR in L1, one page per token (TBL rows of NH values); idx: uint32 [mb, Wb] RM;
// out: [1, NH, mb, Wb] bf16 TILE. Job = (32-row block, 32-key tile): the 32 x 32 idx block, then per row either ONE
// read of 32 consecutive table rows (the band: idx descends by 1 along k) or 32 single-row reads (clamp boundaries),
// scattered into the NH head tiles in L1, written as pages (h, mt, kt). Both RISCs, jobs split between them.
// Values are moved, not computed: bitwise identical to the embedding gather.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t TBL = get_compile_time_arg_val(2);
    constexpr uint32_t RB = NH * 2;                         // bytes per table row
    constexpr auto idx_a = TensorAccessorArgs<3>();
    const uint32_t MT = get_arg_val<uint32_t>(5), WT = get_arg_val<uint32_t>(6);
    // ALN: the table's NOC read alignment (16 in L1, 64 in DRAM): a read lands at the same offset mod ALN as its
    // source, so every row region is read from its aligned start and the data pointer kept per key (pp)
    const uint32_t ALN = get_arg_val<uint32_t>(7);
    const uint32_t SLOT = get_arg_val<uint32_t>(8);   // a key row with alignment slack (multiple of ALN, host)
    const uint32_t SR = 32 * SLOT;                        // staging bytes per token row   // runtime: no recompile per key length
    constexpr auto tbl_a = TensorAccessorArgs<idx_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<tbl_a.next_compile_time_args_offset()>();
    const auto idx = TensorAccessor(idx_a, get_arg_val<uint32_t>(0), WT * 32 * 4);
    const auto tbl = TensorAccessor(tbl_a, get_arg_val<uint32_t>(1), TBL * RB);
    const auto out = TensorAccessor(out_a, get_arg_val<uint32_t>(2), 2048);
    const uint32_t j0 = get_arg_val<uint32_t>(3), nj = get_arg_val<uint32_t>(4);
    // this RISC's share: the reader the first half of the core's jobs, the writer the rest
    const uint32_t half = (nj + 1) / 2, a = ROLE == 0 ? j0 : j0 + half, b = ROLE == 0 ? j0 + half : j0 + nj;
    CircularBuffer cbi(ROLE == 0 ? 0 : 3), cbs(ROLE == 0 ? 1 : 4), cbt(ROLE == 0 ? 2 : 5);
    cbi.reserve_back(1);
    cbs.reserve_back(1);
    cbt.reserve_back(1);
    const uint32_t ib = cbi.get_write_ptr();   // 32 x 32 uint32 idx block, then 32 x 32 row pointers (pp)
    volatile tt_l1_ptr uint32_t* pp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib + 4096);
    const uint32_t sb = (cbs.get_write_ptr() + 63) & ~63u;   // 64-B aligned (DRAM reads keep src / dst offsets mod 64)   // 32 rows x 32 keys x RB bytes (key j of row i at i*32*RB + (31-j)*RB)
    const uint32_t tb = cbt.get_write_ptr();   // NH output tiles
    for (uint32_t job = a; job < b; job++) {
        const uint32_t mt = job / WT, kt = job % WT;
        for (uint32_t i = 0; i < 32; i++) {
            noc_async_read(idx.get_noc_addr(mt * 32 + i, kt * 128), ib + i * 128, 128);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 32; i++) {
            volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ib + i * 128);
            const uint32_t v0 = v[0], m = v0 / TBL, t0 = v0 - m * TBL;
            bool run = t0 >= 31;
            for (uint32_t j = 1; run && j < 32; j++) run = v[j] == v0 - j;
            const uint32_t si = sb + i * SR;
            if (run) {   // rows t0 - 31 .. t0 of token m, contiguous in its page
                const uint64_t src = tbl.get_noc_addr(m, (t0 - 31) * RB);
                const uint32_t lo = static_cast<uint32_t>(src) & (ALN - 1);
                noc_async_read(src - lo, si, (lo + 32 * RB + ALN - 1) & ~(ALN - 1));
                for (uint32_t j = 0; j < 32; j++) pp[i * 32 + j] = si + lo + (31 - j) * RB;
            } else {
                for (uint32_t j = 0; j < 32; j++) {
                    const uint32_t mj = v[j] / TBL, tj = v[j] - mj * TBL;
                    const uint64_t src = tbl.get_noc_addr(mj, tj * RB);
                    const uint32_t lo = static_cast<uint32_t>(src) & (ALN - 1), slot = si + j * SLOT;
                    noc_async_read(src - lo, slot, (lo + RB + ALN - 1) & ~(ALN - 1));
                    pp[i * 32 + j] = slot + lo;
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write_barrier();   // the previous job's tiles have left L1
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t rowoff = ((i >> 4) * 2) * 256 + (i & 15) * 16;   // element offset of (row i, col 0) in a tile
            for (uint32_t j = 0; j < 32; j++) {
                volatile tt_l1_ptr uint16_t* r = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pp[i * 32 + j]);
                const uint32_t e = rowoff + (j >> 4) * 256 + (j & 15);
                volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tb) + e;
#pragma GCC unroll 8
                for (uint32_t h = 0; h < NH; h++) {
                    o[h * 1024] = r[h];
                }
            }
        }
        for (uint32_t h = 0; h < NH; h++) {
            noc_async_write(tb + h * 2048, out.get_noc_addr((h * MT + mt) * WT + kt), 2048);
        }
    }
    noc_async_write_barrier();
}
