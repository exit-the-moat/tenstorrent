#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// blk2mask_dm.cpp: Build exact TILE-layout [1, 1, S, Lk] bf16 additive attention mask
// directly from topk block ids tb [1, 1, S, TOPB] uint32 RM.
// Parallel on both DM RISCs per core:
//   - Phase 1: NCRISC (ROLE 0) reads tb rows 0..15 & fills bm[0..15];
//              BRISC  (ROLE 1) reads tb rows 16..31 & fills bm[16..31] concurrently!
//   - Symmetric L1 barrier via sem0/sem1 + invalidate_l1_cache().
//   - Phase 2: NCRISC generates & writes EVEN col-tiles; BRISC generates & writes ODD col-tiles.

static constexpr uint32_t MASK_BF16_PAIR = 0xCE6ECE6Eu;  // -1e9 in bf16 (0xCE6E) packed x2

FORCE_INLINE void fill_tile(
    volatile tt_l1_ptr uint32_t* tile_u32,
    const volatile tt_l1_ptr uint32_t* bm,
    uint32_t r0_global,
    uint32_t ct,
    uint32_t bm_w) {
    const uint32_t c0 = ct << 5;
    const uint32_t b0 = ct << 3;

    if (c0 > r0_global + 31) {
        for (uint32_t i = 0; i < 512; i++) {
            tile_u32[i] = MASK_BF16_PAIR;
        }
        return;
    }

    const uint32_t w_idx0 = b0 >> 5;
    const uint32_t sh0 = b0 & 31;
    const uint32_t sh1 = sh0 + 4;

    for (uint32_t fh = 0; fh < 2; fh++) {
        const uint32_t r_base = fh << 4;
        volatile tt_l1_ptr uint32_t* f0 = tile_u32 + (fh << 8);
        volatile tt_l1_ptr uint32_t* f1 = f0 + 128;
        for (uint32_t lr = 0; lr < 16; lr++) {
            const uint32_t ri = r_base + lr;
            const uint32_t word = bm[ri * bm_w + w_idx0];
            const uint32_t m0 = word >> sh0;
            const uint32_t m1 = word >> sh1;
            volatile tt_l1_ptr uint32_t* d0 = f0 + (lr << 3);
            volatile tt_l1_ptr uint32_t* d1 = f1 + (lr << 3);
            uint32_t v;
            v = (m0 & 1u) ? 0u : MASK_BF16_PAIR; d0[0] = v; d0[1] = v;
            v = (m0 & 2u) ? 0u : MASK_BF16_PAIR; d0[2] = v; d0[3] = v;
            v = (m0 & 4u) ? 0u : MASK_BF16_PAIR; d0[4] = v; d0[5] = v;
            v = (m0 & 8u) ? 0u : MASK_BF16_PAIR; d0[6] = v; d0[7] = v;
            v = (m1 & 1u) ? 0u : MASK_BF16_PAIR; d1[0] = v; d1[1] = v;
            v = (m1 & 2u) ? 0u : MASK_BF16_PAIR; d1[2] = v; d1[3] = v;
            v = (m1 & 4u) ? 0u : MASK_BF16_PAIR; d1[4] = v; d1[5] = v;
            v = (m1 & 8u) ? 0u : MASK_BF16_PAIR; d1[6] = v; d1[7] = v;
        }
    }

    if (c0 + 31 >= r0_global) {
        volatile tt_l1_ptr uint16_t* tile_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_u32);
        for (uint32_t ri = 0; ri < 32; ri++) {
            const uint32_t p = r0_global + ri;
            const uint32_t t_lo = ((p + 1) >> 2) << 2;
            if (t_lo <= p && p >= c0 && t_lo <= c0 + 31) {
                const uint32_t fh = ri >> 4;
                const uint32_t lr = ri & 15;
                for (uint32_t col = t_lo; col <= p; col++) {
                    if (col >= c0 && col < c0 + 32) {
                        const uint32_t lc = col - c0;
                        const uint32_t fc = lc >> 4;
                        const uint32_t lc16 = lc & 15;
                        const uint32_t face_off = ((fh * 2 + fc) << 8) + (lr << 4) + lc16;
                        tile_u16[face_off] = 0u;
                    }
                }
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t TOPB = get_compile_time_arg_val(1);
    constexpr uint32_t BM_W = get_compile_time_arg_val(2);
    constexpr auto tb_a = TensorAccessorArgs<3>();
    constexpr auto out_a = TensorAccessorArgs<tb_a.next_compile_time_args_offset()>();

    const uint32_t tb_addr  = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t rt0      = get_arg_val<uint32_t>(2);
    const uint32_t nrt      = get_arg_val<uint32_t>(3);
    const uint32_t start    = get_arg_val<uint32_t>(4);
    const uint32_t Ct       = get_arg_val<uint32_t>(5);
    const uint32_t my_x     = get_arg_val<uint32_t>(6);
    const uint32_t my_y     = get_arg_val<uint32_t>(7);

    const uint32_t bm_addr = get_write_ptr(1);
    volatile tt_l1_ptr uint32_t* bm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bm_addr);
    const uint32_t my_sem_id   = ROLE == 0 ? 0 : 1;
    const uint32_t peer_sem_id = ROLE == 0 ? 1 : 0;
    volatile tt_l1_ptr uint32_t* peer_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(peer_sem_id));

    const auto tb  = TensorAccessor(tb_a, tb_addr, TOPB * 4);
    const auto out = TensorAccessor(out_a, out_addr, 2048);
    // CB 0 has 4 slots of TOPB*4 B: ROLE 0 uses slots 0,1; ROLE 1 uses slots 2,3
    const uint32_t tb_b0 = get_write_ptr(0) + (ROLE * 2) * (TOPB * 4);
    const uint32_t tb_b1 = tb_b0 + (TOPB * 4);
    const uint32_t tbase = get_write_ptr(ROLE == 0 ? 2 : 3);
    const uint32_t ri_lo = ROLE * 16;

    for (uint32_t rti = 0; rti < nrt; rti++) {
        const uint32_t rt = rt0 + rti;
        const uint32_t r0 = rt << 5;
        const uint32_t r0_global = start + r0;

        // Phase 1: each RISC zeroes and populates its own 16 rows of bm concurrently
        const uint32_t nb_max_w = (((start + r0 + 32) >> 2) + 31) >> 5;
        const uint32_t active_w = nb_max_w < BM_W ? nb_max_w : BM_W;
        for (uint32_t k = 0; k < 16; k++) {
            const uint32_t ri = ri_lo + k;
            for (uint32_t w = 0; w < active_w; w++) {
                bm[ri * BM_W + w] = 0u;
            }
        }
        noc_async_read(tb.get_noc_addr(r0 + ri_lo), tb_b0, TOPB * 4);
        for (uint32_t k = 0; k < 16; k++) {
            const uint32_t ri = ri_lo + k;
            const uint32_t cur = (k & 1u) ? tb_b1 : tb_b0;
            const uint32_t nxt = (k & 1u) ? tb_b0 : tb_b1;
            noc_async_read_barrier();
            if (k + 1 < 16) {
                noc_async_read(tb.get_noc_addr(r0 + ri + 1), nxt, TOPB * 4);
            }
            const uint32_t p = r0_global + ri;
            const uint32_t nb_p = (p + 1) >> 2;
            volatile tt_l1_ptr uint32_t* row_bm = bm + ri * BM_W;
            if (nb_p <= TOPB) {
                const uint32_t full_w = nb_p >> 5;
                for (uint32_t w = 0; w < full_w; w++) row_bm[w] = 0xFFFFFFFFu;
                const uint32_t rem = nb_p & 31;
                if (rem) row_bm[full_w] = (1u << rem) - 1u;
            } else {
                const volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cur);
                for (uint32_t i = 0; i < TOPB; i++) {
                    const uint32_t b = ids[i];
                    if (b < nb_p) {
                        row_bm[b >> 5] |= (1u << (b & 31));
                    }
                }
            }
        }

        // Symmetric L1 barrier so both RISCs see all 32 rows of bm
        noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(peer_sem, 1);
        noc_semaphore_set(peer_sem, 0);
        invalidate_l1_cache();

        // Phase 2: NCRISC writes even col-tiles, BRISC writes odd col-tiles
        const uint32_t tile_row_off = rt * Ct;
        uint32_t slot = 0;
        for (uint32_t ct = ROLE; ct < Ct; ct += 2) {
            const uint32_t addr = tbase + (slot << 11);
            fill_tile(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), bm, r0_global, ct, BM_W);
            noc_async_write(addr, out.get_noc_addr(tile_row_off + ct), 2048);
            slot = (slot + 1u) & 3u;
            if (slot == 0) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();

        if (rti + 1 < nrt) {
            noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(peer_sem, 1);
            noc_semaphore_set(peer_sem, 0);
        }
    }
}
