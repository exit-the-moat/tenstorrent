// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p4_hc v5: Single-Pass L1-Resident Prefill HC Data Movement (ROLE 0 = NCRISC/NOC0, ROLE 1 = BRISC/NOC1).
// - Multi-quadrant (2x2 default) rectangular multicast with DRAM-edge leaders & round-robin cid assignment.
// - Uniform W_CAP = 64 bf8 tiles (69.6 KB, 64-B aligned):
//     * Phase 2a: wd [8192, 256] = 32 chunks x 64 tiles (BK1 = 8, 4-wide matmul_block in TRISC!)
//     * Phase 2b (if COMBINE): wi [8192, 32] = 4 chunks x 64 tiles (only 4 syncs + 4 DST acquires!)
//     * Phase 3: w2_pk [64, 8, 4] = 32 chunks x 64 tiles (BK2 = 2 cols, 8-col TRISC batches!)
// - DRAM bank-convoy stagger in Phase 1 + full-duplex NOC0 (reads) / NOC1 (hout & overlapped mixed writes).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w1a   = 0;
constexpr uint32_t cb_w1b   = 1;
constexpr uint32_t cb_hupd  = 3;
constexpr uint32_t cb_nw    = 4;
constexpr uint32_t cb_nw_rm = 5;
constexpr uint32_t cb_ones  = 6;
constexpr uint32_t cb_mix   = 16;
constexpr uint32_t cb_iv    = 17;
constexpr uint32_t cb_h_in  = 20;
constexpr uint32_t cb_o     = 21;
constexpr uint32_t cb_l     = 22;
constexpr uint32_t cb_sel   = 23;
constexpr uint32_t cb_hw    = 25;

constexpr uint32_t TB    = 2048;          // bf16 tile bytes
constexpr uint32_t TB8   = 1088;          // bf8 tile bytes
constexpr uint32_t W_CAP = 64;            // exact chunk size for wd, wi, AND w2!
constexpr uint32_t W_BYTES = W_CAP * TB8; // 69,632 B (64-B aligned)

template <typename AccT>
static FORCE_INLINE void mcast_chunk(
    const bool is_leader,
    const bool active,
    const uint32_t q_nc,
    CircularBuffer& cw,
    const AccT& w_acc,
    const uint32_t page_start,
    const uint32_t w_base,
    const uint64_t mcast_w_addr,
    const uint64_t leader_rdy_noc_addr,
    volatile tt_l1_ptr uint32_t* rdy_ptr,
    const uint32_t val_l1_addr,
    volatile tt_l1_ptr uint32_t* val_ptr,
    const uint64_t mcast_val_addr,
    uint32_t& seq) {
    seq++;
    if (is_leader) {
        if (active) cw.reserve_back(W_CAP);
        for (uint32_t i = 0; i < W_CAP; i++) {
            noc_async_read(w_acc.get_noc_addr(page_start + i), w_base + i * TB8, TB8);
        }
        noc_async_read_barrier();
        if (q_nc > 1) {
            noc_semaphore_set(val_ptr, seq);
            asm volatile("" ::: "memory");
            noc_semaphore_wait_min(rdy_ptr, seq * (q_nc - 1));
            noc_async_write_multicast(w_base, mcast_w_addr, W_BYTES, q_nc - 1);
            // Mandatory on Blackhole: flush data mcast before semaphore mcast (separate cmd FIFOs)
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(val_l1_addr, mcast_val_addr, q_nc - 1);
            noc_async_write_barrier();
        }
        if (active) cw.push_back(W_CAP);
    } else {
        if (active) cw.reserve_back(W_CAP);
        noc_semaphore_inc(leader_rdy_noc_addr, 1);
        noc_semaphore_wait_min(val_ptr, seq);
        if (active) cw.push_back(W_CAP);
    }
}

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t NT       = get_compile_time_arg_val(1);  // 64
    constexpr uint32_t MT       = get_compile_time_arg_val(2);  // M / 32
    constexpr uint32_t NC       = get_compile_time_arg_val(3);  // GX * GY
    constexpr uint32_t NITERS   = get_compile_time_arg_val(4);  // ceil(MT / NC)
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(5);  // 0 or 1
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(6);  // 0 or 1
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(7);  // 0 or 1
    constexpr uint32_t SEM_RDY  = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_VAL  = get_compile_time_arg_val(9);

    constexpr uint32_t KS       = MT * NT;
    // Total chunks in combined w1_pk = [wd (32*64 = 2048 pages), optional wi (4*64 = 256 pages)]
    constexpr uint32_t W1_NCHUNKS = COMBINE ? 36 : 32;

    // Per-core quadrant multicast geometry:
    // NOC_0 (+X,+Y) leader MUST be at (min_x, min_y); NOC_1 (-X,-Y) leader MUST be at (max_x, max_y)
    // so every quadrant's multicast stays 100% inside its own box with ZERO torus wrap-around and
    // ZERO cross-quadrant NOC_CMD_PATH_RESERVE overlap!
    const uint32_t cid       = get_arg_val<uint32_t>(0);
    const uint32_t is_min_u  = get_arg_val<uint32_t>(1);
    const uint32_t is_max_u  = get_arg_val<uint32_t>(2);
    const uint32_t q_id      = get_arg_val<uint32_t>(3);
    const uint32_t q_nc      = get_arg_val<uint32_t>(4);
    const uint32_t min_x     = get_arg_val<uint32_t>(5);
    const uint32_t min_y     = get_arg_val<uint32_t>(6);
    const uint32_t max_x     = get_arg_val<uint32_t>(7);
    const uint32_t max_y     = get_arg_val<uint32_t>(8);

    const bool is_leader     = (noc_index == 0) ? (is_min_u != 0) : (is_max_u != 0);
    const uint32_t leader_x  = (noc_index == 0) ? min_x : max_x;
    const uint32_t leader_y  = (noc_index == 0) ? min_y : max_y;
    const uint32_t MC_X0     = (noc_index == 0) ? min_x : max_x;
    const uint32_t MC_Y0     = (noc_index == 0) ? min_y : max_y;
    const uint32_t MC_X1     = (noc_index == 0) ? max_x : min_x;
    const uint32_t MC_Y1     = (noc_index == 0) ? max_y : min_y;

    const uint32_t rdy_l1_addr = get_semaphore(SEM_RDY);
    const uint32_t val_l1_addr = get_semaphore(SEM_VAL);
    volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_l1_addr);
    volatile tt_l1_ptr uint32_t* val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1_addr);
    const uint64_t leader_rdy_noc_addr = get_noc_addr(leader_x, leader_y, rdy_l1_addr);
    const uint64_t mcast_val_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, val_l1_addr);

    uint32_t seq = 0;

    if constexpr (ROLE == 0) {
        constexpr auto h_a  = TensorAccessorArgs<10>();
        constexpr auto nw_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
        constexpr auto w1_a = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
        constexpr auto w2_a = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
        constexpr auto o_a  = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
        constexpr auto l_a  = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

        const uint32_t h_addr  = get_common_arg_val<uint32_t>(0);
        const uint32_t nw_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t w1_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t w2_addr = get_common_arg_val<uint32_t>(3);
        const uint32_t o_addr  = get_common_arg_val<uint32_t>(4);
        const uint32_t l_addr  = get_common_arg_val<uint32_t>(5);

        const auto hh  = TensorAccessor(h_a, h_addr, TB);
        const auto nww = TensorAccessor(nw_a, nw_addr, 4096);
        const auto w1  = TensorAccessor(w1_a, w1_addr, TB8);
        const auto w2  = TensorAccessor(w2_a, w2_addr, TB8);

        CircularBuffer cw1a(cb_w1a), chupd(cb_hupd), cnw(cb_nw), cnw_rm(cb_nw_rm), c1(cb_ones);
        const uint32_t w_base = cw1a.get_write_ptr();
        const uint64_t mcast_w_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, w_base);

        cnw_rm.reserve_back(1);
        const uint32_t nw_rm_base = cnw_rm.get_write_ptr();
        for (uint32_t s = 0; s < 4; s++) {
            noc_async_read(nww.get_noc_addr(s), nw_rm_base + s * 4096, 4096);
        }

        c1.reserve_back(1);
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 512; i++) o32[i] = 0x3F803F80u;
        asm volatile("" ::: "memory");
        c1.push_back(1);

        if constexpr (FUSE_INJ == 1) {
            CircularBuffer csel(cb_sel);
            csel.reserve_back(4);
            const uint32_t sbase = csel.get_write_ptr();
            uint32_t* sp = reinterpret_cast<uint32_t*>(sbase);
            #pragma GCC unroll 8
            for (uint32_t i = 0; i < 4 * 512; i++) sp[i] = 0;
            for (uint32_t j = 0; j < 4; j++) {
                uint32_t* tj = reinterpret_cast<uint32_t*>(sbase + j * TB);
                const uint32_t r0 = j * 8;
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; i++) {
                    tj[r0 + i] = 0x3F803F80u;
                    tj[128 + r0 + i] = 0x3F803F80u;
                }
            }
            asm volatile("" ::: "memory");
            csel.push_back(4);
        }

        noc_async_read_barrier();
        cnw_rm.push_back(1);

        auto push_nw_stream = [&](uint32_t s) {
            const uint32_t* src_s = reinterpret_cast<const uint32_t*>(nw_rm_base + s * 4096);
            for (uint32_t b = 0; b < NT; b += 8) {
                cnw.reserve_back(8);
                const uint32_t wb = cnw.get_write_ptr();
                for (uint32_t k = 0; k < 8; k++) {
                    uint32_t* dst = reinterpret_cast<uint32_t*>(wb + k * TB);
                    const uint32_t* src = src_s + (b + k) * 16;
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; i++) {
                        uint32_t v0 = src[i];
                        uint32_t v1 = src[8 + i];
                        dst[i]       = v0;
                        dst[128 + i] = v1;
                        dst[256 + i] = v0;
                        dst[384 + i] = v1;
                    }
                }
                asm volatile("" ::: "memory");
                cnw.push_back(8);
            }
        };

        for (uint32_t it = 0; it < NITERS; it++) {
            if (it * NC + q_id >= MT) break;
            const uint32_t r = it * NC + cid;
            const bool active = (r < MT);

            // ---------------- PHASE 1: Stream h (+ o_prev, iv_prev) + expand nw ----------------
            if (active) {
                if constexpr (FUSE_INJ == 1) {
                    const auto oo = TensorAccessor(o_a, o_addr, TB);
                    const auto ll = TensorAccessor(l_a, l_addr, TB);
                    CircularBuffer ch_in(cb_h_in), co(cb_o), cl(cb_l);

                    cl.reserve_back(1);
                    noc_async_read(ll.get_noc_addr(r), cl.get_write_ptr(), TB);
                    noc_async_read_barrier();
                    cl.push_back(1);

                    for (uint32_t b = 0; b < NT; b += 16) {
                        co.reserve_back(16);
                        const uint32_t po = co.get_write_ptr();
                        const uint32_t rot16 = cid & 15;
                        for (uint32_t kk = 0; kk < 16; kk++) {
                            const uint32_t k = (kk + rot16) & 15;
                            noc_async_read(oo.get_noc_addr(r * NT + b + k), po + k * TB, TB);
                        }
                        noc_async_read_barrier();
                        co.push_back(16);
                    }

                    for (uint32_t s = 0; s < 4; s++) {
                        const uint32_t hbase = s * KS + r * NT;
                        const uint32_t rot8 = (cid + s * 2) & 7;
                        for (uint32_t b = 0; b < NT; b += 8) {
                            ch_in.reserve_back(8);
                            const uint32_t ph = ch_in.get_write_ptr();
                            for (uint32_t kk = 0; kk < 8; kk++) {
                                const uint32_t k = (kk + rot8) & 7;
                                noc_async_read(hh.get_noc_addr(hbase + b + k), ph + k * TB, TB);
                            }
                            noc_async_read_barrier();
                            ch_in.push_back(8);
                        }
                        push_nw_stream(s);
                    }
                } else {
                    for (uint32_t s = 0; s < 4; s++) {
                        const uint32_t hbase = s * KS + r * NT;
                        const uint32_t rot16 = (cid + s * 4) & 15;
                        for (uint32_t b = 0; b < NT; b += 16) {
                            chupd.reserve_back(16);
                            const uint32_t ph = chupd.get_write_ptr();
                            for (uint32_t kk = 0; kk < 16; kk++) {
                                const uint32_t k = (kk + rot16) & 15;
                                noc_async_read(hh.get_noc_addr(hbase + b + k), ph + k * TB, TB);
                            }
                            noc_async_read_barrier();
                            chupd.push_back(16);
                        }
                        push_nw_stream(s);
                    }
                }
            }

            // ---------------- PHASE 2: w1_pk even chunks (wd 0..30 + optional wi 32,34) -> cb_w1a ----------------
            for (uint32_t c = 0; c < W1_NCHUNKS; c += 2) {
                mcast_chunk(
                    is_leader, active, q_nc, cw1a, w1, c * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }

            // ---------------- PHASE 3: w2_pk even chunks (kb = 0, 2, ..., 30; BK2 = 2 cols) -> cb_w1a ----------------
            for (uint32_t kb = 0; kb < 32; kb += 2) {
                mcast_chunk(
                    is_leader, active, q_nc, cw1a, w2, kb * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }
        }
        noc_async_atomic_barrier();
        noc_async_write_barrier();
    } else {
        // ROLE == 1: BRISC / NOC_1
        constexpr auto w1_a  = TensorAccessorArgs<10>();
        constexpr auto w2_a  = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
        constexpr auto mix_a = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
        constexpr auto iv_a  = TensorAccessorArgs<mix_a.next_compile_time_args_offset()>();
        constexpr auto ho_a  = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();

        const uint32_t w1_addr  = get_common_arg_val<uint32_t>(0);
        const uint32_t w2_addr  = get_common_arg_val<uint32_t>(1);
        const uint32_t mix_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t iv_addr  = get_common_arg_val<uint32_t>(3);
        const uint32_t ho_addr  = get_common_arg_val<uint32_t>(4);

        const auto w1  = TensorAccessor(w1_a, w1_addr, TB8);
        const auto w2  = TensorAccessor(w2_a, w2_addr, TB8);
        const auto mmx = TensorAccessor(mix_a, mix_addr, TB);

        CircularBuffer cw1b(cb_w1b), cmix(cb_mix);
        const uint32_t w_base = cw1b.get_write_ptr();
        const uint64_t mcast_w_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, w_base);

        for (uint32_t it = 0; it < NITERS; it++) {
            if (it * NC + q_id >= MT) break;
            const uint32_t r = it * NC + cid;
            const bool active = (r < MT);

            // ---------------- PHASE 1: Write hout[0..3, r, 0..63] in parallel on NOC 1 ----------------
            if constexpr (FUSE_INJ == 1 && WRITE_H == 1) {
                if (active) {
                    const auto hho = TensorAccessor(ho_a, ho_addr, TB);
                    CircularBuffer chw(cb_hw);
                    for (uint32_t s = 0; s < 4; s++) {
                        const uint32_t hbase = s * KS + r * NT;
                        const uint32_t rot8 = (cid + s * 2) & 7;
                        for (uint32_t b = 0; b < NT; b += 8) {
                            chw.wait_front(8);
                            const uint32_t pw = chw.get_read_ptr();
                            for (uint32_t kk = 0; kk < 8; kk++) {
                                const uint32_t k = (kk + rot8) & 7;
                                noc_async_write(pw + k * TB, hho.get_noc_addr(hbase + b + k), TB);
                            }
                            noc_async_writes_flushed();
                            chw.pop_front(8);
                        }
                    }
                }
            }

            // ---------------- PHASE 2: w1_pk odd chunks (wd 1..31 + optional wi 33,35) -> cb_w1b ----------------
            for (uint32_t c = 1; c < W1_NCHUNKS; c += 2) {
                mcast_chunk(
                    is_leader, active, q_nc, cw1b, w1, c * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }

            // ---------------- PHASE 3: w2_pk odd chunks (kb = 1, 3, ..., 31; BK2 = 2) + 8-tile mix write ----------------
            for (uint32_t kb = 1; kb < 32; kb += 2) {
                mcast_chunk(
                    is_leader, active, q_nc, cw1b, w2, kb * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
                if (active && ((kb & 3) == 3)) {
                    const uint32_t b0 = (kb - 3) * 2;  // 0, 8, 16, ..., 56
                    cmix.wait_front(8);
                    const uint32_t pm = cmix.get_read_ptr();
                    for (uint32_t i = 0; i < 8; i++) {
                        noc_async_write(pm + i * TB, mmx.get_noc_addr(r * NT + b0 + i), TB);
                    }
                    noc_async_writes_flushed();
                    cmix.pop_front(8);
                }
            }

            if constexpr (COMBINE == 1) {
                if (active) {
                    const auto iiv = TensorAccessor(iv_a, iv_addr, TB);
                    CircularBuffer civ(cb_iv);
                    civ.wait_front(1);
                    noc_async_write(civ.get_read_ptr(), iiv.get_noc_addr(r), TB);
                    noc_async_writes_flushed();
                    civ.pop_front(1);
                }
            }
        }
        noc_async_atomic_barrier();
        noc_async_write_barrier();
    }
}
