// ============================================================================
// mega_gdn_kernel.cpp — 1-Card 1-Program Fused Qwen4 GDN Layer Megakernel
//
// Fuses all 7 ops of a 1-card Plain B=1 (native bf4_bf8, Q4_QSA_BSFP4=0) GDN
// layer into 1 single Tensix ProgramDescriptor across the 11x10 (110-core) grid:
//   Stage 1 (0x01): gdn_in   (8 cores,   8-bank DRAM-sharded matmul: x -> u)
//   Stage 2 (0x02): gdnq5    (64 cores,  Nv=32 CS=2 GDN recurrence: u,conv,rec -> o)
//   Stage 3 (0x04): gdn_out  (8 cores,   8-bank DRAM-sharded matmul: o -> mo)
//   Stage 4 (0x08): hc2_inj1 (66 cores,  post-GDN HC inject + pre-MoE norm: h,injb,mo -> xm,injm,h_mid)
//   Stage 5 (0x10): rt9      (72 cores,  fused 9-tile router: xm -> val,idx)
//   Stage 6 (0x20): emmv_bf  (110 cores, native bf4/bf8 MoE: xm,w_gu,w_dn,idx,val -> y_l1)
//   Stage 7 (0x40): hc2_inj2 (66 cores,  post-MoE HC inject + next-layer norm: h_mid,injm,y_l1 -> x_next,injb_next,h_out)
// ============================================================================

#include <cstdint>
#include "mega_cb_reconfig.hpp"
#include "stage_dram_mm.hpp"
#ifdef MEGA_USE_FULL_GDNQ5
#include "stage_gdnq5_full.hpp"
#else
#include "stage_gdnq5.hpp"
#endif
#ifdef MEGA_USE_FULL_HC2
#include "stage_hc2_full.hpp"
#else
#include "stage_hc2.hpp"
#endif
#ifdef MEGA_USE_FULL_RT9
#include "stage_rt9_full.hpp"
#else
#include "stage_rt9.hpp"
#endif
#ifdef MEGA_USE_FULL_EMMV
#include "stage_emmv_full.hpp"
#else
#include "stage_emmv.hpp"
#endif

void kernel_main() {
    // Compile-time per-core role flags (dead-code eliminated per KernelGroup)
    constexpr bool is_dram_mm_core = get_named_compile_time_arg_val("is_dram_mm_core") == 1;
    constexpr uint32_t dram_bank_id = get_named_compile_time_arg_val("dram_bank_id");
    constexpr bool is_gdnq5_core   = get_named_compile_time_arg_val("is_gdnq5_core") == 1;
    constexpr bool is_hc2_w_core   = get_named_compile_time_arg_val("is_hc2_w_core") == 1;
    constexpr bool is_hc2_r_core   = get_named_compile_time_arg_val("is_hc2_r_core") == 1;
    constexpr bool is_rt9_core     = get_named_compile_time_arg_val("is_rt9_core") == 1;
    constexpr bool is_emmv_core    = get_named_compile_time_arg_val("is_emmv_core") == 1;
    constexpr bool is_coord_core   = get_named_compile_time_arg_val("is_coord_core") == 1;

    constexpr uint32_t stage_mask  = get_named_compile_time_arg_val("stage_mask");
    constexpr uint32_t num_layers  = get_named_compile_time_arg_val("num_layers");
    constexpr uint32_t num_cores   = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t coord_noc_x = get_named_compile_time_arg_val("coord_noc_x");
    constexpr uint32_t coord_noc_y = get_named_compile_time_arg_val("coord_noc_y");
    constexpr uint32_t mcast_x0    = get_named_compile_time_arg_val("mcast_x0");
    constexpr uint32_t mcast_y0    = get_named_compile_time_arg_val("mcast_y0");
    constexpr uint32_t mcast_x1    = get_named_compile_time_arg_val("mcast_x1");
    constexpr uint32_t mcast_y1    = get_named_compile_time_arg_val("mcast_y1");

    // Common RTAs: CB reconfig tables (0..4) + stage tensor addresses & dims (5..33)
    const uint32_t cb_cfg_mm_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t cb_cfg_gdn_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t cb_cfg_hc2_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t cb_cfg_rt9_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t cb_cfg_emmv_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t x_addr           = get_common_arg_val<uint32_t>(5);
    const uint32_t w_in_addr        = get_common_arg_val<uint32_t>(6);
    const uint32_t u_addr           = get_common_arg_val<uint32_t>(7);
    const uint32_t o_addr           = get_common_arg_val<uint32_t>(8);
    const uint32_t w_out_addr       = get_common_arg_val<uint32_t>(9);
    const uint32_t mo_addr          = get_common_arg_val<uint32_t>(10);
    constexpr uint32_t gdn_in_kt        = get_named_compile_time_arg_val("gdn_in_kt");
    constexpr uint32_t gdn_in_nt_bank   = get_named_compile_time_arg_val("gdn_in_nt_bank");
    constexpr uint32_t gdn_out_kt       = get_named_compile_time_arg_val("gdn_out_kt");
    constexpr uint32_t gdn_out_nt_bank  = get_named_compile_time_arg_val("gdn_out_nt_bank");

    const uint32_t conv_pk_addr     = get_common_arg_val<uint32_t>(15);
    const uint32_t wpk5_addr        = get_common_arg_val<uint32_t>(16);
    const uint32_t onw_addr         = get_common_arg_val<uint32_t>(17);
    const uint32_t rec_addr         = get_common_arg_val<uint32_t>(18);

    const uint32_t h_in_addr        = get_common_arg_val<uint32_t>(19);
    const uint32_t injb_in_addr     = get_common_arg_val<uint32_t>(20);
    const uint32_t w1_grm_addr      = get_common_arg_val<uint32_t>(21);
    const uint32_t w2_grm_addr      = get_common_arg_val<uint32_t>(22);
    const uint32_t xm_addr          = get_common_arg_val<uint32_t>(23);
    const uint32_t injm_addr        = get_common_arg_val<uint32_t>(24);
    const uint32_t h_mid_addr       = get_common_arg_val<uint32_t>(25);

    const uint32_t rt9_w_addr       = get_common_arg_val<uint32_t>(26);
    const uint32_t val_addr         = get_common_arg_val<uint32_t>(27);
    const uint32_t idx_addr         = get_common_arg_val<uint32_t>(28);

    const uint32_t w_gu_addr        = get_common_arg_val<uint32_t>(29);
    const uint32_t w_dn_addr        = get_common_arg_val<uint32_t>(30);
    const uint32_t y_l1_addr        = get_common_arg_val<uint32_t>(31);

    const uint32_t w1_gra_addr      = get_common_arg_val<uint32_t>(32);
    const uint32_t w2_gra_addr      = get_common_arg_val<uint32_t>(33);
    const uint32_t x_next_addr      = get_common_arg_val<uint32_t>(34);
    const uint32_t injb_next_addr   = get_common_arg_val<uint32_t>(35);
    const uint32_t h_out_addr       = get_common_arg_val<uint32_t>(36);

    // Per-core RTAs: [0]=core_id (0..109), [1]=core_x (0..10), [2]=core_y (0..9)
    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t core_x  = get_arg_val<uint32_t>(1);
    const uint32_t core_y  = get_arg_val<uint32_t>(2);

#if defined(COMPILE_FOR_BRISC)
    const uint32_t sem_arrive_addr  = get_semaphore(8);
    const uint32_t sem_release_addr = get_semaphore(9);
    uint32_t barrier_epoch = 0;
    auto do_barrier = [&]() {
        if constexpr (__builtin_popcount(stage_mask) > 1 || num_layers > 1) {
            barrier_epoch++;
            mega_gdn::stage_barrier_brisc(
                sem_arrive_addr, sem_release_addr,
                coord_noc_x, coord_noc_y,
                mcast_x0, mcast_y0, mcast_x1, mcast_y1,
                num_cores, is_coord_core, barrier_epoch);
        }
    };
    auto do_release_only_barrier = [&]() {
        if constexpr (__builtin_popcount(stage_mask) > 1 || num_layers > 1) {
            barrier_epoch++;
            volatile tt_l1_ptr uint32_t* rel_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_release_addr);
            if (is_coord_core) {
                noc_async_write_barrier();
                *rel_ptr = barrier_epoch;
                uint64_t mcast_addr = (noc_index == 0)
                    ? get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem_release_addr)
                    : get_noc_multicast_addr(mcast_x1, mcast_y1, mcast_x0, mcast_y0, sem_release_addr);
                noc_semaphore_set_multicast(sem_release_addr, mcast_addr, num_cores - 1);
                noc_async_write_barrier();
            } else {
                noc_semaphore_wait_min(rel_ptr, barrier_epoch);
            }
        }
    };
#elif defined(COMPILE_FOR_NCRISC)
    const uint32_t sem_release_addr = get_semaphore(9);
    uint32_t barrier_epoch = 0;
    auto do_barrier = [&]() {
        if constexpr (__builtin_popcount(stage_mask) > 1 || num_layers > 1) {
            barrier_epoch++;
            volatile tt_l1_ptr uint32_t* rel_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_release_addr);
            noc_semaphore_wait_min(rel_ptr, barrier_epoch);
        }
    };
    auto do_release_only_barrier = do_barrier;
#else
    auto do_barrier = [&]() {};
    auto do_release_only_barrier = [&]() {};
#endif

    // Phase 2 PersistentLoop: execute `num_layers` (1 for Phase 1, 40 for Phase 2 Q4_MEGA_FULL=1)
    // inside ONE single Tensix program!
    for (uint32_t layer = 0; layer < num_layers; ++layer) {

    // ========================================================================
    // STAGE 1 (0x01): gdn_in (8 optimal DRAM-adjacent cores, 1/bank: x -> u)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 0)) != 0) {
        if constexpr (is_dram_mm_core) {
            mega_gdn::DramMMArgs mm_in = {
                .in0_addr    = x_addr,
                .w_addr      = w_in_addr,
                .out_addr    = u_addr,
                .bank_id     = dram_bank_id,
                .kt          = gdn_in_kt,
                .nt_per_bank = gdn_in_nt_bank,
                .n_start     = 0u,
                .n_end       = gdn_in_nt_bank,
                .cb_in0      = 35,
                .cb_in1      = 34,
                .cb_out      = 37,
            };
#if defined(COMPILE_FOR_NCRISC)
            mega_gdn::run_dram_mm_ncrisc(mm_in);
#elif defined(COMPILE_FOR_BRISC)
            mega_gdn::run_dram_mm_brisc(mm_in);
#elif defined(COMPILE_FOR_TRISC)
            mega_gdn::run_dram_mm_trisc(mm_in, layer == 0);
#endif
        }
        do_barrier();
    }

    // ========================================================================
    // STAGE 2 (0x02): gdnq5 (64 cores, Nv=32 CS=2 recurrence: u,conv,rec -> o)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 1)) != 0) {
        if constexpr (is_gdnq5_core) {
#ifndef MEGA_NO_RECONFIG
            mega_gdn::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(cb_cfg_gdn_addr));
#endif
#ifdef MEGA_USE_FULL_GDNQ5
            constexpr uint32_t G5_RTA_BASE = 3;
#if defined(COMPILE_FOR_NCRISC)
            stage_gdnq5::run_ncrisc(G5_RTA_BASE);
#elif defined(COMPILE_FOR_BRISC)
            stage_gdnq5::run_brisc(G5_RTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
            stage_gdnq5::run_trisc(G5_RTA_BASE);
#endif
#else
            stage_gdnq5::Args g5 = {
                .u_addr       = u_addr,
                .conv_pk_addr = conv_pk_addr,
                .wpk5_addr    = wpk5_addr,
                .onw_addr     = onw_addr,
                .rec_addr     = rec_addr,
                .o_addr       = o_addr,
                .core_id      = core_id,
            };
#if defined(COMPILE_FOR_NCRISC)
            stage_gdnq5::run_ncrisc(g5);
#elif defined(COMPILE_FOR_BRISC)
            stage_gdnq5::run_brisc(g5);
#elif defined(COMPILE_FOR_TRISC)
            stage_gdnq5::run_trisc(g5);
#endif
#endif
        }
        do_barrier();
    }

    // ========================================================================
    // STAGE 3 (0x04): gdn_out (8 cores: 0..7,0, 1 core/DRAM bank, single-pass N_BLK=8: o -> mo)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 2)) != 0) {
        if constexpr (is_dram_mm_core) {
            // Stage 3 uses static disjoint CBs 36, 34, 37 (zero reconfig needed!)
            mega_gdn::DramMMArgs mm_out = {
                .in0_addr    = o_addr,
                .w_addr      = w_out_addr,
                .out_addr    = mo_addr,
                .bank_id     = dram_bank_id,
                .kt          = gdn_out_kt,
                .nt_per_bank = gdn_out_nt_bank,
                .n_start     = 0u,
                .n_end       = gdn_out_nt_bank,
                .cb_in0      = 36,
                .cb_in1      = 34,
                .cb_out      = 37,
            };
#if defined(COMPILE_FOR_NCRISC)
            mega_gdn::run_dram_mm_ncrisc(mm_out);
#elif defined(COMPILE_FOR_BRISC)
            mega_gdn::run_dram_mm_brisc(mm_out);
#elif defined(COMPILE_FOR_TRISC)
            mega_gdn::run_dram_mm_trisc(mm_out, ((layer == 0) && ((stage_mask & (1u << 0)) == 0)) || ((stage_mask & (1u << 1)) != 0));
#endif
        }
        do_barrier();
    }

    // ========================================================================
    // STAGE 4 (0x08): hc2_inj #1 (66 cores, post-GDN inject + pre-MoE norm: grm)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 3)) != 0) {
        if constexpr (is_hc2_w_core || is_hc2_r_core) {
#ifndef MEGA_NO_RECONFIG
            mega_gdn::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(cb_cfg_hc2_addr));
#endif
#ifdef MEGA_USE_FULL_HC2
            constexpr uint32_t HC2_1_RTA_BASE = 3;
            if constexpr (is_hc2_r_core) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
                stage_hc2::red::run_red_dm<is_hc2_r_core>(HC2_1_RTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
                stage_hc2::red::run_red_compute(HC2_1_RTA_BASE);
#endif
            } else {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
                stage_hc2::worker::run_worker_dm<is_hc2_w_core>(HC2_1_RTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
                stage_hc2::worker::run_worker_compute(HC2_1_RTA_BASE);
#endif
            }
#else
            stage_hc2::Args hc1 = {
                .h_in_addr     = h_in_addr,
                .injb_in_addr  = injb_in_addr,
                .y_in_addr     = mo_addr,
                .w1_addr       = w1_grm_addr,
                .w2_addr       = w2_grm_addr,
                .x_out_addr    = xm_addr,
                .injb_out_addr = injm_addr,
                .h_out_addr    = h_mid_addr,
                .worker_id     = is_hc2_r_core ? core_y : (core_y * 8 + core_x),
                .is_reducer    = is_hc2_r_core,
            };
#if defined(COMPILE_FOR_NCRISC)
            stage_hc2::run_ncrisc(hc1);
#elif defined(COMPILE_FOR_BRISC)
            stage_hc2::run_brisc(hc1);
#elif defined(COMPILE_FOR_TRISC)
            stage_hc2::run_trisc(hc1);
#endif
#endif
        }
        do_barrier();
    }

    // ========================================================================
    // STAGE 5 (0x10): rt9 (72 cores, fused 9-tile router: xm -> val, idx)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 4)) != 0) {
        if constexpr (is_rt9_core) {
#ifndef MEGA_NO_RECONFIG
            mega_gdn::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(cb_cfg_rt9_addr));
#endif
#ifdef MEGA_USE_FULL_RT9
            constexpr uint32_t RT9_RTA_BASE  = 3;
            constexpr uint32_t RT9_CRTA_BASE = 37;
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
            stage_rt9::run_dm(RT9_RTA_BASE, RT9_CRTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
            stage_rt9::run_compute(RT9_RTA_BASE, RT9_CRTA_BASE);
#endif
#else
            stage_rt9::Args r9 = {
                .xm_addr  = xm_addr,
                .w_addr   = rt9_w_addr,
                .val_addr = val_addr,
                .idx_addr = idx_addr,
                .nt       = core_x,
                .ks       = core_y,
            };
#if defined(COMPILE_FOR_NCRISC)
            stage_rt9::run_ncrisc(r9);
#elif defined(COMPILE_FOR_BRISC)
            stage_rt9::run_brisc(r9);
#elif defined(COMPILE_FOR_TRISC)
            stage_rt9::run_trisc(r9);
#endif
#endif
        }
        // rt9 already gathers onto (0,0) -> 1-way release_only multicast (no 110-core gather!)
        do_barrier();
    }

    // ========================================================================
    // STAGE 6 (0x20): emmv_bf (110 cores, native bf4/bf8 MoE: xm,w_gu,w_dn,idx,val -> y_l1)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 5)) != 0) {
        if constexpr (is_emmv_core) {
#ifndef MEGA_NO_RECONFIG
            mega_gdn::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(cb_cfg_emmv_addr));
#endif
#ifdef MEGA_USE_FULL_EMMV
            constexpr uint32_t EMMV_RTA_BASE  = ((stage_mask & (1u << 4)) != 0) ? 7u : 3u;
            constexpr uint32_t EMMV_CRTA_BASE = 41;
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
            stage_emmv::run_dm(EMMV_RTA_BASE, EMMV_CRTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
            stage_emmv::run_compute(EMMV_RTA_BASE, EMMV_CRTA_BASE);
#endif
#else
            stage_emmv::Args em = {
                .xm_addr   = xm_addr,
                .w_gu_addr = w_gu_addr,
                .w_dn_addr = w_dn_addr,
                .idx_addr  = idx_addr,
                .val_addr  = val_addr,
                .y_addr    = y_l1_addr,
                .core_id   = core_id,
            };
#if defined(COMPILE_FOR_NCRISC)
            stage_emmv::run_ncrisc(em);
#elif defined(COMPILE_FOR_BRISC)
            stage_emmv::run_brisc(em);
#elif defined(COMPILE_FOR_TRISC)
            stage_emmv::run_trisc(em);
#endif
#endif
        }
        do_barrier();
    }

    // ========================================================================
    // STAGE 7 (0x40): hc2_inj #2 (66 cores, post-MoE inject + next-layer norm: gra_next)
    // ========================================================================
    if constexpr ((stage_mask & (1u << 6)) != 0) {
        if constexpr (is_hc2_w_core || is_hc2_r_core) {
            mega_gdn::reconfig_cb_interfaces(reinterpret_cast<uint32_t tt_l1_ptr*>(cb_cfg_hc2_addr));
#ifdef MEGA_USE_FULL_HC2
            constexpr uint32_t HC2_2_RTA_BASE = 28;
            if constexpr (is_hc2_r_core) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
                stage_hc2::red::run_red_dm<is_hc2_r_core>(HC2_2_RTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
                stage_hc2::red::run_red_compute(HC2_2_RTA_BASE);
#endif
            } else {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
                stage_hc2::worker::run_worker_dm<is_hc2_w_core>(HC2_2_RTA_BASE);
#elif defined(COMPILE_FOR_TRISC)
                stage_hc2::worker::run_worker_compute(HC2_2_RTA_BASE);
#endif
            }
#else
            stage_hc2::Args hc2 = {
                .h_in_addr     = h_mid_addr,
                .injb_in_addr  = injm_addr,
                .y_in_addr     = y_l1_addr,
                .w1_addr       = w1_gra_addr,
                .w2_addr       = w2_gra_addr,
                .x_out_addr    = x_next_addr,
                .injb_out_addr = injb_next_addr,
                .h_out_addr    = h_out_addr,
                .worker_id     = is_hc2_r_core ? core_y : (core_y * 8 + core_x),
                .is_reducer    = is_hc2_r_core,
            };
#if defined(COMPILE_FOR_NCRISC)
            stage_hc2::run_ncrisc(hc2);
#elif defined(COMPILE_FOR_BRISC)
            stage_hc2::run_brisc(hc2);
#elif defined(COMPILE_FOR_TRISC)
            stage_hc2::run_trisc(hc2);
#endif
#endif
        }
        do_barrier();
    }

#if defined(COMPILE_FOR_TRISC)
    if constexpr (num_layers > 1) {
        tensix_sync();
    }
#endif
    if constexpr (num_layers > 1) {
#if defined(COMPILE_FOR_BRISC)
        if constexpr ((stage_mask & (1u << 4)) != 0 || (stage_mask & (1u << 5)) != 0) {
            for (uint32_t s = 0; s < 8; ++s) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(s)) = 0;
            }
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(10)) = 0;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(11)) = 0;
        }
#endif
        do_barrier();
    }
    }  // end PersistentLoop (num_layers)
}
