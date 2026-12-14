// shmm_split_elw_compute.cpp - b21 (9 Dec 2026): goal step 3, CORE-SPLIT eltwise half.
// The 30 eltwise cores (logical x5-7, y0-9) run the A (silu-mul), B (sigmoid) and C
// (scalar-mul) bodies in ONE kernel compiled fp32_dest_acc_en=False - probe11's ccf()
// configuration, empirically the bit-exact production eltwise mode (b11: A 512/512,
// B 1/1, C 2048/2048 vs production, and production silu-mul DOUBLE-rounds: 469 of 512
// single-round values differ). The mode comes from the FULL startup header state
// (unpacker + math + pack all <False>), never from a toggle - see shmm_split_mm_compute.cpp
// for the b18/b20 root cause.
//
// Bodies: b20's A/B/C sections VERBATIM minus the drain-point pre-waits and the toggles.
// Startup mirrors b11-A: compute_kernel_hw_startup(AS, AO) - the 2-arg Regular overload,
// src_a = src_b = AS (the intermediate), ocb = AO - then copy_tile_init(AS) before the loops
// (b11 placement). All reconfig_data_format_srca / pack_reconfig_data_format calls keep
// b11/b20's exact order (they are format-diff guards, no-ops when every CB is bf16, but
// the proven sequence stays verbatim). Packing to BO (B) and COUT (C) without a
// pack_reconfig call: b19-L4 proved this fused pattern structurally (its B output
// s0[0] = 0.70703125 was exact even though the kernel ran in the wrong fp32 mode).
//
// CBs: 4 = A gate, 5 = A up, 6 = A silu intermediate, 7 = A out, 8 = B in, 9 = B out,
//      10 = C o tiles, 11 = C filled scalar, 12 = C out.
// Compile args: [0] npc. Runtime args: [0] n_a [1] n_b [2] n_c.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

using namespace ckernel;

constexpr uint32_t AG = 4;     // A: gate
constexpr uint32_t AU = 5;     // A: up
constexpr uint32_t AS = 6;     // A: silu(gate) intermediate, bf16
constexpr uint32_t AO = 7;     // A: out
constexpr uint32_t BI = 8;     // B: in
constexpr uint32_t BO = 9;     // B: out
constexpr uint32_t CO = 10;    // C: o tiles
constexpr uint32_t CS = 11;    // C: filled scalar s tile
constexpr uint32_t COUT = 12;  // C: out

void kernel_main() {
    constexpr uint32_t npc = get_compile_time_arg_val(0);
    const uint32_t n_a = get_arg_val<uint32_t>(0);
    const uint32_t n_b = get_arg_val<uint32_t>(1);
    const uint32_t n_c = get_arg_val<uint32_t>(2);
    CircularBuffer a0(AG), a1(AU), a2(AS), a3(AO);
    CircularBuffer b0(BI), b1(BO);
    CircularBuffer c0(CO), c1(CS), c2(COUT);

    compute_kernel_hw_startup(AS, AO);   // Regular: src_a = src_b = AS, ocb = AO (b11-A)
    copy_tile_init(AS);                        // b11: intermediate unpack init before the loops

    // ---- A section (silumul; b20 verbatim minus the drain wait + disable toggle and
    //      minus the inner copy_tile_init(AS) - moved to the top, b11 placement) ----
    if (n_a) {
        uint32_t num_tiles = n_a;
        uint32_t done = 0;
        while (done < num_tiles) {
            const uint32_t n = (num_tiles - done < npc) ? (num_tiles - done) : npc;
            // --- PREPROCESS(LHS): AG -silu-> AS (preprocess_sfpu_impl) ---
            reconfig_data_format_srca(AS, AG);
            pack_reconfig_data_format(AO, AS);
            a0.wait_front(n);
            a2.reserve_back(n);
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; i++) {
                copy_tile_init(AG);
                copy_tile(AG, i, i);
                silu_tile_init();
                silu_tile(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i, AS);
            }
            tile_regs_release();
            a0.pop_front(n);
            a2.push_back(n);
            reconfig_data_format_srca(AG, AS);
            pack_reconfig_data_format(AS, AO);
            // --- mul chunk (process_sfpu_tiles body, no RHS activation) ---
            a2.wait_front(n);
            a1.wait_front(n);
            a3.reserve_back(n);
            mul_binary_tile_init();
            tile_regs_acquire();
            copy_tile_init(AS);
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(AS, i, i * 2);
            }
            reconfig_data_format_srca(AS, AU);
            copy_tile_init(AU);
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(AU, i, i * 2 + 1);
                mul_binary_tile(i * 2, i * 2 + 1, i * 2);
            }
            reconfig_data_format_srca(AU, AS);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i * 2, AO);
            }
            tile_regs_release();
            a3.push_back(n);
            a2.pop_front(n);
            a1.pop_front(n);
            done += n;
        }
    }

    // ---- B section (sigmoid; b20 verbatim minus the drain wait + disable toggle) ----
    if (n_b) {
        uint32_t num_tiles = n_b;
        copy_tile_init(BI);
        for (uint32_t i = 0; i < num_tiles; i++) {
            tile_regs_acquire();
            b0.wait_front(1);
            b1.reserve_back(1);
            copy_tile(BI, 0, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);          // VectorMode::RC defaults (production passes 0u = same)
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, BO);
            b0.pop_front(1);
            b1.push_back(1);
            tile_regs_release();
        }
    }

    // ---- C section (mulscalar; b20 verbatim minus the drain wait + disable toggle) ----
    if (n_c) {
        uint32_t num_tiles = n_c;
        copy_tile_init(CO);
        mul_binary_tile_init();          // no activations: template inits once in kernel_main
        c1.wait_front(1);               // template: scalar wait once, outside the chunk loop
        uint32_t done = 0;
        while (done < num_tiles) {
            const uint32_t n = (num_tiles - done < npc) ? (num_tiles - done) : npc;
            c0.wait_front(n);
            c2.reserve_back(n);
            tile_regs_acquire();
            copy_tile_init(CO);
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(CO, i, i * 2);
            }
            reconfig_data_format_srca(CO, CS);
            copy_tile_init(CS);
            for (uint32_t i = 0; i < n; i++) {
                copy_tile(CS, 0, i * 2 + 1);   // Always use scalar at index 0
                mul_binary_tile(i * 2, i * 2 + 1, i * 2);
            }
            reconfig_data_format_srca(CS, CO);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < n; i++) {
                pack_tile(i * 2, COUT);
            }
            tile_regs_release();
            c0.pop_front(n);
            c2.push_back(n);
            done += n;
        }
        c1.pop_front(1);
    }
}